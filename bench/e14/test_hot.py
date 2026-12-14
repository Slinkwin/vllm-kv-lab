"""CPU checks against vLLM's real BlockPool, KVCacheManager and free lists."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import random
import unittest
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.request import RequestStatus
from hot_cache import SegmentedFreeQueue


def assert_pool(pool):
    q = pool.free_block_queue
    blocks = q.get_all_free_blocks()
    expected = {b.block_id for b in pool.blocks if not b.is_null and b.ref_cnt == 0}
    assert all(b.ref_cnt >= 0 for b in pool.blocks)
    assert len(expected) == len(blocks) == pool.get_num_free_blocks()
    assert expected == {b.block_id for b in blocks}
    if isinstance(q, SegmentedFreeQueue):
        assert q.hot.num_free_blocks <= q.limit
        assert set(q.resident) == {b.block_id for b in q.hot.get_all_free_blocks()}
        assert all(b.block_hash for b in q.hot.get_all_free_blocks())
        assert not expected.intersection(q.promoted)
        for b in blocks:
            assert b.next_free_block.prev_free_block is b and b.prev_free_block.next_free_block is b


class Tests(unittest.TestCase):
    def setUp(self):
        self.p = BlockPool(9, True, 16)
        self.q = SegmentedFreeQueue(self.p, 50)

    def put(self, n):
        blocks = self.p.get_new_blocks(n)
        for b in blocks:
            self.p._insert_block_hash(sha256(str(b.block_id).encode()).digest(), b, 16)
        return blocks

    def warm(self, n):
        blocks = self.put(n)
        self.p.free_blocks(blocks)
        self.p.touch(blocks)
        self.p.free_blocks(blocks)
        assert_pool(self.p)
        return blocks

    def test_capacity_and_full_spill(self):
        bs = self.warm(6)
        self.assertEqual(self.q.hot.get_all_free_blocks(), bs[2:])
        all_free = self.p.get_new_blocks(8)
        self.assertEqual(self.q.stats["spill"], 4)
        self.assertFalse(any(b.block_hash for b in all_free))
        self.p.free_blocks(all_free)
        self.assertEqual(len(self.q.resident), 0)
        assert_pool(self.p)

    def test_active_reuse(self):
        bs = self.put(2)
        self.p.touch(bs)
        self.p.free_blocks(bs)
        self.assertEqual(self.p.get_num_free_blocks(), 6)
        self.assertFalse(self.p.reset_prefix_cache())
        self.p.free_blocks(bs)
        self.assertEqual(len(self.q.resident), 2)
        self.assertTrue(self.p.reset_prefix_cache())
        self.assertFalse(self.q.resident)
        assert_pool(self.p)

    def test_explicit_invalidation(self):
        a, b = self.warm(2)
        self.p.touch([a])
        self.p.evict_blocks({a.block_id, b.block_id})
        self.p.free_blocks([a])
        self.assertFalse(self.q.resident or self.q.promoted)
        assert_pool(self.p)

    def test_aging(self):
        self.warm(2)
        for _ in range(4):
            self.p.free_blocks(self.p.get_new_blocks(6))
        self.assertEqual(len(self.q.resident), 2)
        self.p.get_new_blocks(1)
        self.assertEqual(self.q.stats["expired"], 2)
        assert_pool(self.p)

    def test_priority(self):
        bs = self.warm(2)
        self.p.touch(bs)
        self.p.free_blocks(bs, evict_first=True)
        self.assertEqual(self.p.get_new_blocks(2), bs)
        assert_pool(self.p)

    def test_randomized(self):
        rng = random.Random(42)
        for _ in range(3000):
            active = [b for b in self.p.blocks if b.ref_cnt]
            cached = [b for b in self.p.blocks if b.block_hash]
            n = self.p.get_num_free_blocks()
            r = rng.random()
            if active and r < .48:
                self.p.free_blocks([rng.choice(active)], evict_first=r < .05)
            elif cached and r < .68:
                self.p.touch([rng.choice(cached)])
            elif cached and r < .76:
                self.p.evict_blocks({rng.choice(cached).block_id})
            elif n:
                self.put(rng.randint(1, min(3, n)))
            assert_pool(self.p)

    def test_trace(self):
        for name in ("mixed", "unique"):
            hits = [replay(name, pct) for pct in (0, 50)]
            print(name, hits)
            if name == "mixed":
                self.assertGreater(hits[1], hits[0])
            else:
                self.assertEqual(hits, [0, 0])


def replay(name, percent):
    spec = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
    config = KVCacheConfig(num_blocks=1365, kv_cache_tensors=[],
                           kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)])
    kv = KVCacheManager(config, 8192, 16, 16)
    if percent:
        SegmentedFreeQueue(kv.block_pool, percent)
    hits = 0
    for i, text in enumerate(Path("traces", name + ".jsonl").read_text().splitlines()):
        row = json.loads(text)
        n = row["input_length"]
        req = SimpleNamespace(request_id=str(i), num_tokens=n, num_prompt_tokens=n,
                              num_in_flight_tokens=0, num_computed_tokens=0,
                              status=RequestStatus.WAITING, shared_prefix_boundary=0,
                              block_hashes=[sha256(str(h).encode()).digest() for h in row["hash_ids"]],
                              prefix_cache_hit_limit=None, get_max_cache_hit_length=lambda bound=None: n - 1)
        blocks, hit, _ = kv.get_computed_blocks(req)
        hits += hit
        assert kv.allocate_slots(req, n - hit, hit, blocks, full_sequence_must_fit=True) is not None
        kv.free(req)
        assert_pool(kv.block_pool)
    return hits


if __name__ == "__main__":
    unittest.main(verbosity=2)
