"""CPU differential test against the installed *real* KVCacheManager and BlockPool."""
from collections import Counter
from hashlib import sha256
import json
import random
from types import SimpleNamespace as NS

import torch
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.request import RequestStatus

from fit_scheduler import FitScheduler


def make_request(key, length, size, family, cap):
    # The first six blocks can be shared. All subsequent hashes are private.
    hashes = [sha256(f"{family if i < 6 else key}/{i}".encode()).digest()
              for i in range(length // size)]
    return NS(request_id=key, num_tokens=length, num_prompt_tokens=length,
              num_computed_tokens=0, num_in_flight_tokens=0,
              block_hashes=hashes, status=RequestStatus.WAITING,
              prefix_cache_hit_limit=cap, shared_prefix_boundary=0,
              get_max_cache_hit_length=lambda bound=None: min(
                  value for value in (length - 1, cap, bound) if value is not None))


def snapshot(pool):
    return (pool.get_num_free_blocks(),
            tuple(b.block_id for b in pool.free_block_queue.get_all_free_blocks()),
            tuple((b.ref_cnt, b.block_hash) for b in pool.blocks))


def trial(size, caching, watermark, seed=42, n=300):
    rng = random.Random(seed)
    spec = FullAttentionSpec(block_size=size, num_kv_heads=8, head_size=128,
                             dtype=torch.bfloat16)
    config = KVCacheConfig(num_blocks=45, kv_cache_tensors=[],
                           kv_cache_groups=[KVCacheGroupSpec(["layer0"], spec)])
    kv = KVCacheManager(config, max_model_len=1024, scheduler_block_size=size,
                        hash_block_size=size, enable_caching=caching, watermark=watermark)
    pool = kv.block_pool
    initial = pool.get_num_free_blocks()
    scheduler = object.__new__(FitScheduler)
    scheduler.kv_cache_manager = kv
    active = []
    counts = Counter()
    for i in range(n):
        if active and rng.random() < .48:
            kv.free(active.pop(rng.randrange(len(active))))
        length = rng.randint(1, 18 * size)
        req = make_request(f"req{i}", length, size, rng.randrange(3),
                           rng.choice([None, None, None, 0, 2 * size]))
        before = snapshot(pool)
        blocks, compute = scheduler._cost(req)
        if snapshot(pool) != before:
            raise AssertionError(f"probe mutated free order, refs or hashes at {i}")
        avail = before[0] - (kv.watermark_blocks if active else 0)
        allowed = blocks <= avail
        hit_blocks, hit, _ = kv.get_computed_blocks(req)
        if hit:
            counts["hits"] += 1
        if length - hit != compute:
            raise AssertionError("different local hit")
        # Count false positives of the tempting but incorrect shortcut.
        naive = (compute + size - 1) // size
        counts["naive_false_fit"] += int(naive <= avail and not allowed)
        chunk = rng.randint(1, compute)
        allocated = kv.allocate_slots(req, chunk, num_new_computed_tokens=hit,
                                      new_computed_blocks=hit_blocks,
                                      full_sequence_must_fit=True,
                                      has_scheduled_reqs=bool(active))
        if (allocated is not None) != allowed:
            raise AssertionError(f"mismatch {i}: need={blocks} avail={avail} hit={hit}")
        counts["allowed" if allowed else "denied"] += 1
        if allowed:
            active.append(req)
        elif snapshot(pool) != before:
            raise AssertionError(f"rejected request changed pool at {i}")
    for req in active:
        kv.free(req)
    if pool.get_num_free_blocks() != initial:
        raise AssertionError("leaked capacity")
    print(json.dumps(dict(block_size=size, caching=caching, watermark=watermark, **counts)))
    return counts


if __name__ == "__main__":
    totals = Counter()
    for size in (8, 16, 32):
        for caching in (False, True):
            for watermark in (0, .1):
                totals.update(trial(size, caching, watermark))
    if not all(totals[k] for k in ("hits", "denied", "allowed", "naive_false_fit")):
        raise AssertionError(totals)
    print("PASS", dict(totals))
