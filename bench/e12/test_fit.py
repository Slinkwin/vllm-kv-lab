"""CPU tests for the installed 0.34.0 wheel. No model is loaded."""
from collections import Counter
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from fit_scheduler import AsyncScheduler, FCFSRequestQueue, FitScheduler, RequestStatus, choose


def request(key, blocks=5, compute=4, **attrs):
    base = dict(request_id=key, status=RequestStatus.WAITING, num_computed_tokens=0,
                num_preemptions=0, resumable=False, has_encoder_inputs=False,
                num_stale_output_tokens=0, use_structured_output=False,
                lora_request=None, num_tokens=blocks * 16, price=(blocks, compute))
    return NS(**(base | attrs))


class Policy(unittest.TestCase):
    def setUp(self):
        self.h = request("h", 12)
        self.a = request("a", 6)
        self.b = request("b", 4, 3)
        self.q = [self.h, self.a, self.b]
        self.debt = {}

    def pick(self, free=10, reserve=2):
        return choose(self.q, lambda r: r.price, free, reserve, self.debt, 2, Counter())

    def test_head_fits_exactly(self):
        self.assertEqual(self.pick(12), 0)

    def test_reserve_and_boundary(self):
        self.assertEqual(self.pick(5), 0)
        self.assertEqual(self.pick(6), 2)

    def test_rank_and_stable_tie(self):
        self.assertEqual(self.pick(), 2)
        self.b.price = self.a.price
        self.assertEqual(self.pick(), 1)

    def test_protected_middle_can_win_but_not_be_passed(self):
        self.debt["a"] = 2
        self.assertEqual(self.pick(), 1)
        self.assertEqual(self.pick(6), 0)
        self.debt["h"] = 2
        self.assertEqual(self.pick(), 0)

    def test_barrier(self):
        for field in ("num_computed_tokens", "num_preemptions", "resumable",
                      "has_encoder_inputs", "num_stale_output_tokens",
                      "use_structured_output", "lora_request"):
            self.q[1] = request("barrier", **{field: 1})
            self.assertEqual(self.pick(), 0, field)
        self.q[1] = request("preempted", status=RequestStatus.PREEMPTED)
        self.assertEqual(self.pick(), 0)

    def harness(self):
        s = object.__new__(FitScheduler)
        s.waiting = FCFSRequestQueue(self.q)
        s.async_kv_waiting = FCFSRequestQueue()
        s.running = [NS(is_prefill_chunk=False)]
        s.block_size, s.limit, s.window, s.current_step = 16, 2, 3, 10
        s.shadow, s.pending, s.last_signature, s.last_probe = False, None, None, -1
        s.stats, s.debt, s.requests = Counter(), {}, {r.request_id: r for r in self.q}
        s.kv_cache_manager = NS(block_pool=NS(get_num_free_blocks=lambda: 11),
                                watermark_blocks=1)
        s._cost = lambda r: r.price
        return s

    def test_whole_window_charged_only_on_success(self):
        s = self.harness()
        q = s._next_waiting_queue(False)
        self.assertIs(q.pop_request(), self.b)
        s._settle({"b": 16})
        self.assertEqual(s.debt, {"a": 1, "h": 1})
        self.assertEqual(list(q), [self.h, self.a])

    def test_exception_rolls_back(self):
        s = self.harness()
        s._next_waiting_queue(False)
        with patch.object(AsyncScheduler, "schedule", side_effect=RuntimeError("test")):
            with self.assertRaisesRegex(RuntimeError, "test"):
                s.schedule()
        self.assertEqual(list(s.waiting), self.q)
        self.assertEqual(s.debt, {})
        self.assertIsNone(s.pending)

    def test_disabled_shadow_and_retry(self):
        s = self.harness()
        s.limit = 0
        self.assertEqual(list(s._next_waiting_queue(False)), self.q)
        self.assertFalse(s.stats)
        s.limit, s.shadow = 2, True
        self.assertEqual(list(s._next_waiting_queue(False)), self.q)
        self.assertEqual(s.stats["opportunities"], 1)
        s.current_step += 1
        s._next_waiting_queue(False)
        self.assertEqual(s.stats["probes"], 1)
        s.current_step += 16
        s._next_waiting_queue(False)
        self.assertEqual(s.stats["probes"], 2)

    def test_read_only_cost_uses_native_count(self):
        s = self.harness()
        del s._cost
        self.h.block_hashes = [1, 2]
        self.h.get_max_cache_hit_length = lambda: 32
        self.h.num_prompt_tokens = 192
        counted = {}
        def count(**kw):
            counted.update(kw)
            return 11  # 10 new plus one cached but evictable block
        def lookup(hashes, cap):
            self.assertEqual(cap, 32)
            return ((1, 2),), 32, 0
        s.kv_cache_manager = NS(
            empty_kv_cache_blocks=NS(blocks=([],)), max_model_len=8192,
            prefix_cache_lookup_enabled=lambda r: True,
            coordinator=NS(find_longest_cache_hit=lookup, get_num_blocks_to_allocate=count))
        self.assertEqual(s._cost(self.h), (11, 160))
        self.assertTrue(counted["apply_admission_cap"])
        self.assertEqual(counted["new_computed_blocks"], ((1, 2),))


if __name__ == "__main__":
    unittest.main(verbosity=2)
