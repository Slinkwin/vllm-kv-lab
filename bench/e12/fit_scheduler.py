"""Opt-in, bounded KV backfilling for vLLM 0.34.0. No allocator mutations."""
from collections import Counter
from itertools import islice
import os
from time import perf_counter_ns

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import RequestStatus

log = init_logger("vllm.e12")


def plain(req):
    return (req.status == RequestStatus.WAITING and not req.num_computed_tokens
            and not req.num_preemptions and not req.resumable
            and not req.has_encoder_inputs and not req.num_stale_output_tokens
            and not req.use_structured_output and req.lora_request is None)


def choose(prefix, cost, free, reserve, debt, limit, stats):
    """Return an index, or zero to preserve order. Ties stay FIFO."""
    if len(prefix) < 2 or not plain(prefix[0]):
        return 0
    if debt.get(prefix[0].request_id, 0) >= limit:
        stats["protected"] += 1
        return 0
    head_blocks, _ = cost(prefix[0])
    if head_blocks <= free:
        return 0
    stats["blocked"] += 1
    best = None
    for i, req in enumerate(prefix[1:], 1):
        if not plain(req):
            break
        need, compute = cost(req)
        stats["tested"] += 1
        if need <= free:
            stats["fits"] += 1
            if need + reserve <= free:
                score = (compute, need, i)
                if best is None or score < best:
                    best = score
        # This request can itself win, but cannot be overtaken again.
        if debt.get(req.request_id, 0) >= limit:
            break
    return best[2] if best else 0


class FitScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.limit = int(os.getenv("E12_SKIP", "0"))
        self.window = int(os.getenv("E12_WINDOW", "8"))
        self.shadow = os.getenv("E12_SHADOW", "0") == "1"
        if not 0 <= self.limit <= 16 or not 2 <= self.window <= 32:
            raise ValueError("E12_SKIP must be in [0,16], E12_WINDOW in [2,32]")
        if self.limit:
            groups = self.kv_cache_manager.coordinator.single_type_managers
            if (not isinstance(self.waiting, FCFSRequestQueue)
                    or not self.scheduler_config.async_scheduling
                    or not self.scheduler_reserve_full_isl or self.cache_aware_window
                    or self.num_lookahead_tokens or self.vllm_config.speculative_config
                    or self.connector or self.aux_output_connector or self.lora_config
                    or self.is_encoder_decoder or self.parallel_config.pipeline_parallel_size != 1
                    or len(groups) != 1 or type(groups[0]) is not FullAttentionManager):
                raise ValueError("E12 requires native FCFS, full ISL, single-group full "
                                 "attention, async local decoding without other policies")
        self.stats = Counter()
        self.debt = {}
        self.pending = None
        self.last_probe = -100
        self.last_signature = None
        self.report_step = -1
        log.info("E12 init window=%d limit=%d shadow=%s budget=%d",
                 self.window, self.limit, self.shadow, self.max_num_scheduled_tokens)

    def _cost(self, req):
        # Read-only local prefix lookup. In particular do not touch blocks,
        # emit KV events, record hits, or attempt a speculative allocation.
        kv = self.kv_cache_manager
        blocks = kv.empty_kv_cache_blocks.blocks
        hit = 0
        if kv.prefix_cache_lookup_enabled(req):
            blocks, hit, _ = kv.coordinator.find_longest_cache_hit(
                req.block_hashes, req.get_max_cache_hit_length())
        full = min(req.num_tokens, kv.max_model_len)
        need = kv.coordinator.get_num_blocks_to_allocate(
            request_id=req.request_id, num_tokens=full, new_computed_blocks=blocks,
            num_encoder_tokens=0, total_computed_tokens=hit,
            num_local_computed_tokens=hit, num_tokens_main_model=full,
            apply_admission_cap=True, prefill_end=req.num_prompt_tokens)
        return need, full - hit

    def _next_waiting_queue(self, take_async_kv):
        q = super()._next_waiting_queue(take_async_kv)
        if (not self.limit or q is not self.waiting or len(q) < 2 or not self.running
                or self.pending is not None or self.current_step == self.last_probe):
            return q
        kv = self.kv_cache_manager
        free = kv.block_pool.get_num_free_blocks() - kv.watermark_blocks
        head = q[0]
        # Even a cold full prompt fits. No need to consult APC.
        if (head.num_tokens + self.block_size - 1) // self.block_size <= free:
            return q
        # Skip repeated failures during decode. A new arrival, release or
        # head change allows immediate retry. Always recheck before promotion.
        sig = (head.request_id, len(q), len(self.running))
        if (sig == self.last_signature and free <= self.last_free
                and self.current_step - self.last_probe < 16):
            return q
        self.last_probe = self.current_step
        self.last_signature, self.last_free = sig, free
        started = perf_counter_ns()
        prefix = list(islice(q, self.window))
        # Leave one block per active sequence plus the candidate for growth.
        # Reserve outstanding prefill chunks already owned by running requests.
        reserve = len(self.running) + 1 + sum(
            self._request_remaining_blocks(r) for r in self.running if r.is_prefill_chunk)
        i = choose(prefix, self._cost, free, reserve, self.debt, self.limit, self.stats)
        self.stats["probes"] += 1
        self.stats["probe_ns"] += perf_counter_ns() - started
        if i:
            self.stats["opportunities"] += 1
            if not self.shadow:
                self.pending = (prefix[i], prefix[:i])
                del q[i]
                q.prepend_request(prefix[i])
        return q

    def _settle(self, scheduled):
        candidate, passed = self.pending
        self.pending = None
        if candidate.request_id in scheduled:
            self.stats["admitted"] += 1
            for req in passed:
                count = self.debt.get(req.request_id, 0) + 1
                self.debt[req.request_id] = count
                self.stats["max_passes"] = max(self.stats["max_passes"], count)
        elif candidate in self.waiting:
            # Native admission (or a later guard) declined. Undo the move.
            self.waiting.remove_request(candidate)
            self.waiting.insert(self.waiting.index(passed[-1]) + 1, candidate)
            self.stats["restored"] += 1

    def schedule(self, throttle_prefills=False):
        if not self.limit:
            return super().schedule(throttle_prefills=throttle_prefills)
        scheduled = {}
        try:
            out = super().schedule(throttle_prefills=throttle_prefills)
            scheduled = out.num_scheduled_tokens
            return out
        finally:
            if self.pending is not None:
                self._settle(scheduled)
            if self.debt:
                self.debt = {k: v for k, v in self.debt.items()
                             if k in self.requests and self.requests[k].status == RequestStatus.WAITING}

    def update_from_output(self, scheduler_output, model_runner_output):
        out = super().update_from_output(scheduler_output, model_runner_output)
        if (self.limit and self.report_step != self.current_step
                and self.get_request_counts() == (0, 0)):
            self.report_step = self.current_step
            log.info("E12 idle step=%d stats=%s", self.current_step, dict(self.stats))
        return out
