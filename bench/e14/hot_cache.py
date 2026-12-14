"""Opt-in reuse-aware free-block eviction for vLLM 0.34.0, local full attention."""
from collections import Counter
import os

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

logger = init_logger("vllm.e14")


class SegmentedFreeQueue:
    """Two intrusive lists. Only zero-ref blocks are ever in either list."""

    def __init__(self, pool, percent, age_pools=3):
        size = pool.num_gpu_blocks - 1  # null block is never free
        if not 1 <= percent < 100 or size < 2 or age_pools < 1:
            raise ValueError("invalid protected fraction, cache size or age")
        if not pool.enable_caching or pool.get_num_free_blocks() != size:
            raise ValueError("install on an empty APC pool only")
        if type(pool.free_block_queue) is not FreeKVCacheBlockQueue:
            raise ValueError("unexpected or already wrapped queue")
        self.limit = max(1, size * percent // 100)
        self.max_age = size * age_pools
        self.cold = pool.free_block_queue
        self.blocks = pool.blocks
        self.hot = FreeKVCacheBlockQueue([])
        self.ticks = 0
        self.promoted = {}  # in use: slot -> content hash that actually hit
        self.resident = {}  # free protected slots -> allocation clock at last release
        self.stats = Counter()
        self._touch = pool.touch
        self._reset = pool.reset_prefix_cache
        self._evict = pool.evict_blocks
        # Instance-scoped extension. Keep all refcounts and hash map writes native.
        pool.free_block_queue = self
        pool.touch = self.touch
        pool.reset_prefix_cache = self.reset
        pool.evict_blocks = self.evict

    @property
    def num_free_blocks(self):
        return self.cold.num_free_blocks + self.hot.num_free_blocks

    def touch(self, blocks):
        self._touch(blocks)
        for b in blocks:
            if not b.is_null and b.block_hash is not None:
                self.promoted[b.block_id] = b.block_hash
                self.stats["reuse"] += 1

    def remove(self, block):
        # Called by native touch only on the transition from zero references.
        if self.resident.pop(block.block_id, None) is not None:
            self.hot.remove(block)
            self.stats["protected_hits"] += 1
        else:
            self.cold.remove(block)

    def prepend_n(self, blocks):
        for b in blocks:
            self.promoted.pop(b.block_id, None)
        self.cold.prepend_n(blocks)

    def append(self, block):
        self.append_n([block])

    def append_n(self, blocks):
        if not blocks:
            return
        ordinary, reused = [], []
        for b in blocks:
            hit = self.promoted.pop(b.block_id, None)
            if hit is not None and hit == b.block_hash:
                self.resident[b.block_id] = self.ticks
                reused.append(b)
            else:
                ordinary.append(b)
        self.cold.append_n(ordinary)
        self.hot.append_n(reused)
        self.stats["protected_releases"] += len(reused)
        overflow = self.hot.num_free_blocks - self.limit
        if overflow > 0:
            self.cold.append_n(self._take_hot(overflow))
            self.stats["demoted"] += overflow
        self.stats["peak"] = max(self.stats["peak"], self.hot.num_free_blocks)

    def _take_hot(self, n):
        blocks = self.hot.popleft_n(n)
        for b in blocks:
            del self.resident[b.block_id]
        return blocks

    def _expire(self):
        # Release order is also clock order. A cold scan cannot pin old tenants.
        old = []
        while self.hot.num_free_blocks:
            b = self.hot.fake_free_list_head.next_free_block
            if self.ticks - self.resident[b.block_id] < self.max_age:
                break
            old.append(self.hot.popleft())
            del self.resident[b.block_id]
        if old:
            self.stats["expired"] += len(old)
            self.cold.prepend_n(old)

    def popleft(self):
        return self.popleft_n(1)[0]

    def popleft_n(self, n):
        if n < 0 or n > self.num_free_blocks:
            raise ValueError("invalid allocation size")
        if not n:
            return []
        self._expire()
        result = self.cold.popleft_n(min(n, self.cold.num_free_blocks))
        remaining = n - len(result)
        if remaining:
            result.extend(self._take_hot(remaining))
            self.stats["spill"] += remaining
        self.ticks += n
        return result

    def evict(self, block_ids):
        self._evict(block_ids)
        for index in block_ids:
            self.promoted.pop(index, None)
            if self.resident.pop(index, None) is not None:
                block = self.blocks[index]
                self.hot.remove(block)
                self.cold.prepend_n([block])

    def reset(self):
        ok = self._reset()
        if ok:
            self.promoted.clear()
            self.cold.append_n(self._take_hot(self.hot.num_free_blocks))
            self.ticks = 0
            self.stats["resets"] += 1
        return ok

    def get_all_free_blocks(self):
        return self.cold.get_all_free_blocks() + self.hot.get_all_free_blocks()


class HotCacheScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pct = int(os.getenv("E14_PROTECTED_PCT", "0"))
        self.segment = None
        self.last_log = -1
        if pct:
            kv = self.kv_cache_manager
            groups = kv.coordinator.single_type_managers
            if (len(groups) != 1 or type(groups[0]) is not FullAttentionManager
                    or self.connector or self.aux_output_connector
                    or self.vllm_config.speculative_config or self.is_encoder_decoder
                    or not self.scheduler_config.async_scheduling
                    or self.parallel_config.pipeline_parallel_size != 1
                    or self.parallel_config.data_parallel_size != 1
                    or self.hash_block_size != self.block_size or self.cache_aware_window):
                raise ValueError("E14 requires local single-group full attention and default admission")
            self.segment = SegmentedFreeQueue(kv.block_pool, pct)
        logger.info("E14 active_pct=%d free=%d budget=%d", pct,
                    self.kv_cache_manager.block_pool.get_num_free_blocks(),
                    self.max_num_scheduled_tokens)

    def update_from_output(self, scheduler_output, model_runner_output):
        out = super().update_from_output(scheduler_output, model_runner_output)
        q = self.segment
        if q and self.last_log != self.current_step and self.get_request_counts() == (0, 0):
            self.last_log = self.current_step
            logger.info("E14 idle step=%d total=%d protected=%d stats=%s",
                        self.current_step, q.num_free_blocks, q.hot.num_free_blocks, dict(q.stats))
        return out
