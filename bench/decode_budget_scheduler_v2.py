"""Opt-in per-iteration budget experiment for vLLM 0.34.0's AsyncScheduler."""

import os

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput


logger = init_logger("vllm.decode_budget_scheduler")
BUDGET_ENV = "AI_INFRA_DECODE_BUDGET_TOKENS"


class DecodeBudgetScheduler(AsyncScheduler):
    """Limit an iteration's total budget when Prefill can compete with Decode."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not self.scheduler_config.async_scheduling:
            raise ValueError("DecodeBudgetScheduler requires async scheduling")

        raw_budget = os.environ.get(BUDGET_ENV, "0")
        try:
            budget = int(raw_budget)
        except ValueError as exc:
            raise ValueError(f"{BUDGET_ENV} must be an integer") from exc
        if budget != 0 and budget < self.max_num_running_reqs:
            raise ValueError(
                f"{BUDGET_ENV} must be 0 or at least max_num_seqs "
                f"({self.max_num_running_reqs})"
            )
        if budget and (
            not self.scheduler_config.enable_chunked_prefill
            or self.vllm_config.speculative_config is not None
        ):
            raise ValueError(
                "The conditional budget requires chunked prefill and ordinary decoding"
            )

        self.decode_budget_tokens = budget
        self._logged_budget_application = False
        logger.info(
            "DecodeBudgetScheduler initialized: native=%d, mixed_step_cap=%d (0 disables)",
            self.max_num_scheduled_tokens,
            budget,
        )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        native_budget = self.max_num_scheduled_tokens
        budget = self.decode_budget_tokens
        if budget == 0 or budget >= native_budget:
            return super().schedule(throttle_prefills=throttle_prefills)

        _, waiting = self.get_request_counts()
        if not waiting and not any(request.is_prefill_chunk for request in self.running):
            return super().schedule(throttle_prefills=throttle_prefills)

        # Native schedule increments current_step before checking decode eligibility.
        next_step = self.current_step + 1
        has_decode = any(
            not request.is_prefill_chunk
            and request.next_decode_eligible_step <= next_step
            and (
                0
                < request.num_output_tokens + request.num_output_placeholders
                < request.max_tokens
            )
            for request in self.running
        )
        if not has_decode:
            return super().schedule(throttle_prefills=throttle_prefills)

        if not self._logged_budget_application:
            logger.info("DecodeBudgetScheduler applied mixed-step cap: %d", budget)
            self._logged_budget_application = True

        # Both the native budget calculation and its end-of-step assertion use this field.
        self.max_num_scheduled_tokens = budget
        try:
            return super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = native_budget
