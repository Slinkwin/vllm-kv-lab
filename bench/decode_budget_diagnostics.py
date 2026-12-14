"""Count real scheduler outputs while replaying the decode budget prototype."""

from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput

from decode_budget_scheduler_v2 import DecodeBudgetScheduler


logger = init_logger("vllm.decode_budget_diagnostics")


class DecodeBudgetDiagnostics(DecodeBudgetScheduler):
    """Observe the v2 policy without changing its scheduling decisions."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.native_budget = self.max_num_scheduled_tokens
        self.steps = 0
        self.capped_steps = 0
        self.capped_steps_at_limit = 0
        self.capped_steps_with_waiting = 0
        self.uncapped_steps_above_cap = 0
        self.last_reported_step = 0

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        tokens = scheduler_output.total_num_scheduled_tokens
        if tokens == 0:
            return

        # schedule() restores this limit only after the native call returns.
        budget = self.max_num_scheduled_tokens
        self.steps += 1
        if budget < self.native_budget:
            self.capped_steps += 1
            self.capped_steps_at_limit += tokens == budget
            self.capped_steps_with_waiting += self.get_request_counts()[1] > 0
        elif 0 < self.decode_budget_tokens < tokens:
            self.uncapped_steps_above_cap += 1

        if self.steps % 256 == 0:
            self._report("periodic")

    def update_from_output(self, scheduler_output, model_runner_output):
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if self.last_reported_step < self.steps and self.get_request_counts() == (0, 0):
            self._report("idle")
        return outputs

    def _report(self, reason: str) -> None:
        logger.info(
            "Decode budget counters (%s): steps=%d capped=%d capped_at_limit=%d "
            "capped_with_waiting=%d uncapped_above_cap=%d",
            reason,
            self.steps,
            self.capped_steps,
            self.capped_steps_at_limit,
            self.capped_steps_with_waiting,
            self.uncapped_steps_above_cap,
        )
        self.last_reported_step = self.steps
