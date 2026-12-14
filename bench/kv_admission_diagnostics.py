"""Observe which native KV capacity check stops a waiting request."""

from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus

from decode_budget_diagnostics import DecodeBudgetDiagnostics


logger = init_logger("vllm.kv_admission_diagnostics")


class KVAdmissionDiagnostics(DecodeBudgetDiagnostics):
    """Record native allocator outcomes without retrying or altering allocation."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.admission_attempts = 0
        self.full_sequence_rejections = 0
        self.chunk_rejections = 0
        self.unclassified_rejections = 0
        self.capped_waiting_steps_with_full_sequence_rejection = 0
        self.capped_waiting_steps_with_kv_rejection = 0
        self._observing_admission = False
        self._last_check = None
        self._step_full_sequence_rejection = False
        self._step_kv_rejection = False

        manager = self.kv_cache_manager
        self._native_allocate_slots = manager.allocate_slots
        self._native_count_blocks = manager.coordinator.get_num_blocks_to_allocate
        manager.allocate_slots = self._observe_allocate_slots
        manager.coordinator.get_num_blocks_to_allocate = self._observe_count_blocks

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._step_full_sequence_rejection = False
        self._step_kv_rejection = False
        return super().schedule(throttle_prefills=throttle_prefills)

    def _observe_count_blocks(self, *args, **kwargs):
        blocks = self._native_count_blocks(*args, **kwargs)
        if self._observing_admission:
            self._last_check = "full" if kwargs.get("apply_admission_cap") else "chunk"
        return blocks

    def _observe_allocate_slots(self, request, *args, **kwargs):
        if request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            return self._native_allocate_slots(request, *args, **kwargs)

        self.admission_attempts += 1
        self._last_check = None
        self._observing_admission = True
        try:
            blocks = self._native_allocate_slots(request, *args, **kwargs)
        finally:
            self._observing_admission = False

        # The installed allocate_slots returns None immediately after either check fails.
        if blocks is None:
            self._step_kv_rejection = True
            if self._last_check == "full":
                self.full_sequence_rejections += 1
                self._step_full_sequence_rejection = True
            elif self._last_check == "chunk":
                self.chunk_rejections += 1
            else:
                self.unclassified_rejections += 1
        return blocks

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        if (
            self._step_kv_rejection
            and scheduler_output.total_num_scheduled_tokens > 0
            and self.max_num_scheduled_tokens < self.native_budget
            and self.get_request_counts()[1] > 0
        ):
            self.capped_waiting_steps_with_full_sequence_rejection += (
                self._step_full_sequence_rejection
            )
            self.capped_waiting_steps_with_kv_rejection += 1
        super()._update_after_schedule(scheduler_output)

    def _report(self, reason: str) -> None:
        super()._report(reason)
        logger.info(
            "KV admission counters (%s): steps=%d attempts=%d full_rejected=%d "
            "chunk_rejected=%d unclassified=%d capped_waiting_full_rejected=%d "
            "capped_waiting_kv_rejected=%d",
            reason,
            self.steps,
            self.admission_attempts,
            self.full_sequence_rejections,
            self.chunk_rejections,
            self.unclassified_rejections,
            self.capped_waiting_steps_with_full_sequence_rejection,
            self.capped_waiting_steps_with_kv_rejection,
        )
