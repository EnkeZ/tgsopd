# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from dataclasses import dataclass

from relax.algorithms.tgsopd.paired_decode_scheduler import PairedDecodeScheduler, RequestState


@dataclass(frozen=True)
class PairedDecodeWork:
    req_id: str
    step: int
    top_k_ids: list[int]
    top_k_log_probs: list[float] | None


class PairedDecodeAdapter:
    def __init__(self, step_timeout_ms: int, now_ms: int = 0):
        self._scheduler = PairedDecodeScheduler(step_timeout_ms=step_timeout_ms, now_ms=now_ms)

    def add_request(self, req_id: str, now_ms: int | None = None) -> RequestState:
        return self._scheduler.add_request(req_id, now_ms=now_ms)

    def get_state(self, req_id: str) -> RequestState:
        return self._scheduler.get_state(req_id)

    def teacher_topk_ready(
        self,
        req_id: str,
        step: int,
        top_k_ids: list[int],
        top_k_log_probs: list[float] | None = None,
        now_ms: int | None = None,
    ) -> None:
        self._scheduler.mark_teacher_topk_ready(
            req_id,
            step,
            top_k_ids,
            top_k_log_probs=top_k_log_probs,
            now_ms=now_ms,
        )

    def pop_student_work(self) -> list[PairedDecodeWork]:
        ready = self._scheduler.pop_ready_requests()
        return [
            PairedDecodeWork(
                req_id=state.req_id,
                step=state.step,
                top_k_ids=list(state.teacher_topk["top_k_ids"]),
                top_k_log_probs=(
                    list(state.teacher_topk["top_k_log_probs"])
                    if state.teacher_topk is not None and state.teacher_topk["top_k_log_probs"] is not None
                    else None
                ),
            )
            for state in ready
            if state.teacher_topk is not None
        ]

    def student_token_ready(self, req_id: str, step: int, token_id: int, now_ms: int | None = None) -> None:
        self._scheduler.mark_student_token_ready(req_id, step, token_id, now_ms=now_ms)

    def finish_request(self, req_id: str, now_ms: int | None = None) -> None:
        self._scheduler.finish_request(req_id, now_ms=now_ms)

    def abort_request(self, req_id: str, reason: str = "aborted", now_ms: int | None = None) -> None:
        self._scheduler.abort_request(req_id, reason=reason, now_ms=now_ms)

    def tick(self, now_ms: int) -> list[str]:
        return self._scheduler.tick(now_ms)
