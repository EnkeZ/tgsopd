# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, TypedDict


RequestStatus = Literal["waiting_teacher", "ready_student", "aborted", "finished"]


class TeacherTopK(TypedDict):
    top_k_ids: list[int]
    top_k_log_probs: list[float] | None


@dataclass
class RequestState:
    req_id: str
    step: int = 0
    status: RequestStatus = "waiting_teacher"
    teacher_topk: TeacherTopK | None = None
    last_student_token: int | None = None
    last_progress_ms: int = 0
    abort_reason: str | None = None


class PairedDecodeScheduler:
    def __init__(self, step_timeout_ms: int, now_ms: int = 0):
        self.step_timeout_ms = step_timeout_ms
        self.now_ms = now_ms
        self._requests: dict[str, RequestState] = {}
        self._ready_queue: deque[tuple[str, int]] = deque()

    def add_request(self, req_id: str, now_ms: int | None = None) -> RequestState:
        if req_id in self._requests:
            raise ValueError(f"request already exists: {req_id}")
        state = RequestState(req_id=req_id, last_progress_ms=self._resolve_now_ms(now_ms))
        self._requests[req_id] = state
        return state

    def get_state(self, req_id: str) -> RequestState:
        return self._requests[req_id]

    def mark_teacher_topk_ready(
        self,
        req_id: str,
        step: int,
        top_k_ids: list[int],
        top_k_log_probs: list[float] | None = None,
        now_ms: int | None = None,
    ) -> None:
        state = self._requests[req_id]
        if state.status != "waiting_teacher" or state.step != step:
            return

        if top_k_log_probs is not None and len(top_k_log_probs) != len(top_k_ids):
            raise ValueError("top_k_log_probs must have the same length as top_k_ids")

        state.teacher_topk = {
            "top_k_ids": list(top_k_ids),
            "top_k_log_probs": list(top_k_log_probs) if top_k_log_probs is not None else None,
        }
        state.status = "ready_student"
        state.last_progress_ms = self._resolve_now_ms(now_ms)
        self._ready_queue.append((req_id, step))

    def mark_student_token_ready(self, req_id: str, step: int, token_id: int, now_ms: int | None = None) -> None:
        state = self._requests[req_id]
        if state.status != "ready_student" or state.step != step:
            return
        if state.teacher_topk is not None and token_id not in state.teacher_topk["top_k_ids"]:
            raise ValueError(f"student token {token_id} is not in teacher top-k for request {req_id} step {step}")

        state.last_student_token = token_id
        state.step += 1
        state.status = "waiting_teacher"
        state.teacher_topk = None
        state.last_progress_ms = self._resolve_now_ms(now_ms)

    def pop_ready_requests(self) -> list[RequestState]:
        ready = []
        while self._ready_queue:
            req_id, step = self._ready_queue.popleft()
            state = self._requests[req_id]
            if state.status == "ready_student" and state.step == step:
                ready.append(state)
        return ready

    def abort_request(self, req_id: str, reason: str = "aborted", now_ms: int | None = None) -> None:
        state = self._requests[req_id]
        if state.status in {"aborted", "finished"}:
            return
        state.status = "aborted"
        state.abort_reason = reason
        state.last_progress_ms = self._resolve_now_ms(now_ms)

    def finish_request(self, req_id: str, now_ms: int | None = None) -> None:
        state = self._requests[req_id]
        if state.status in {"aborted", "finished"}:
            return
        state.status = "finished"
        state.last_progress_ms = self._resolve_now_ms(now_ms)

    def tick(self, now_ms: int) -> list[str]:
        self.now_ms = now_ms
        aborted = []
        for req_id, state in self._requests.items():
            if state.status in {"aborted", "finished"}:
                continue
            if now_ms - state.last_progress_ms > self.step_timeout_ms:
                self.abort_request(req_id, reason="timeout", now_ms=now_ms)
                aborted.append(req_id)
        return aborted

    def _resolve_now_ms(self, now_ms: int | None) -> int:
        if now_ms is not None:
            self.now_ms = now_ms
        return self.now_ms
