# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import os
import time
from argparse import Namespace
from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass
class StudentDraftRequest:
    url: str
    payload: dict[str, Any]
    headers: dict[str, str] | None
    routing_key: str | None
    req_id: str
    start_step: int
    queued_at: float
    timeout_ms: int | None = None


@dataclass
class StudentDraftResult:
    response: dict[str, Any]
    queue_wait_ms: float
    http_ms: float
    flush_size: int
    mode: str
    physical_http_calls: float = 1.0


@dataclass
class _PendingRequest:
    request: StudentDraftRequest
    future: asyncio.Future[StudentDraftResult]


@dataclass
class _Lane:
    pending: list[_PendingRequest]
    timer: asyncio.TimerHandle | None = None


PostFn = Callable[..., Awaitable[Any]]

_STUDENT_DRAFT_COALESCERS: dict[tuple[int, int, int, int, str, str], "StudentDraftCoalescer"] = {}


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int_config(args: Namespace, attr: str, env_name: str, default: int) -> int:
    value = getattr(args, attr, None)
    if value is None:
        value = os.environ.get(env_name, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _get_str_config(args: Namespace, attr: str, env_name: str, default: str) -> str:
    value = getattr(args, attr, None)
    if value is None:
        value = os.environ.get(env_name, default)
    return str(value or default)


def is_student_draft_coalescer_enabled(args: Namespace) -> bool:
    value = getattr(args, "tgsopd_zmq_draft_coalesce_student", None)
    if value is None:
        return _env_flag("TGSOPD_ZMQ_DRAFT_COALESCE_STUDENT", default=False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def get_student_draft_coalescer(args: Namespace, post_fn: PostFn) -> "StudentDraftCoalescer":
    mode = str(
        getattr(
            args,
            "tgsopd_zmq_draft_coalesce_mode",
            os.environ.get("TGSOPD_ZMQ_DRAFT_COALESCE_MODE", "single"),
        )
        or "single"
    )
    if mode not in {"single", "batch"}:
        raise ValueError(f"Unsupported TGSOPD student draft coalescer mode: {mode}")
    lane_key_mode = _get_str_config(
        args,
        "tgsopd_zmq_draft_coalesce_lane_key",
        "TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY",
        "routing",
    )
    if lane_key_mode not in {"routing", "url"}:
        raise ValueError(f"Unsupported TGSOPD student draft coalescer lane key mode: {lane_key_mode}")
    window_ms = _get_int_config(
        args,
        "tgsopd_zmq_draft_coalesce_window_ms",
        "TGSOPD_ZMQ_DRAFT_COALESCE_WINDOW_MS",
        5,
    )
    max_batch_size = _get_int_config(
        args,
        "tgsopd_zmq_draft_coalesce_max_batch_size",
        "TGSOPD_ZMQ_DRAFT_COALESCE_MAX_BATCH_SIZE",
        8,
    )
    max_inflight = _get_int_config(
        args,
        "tgsopd_zmq_draft_coalesce_max_inflight",
        "TGSOPD_ZMQ_DRAFT_COALESCE_MAX_INFLIGHT",
        8,
    )
    key = (id(post_fn), max(0, window_ms), max(1, max_batch_size), max(1, max_inflight), mode, lane_key_mode)
    coalescer = _STUDENT_DRAFT_COALESCERS.get(key)
    if coalescer is None:
        coalescer = StudentDraftCoalescer(
            post_fn=post_fn,
            window_ms=window_ms,
            max_batch_size=max_batch_size,
            max_inflight=max_inflight,
            mode=mode,
            lane_key_mode=lane_key_mode,
        )
        _STUDENT_DRAFT_COALESCERS[key] = coalescer
    return coalescer


class StudentDraftCoalescer:
    def __init__(
        self,
        post_fn: Callable[..., Awaitable[Any]],
        window_ms: int,
        max_batch_size: int,
        max_inflight: int,
        mode: str = "single",
        lane_key_mode: str = "routing",
    ) -> None:
        self._post_fn = post_fn
        self._window_s = max(0, window_ms) / 1000.0
        self._max_batch_size = max(1, max_batch_size)
        self._mode = str(mode or "single")
        if self._mode not in {"single", "batch"}:
            raise ValueError(f"Unsupported TGSOPD student draft coalescer mode: {self._mode}")
        self._lane_key_mode = str(lane_key_mode or "routing")
        if self._lane_key_mode not in {"routing", "url"}:
            raise ValueError(f"Unsupported TGSOPD student draft coalescer lane key mode: {self._lane_key_mode}")
        self._lanes: dict[tuple[str, str | None], _Lane] = {}
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(max(1, max_inflight))

    def _lane_key(self, request: StudentDraftRequest) -> tuple[str, str | None]:
        if self._lane_key_mode == "url":
            return (request.url, None)
        return (request.url, request.routing_key)

    async def submit(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None,
        req_id: str,
        start_step: int,
        routing_key: str | None = None,
        timeout_ms: int | None = None,
    ) -> StudentDraftResult:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[StudentDraftResult] = loop.create_future()
        if routing_key is None and headers is not None:
            routing_key = headers.get("X-SMG-Routing-Key")
        request = StudentDraftRequest(
            url=url,
            payload=payload,
            headers=headers,
            routing_key=routing_key,
            req_id=req_id,
            start_step=start_step,
            queued_at=time.perf_counter(),
            timeout_ms=timeout_ms,
        )
        pending = _PendingRequest(request=request, future=future)
        lane_key = self._lane_key(request)

        async with self._lock:
            lane = self._lanes.get(lane_key)
            if lane is None:
                lane = _Lane(pending=[])
                self._lanes[lane_key] = lane
            lane.pending.append(pending)
            if len(lane.pending) >= self._max_batch_size:
                if lane.timer is not None:
                    lane.timer.cancel()
                    lane.timer = None
                loop.create_task(self._flush_lane(lane_key))
            elif lane.timer is None:
                lane.timer = loop.call_later(
                    self._window_s,
                    lambda: asyncio.create_task(self._flush_lane(lane_key)),
                )

        try:
            if timeout_ms is None:
                return await future
            return await asyncio.wait_for(future, timeout=timeout_ms / 1000.0)
        except asyncio.CancelledError:
            future.cancel()
            await self._drop_pending(lane_key, future)
            raise
        except TimeoutError:
            future.cancel()
            await self._drop_pending(lane_key, future)
            raise

    async def _drop_pending(
        self, lane_key: tuple[str, str | None], future: asyncio.Future[StudentDraftResult]
    ) -> None:
        async with self._lock:
            lane = self._lanes.get(lane_key)
            if lane is None:
                return
            lane.pending = [pending for pending in lane.pending if pending.future is not future]
            if not lane.pending:
                if lane.timer is not None:
                    lane.timer.cancel()
                self._lanes.pop(lane_key, None)

    async def _flush_lane(self, lane_key: tuple[str, str | None]) -> None:
        async with self._lock:
            lane = self._lanes.pop(lane_key, None)
            if lane is None:
                return
            if lane.timer is not None:
                lane.timer.cancel()
                lane.timer = None
            pending = [item for item in lane.pending if not item.future.cancelled()]

        if not pending:
            return

        flush_size = len(pending)
        if self._mode == "batch":
            await self._post_batch(pending, flush_size)
            return
        await asyncio.gather(*(self._post_one(item, flush_size) for item in pending))

    async def _post_batch(self, pending: list[_PendingRequest], flush_size: int) -> None:
        active = [item for item in pending if not item.future.cancelled()]
        if not active:
            return
        first_request = active[0].request
        batched_payload = {
            "input_ids": [item.request.payload["input_ids"] for item in active],
            "sampling_params": [item.request.payload["sampling_params"] for item in active],
            "return_logprob": [item.request.payload.get("return_logprob", False) for item in active],
            "rid": [item.request.payload.get("rid") for item in active],
        }
        queue_wait_ms = [(time.perf_counter() - item.request.queued_at) * 1000.0 for item in active]
        started_at = time.perf_counter()
        try:
            async with self._semaphore:
                response = await self._post_fn(first_request.url, batched_payload, headers=first_request.headers)
            http_ms = (time.perf_counter() - started_at) * 1000.0
            responses = self._split_batch_response(response, active)
        except Exception:
            await asyncio.gather(*(self._post_one(item, flush_size) for item in active))
            return
        for item, item_response, item_queue_wait_ms in zip(active, responses, queue_wait_ms):
            if not item.future.cancelled():
                item.future.set_result(
                    StudentDraftResult(
                        response=item_response,
                        queue_wait_ms=item_queue_wait_ms,
                        http_ms=http_ms,
                        flush_size=flush_size,
                        mode="batch",
                        physical_http_calls=1.0 / float(len(active)),
                    )
                )

    def _split_batch_response(self, response: Any, pending: list[_PendingRequest]) -> list[dict[str, Any]]:
        if not isinstance(response, list) or len(response) != len(pending):
            raise ValueError("Unsupported batched student draft response shape")
        pending_rids = [item.request.payload.get("rid") for item in pending]
        if all(rid is not None for rid in pending_rids) and all(isinstance(item, dict) for item in response):
            by_rid = {item.get("rid"): item for item in response if item.get("rid") is not None}
            if len(by_rid) == len(pending):
                return [by_rid[rid] for rid in pending_rids]
        if all(isinstance(item, dict) for item in response):
            return response
        raise ValueError("Unsupported batched student draft response item shape")

    async def _post_one(self, pending: _PendingRequest, flush_size: int) -> None:
        if pending.future.cancelled():
            return
        queue_wait_ms = (time.perf_counter() - pending.request.queued_at) * 1000.0
        started_at = time.perf_counter()
        try:
            async with self._semaphore:
                response = await self._post_fn(
                    pending.request.url, pending.request.payload, headers=pending.request.headers
                )
            http_ms = (time.perf_counter() - started_at) * 1000.0
            if not pending.future.cancelled():
                pending.future.set_result(
                    StudentDraftResult(
                        response=response,
                        queue_wait_ms=queue_wait_ms,
                        http_ms=http_ms,
                        flush_size=flush_size,
                        mode="single",
                    )
                )
        except Exception as exc:
            if not pending.future.cancelled():
                pending.future.set_exception(exc)
