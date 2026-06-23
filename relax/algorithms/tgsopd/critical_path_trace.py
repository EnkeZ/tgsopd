# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Critical path trace helpers for TGSOPD rollout tail analysis."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TgsopdChunkTrace:
    chunk_id: int
    start_step: int
    worker_url: str
    route_mode: str
    draft_len: int
    drafted_tokens: int
    accepted_tokens: int
    recovered: bool
    chunk_start_ms: float
    student_http_start_ms: float
    student_http_end_ms: float
    teacher_wait_start_ms: float
    teacher_wait_end_ms: float
    recovery_start_ms: float | None
    recovery_end_ms: float | None
    chunk_end_ms: float
    active_samples_at_start: int
    active_samples_at_end: int

    def to_dict(self) -> dict[str, Any]:
        student_http_ms = max(0.0, self.student_http_end_ms - self.student_http_start_ms)
        teacher_wait_ms = max(0.0, self.teacher_wait_end_ms - self.teacher_wait_start_ms)
        recovery_ms = 0.0
        if self.recovery_start_ms is not None and self.recovery_end_ms is not None:
            recovery_ms = max(0.0, self.recovery_end_ms - self.recovery_start_ms)
        return {
            "chunk_id": int(self.chunk_id),
            "start_step": int(self.start_step),
            "worker_url": self.worker_url,
            "route_mode": self.route_mode,
            "draft_len": int(self.draft_len),
            "drafted_tokens": int(self.drafted_tokens),
            "accepted_tokens": int(self.accepted_tokens),
            "recovered": bool(self.recovered),
            "chunk_elapsed_ms": max(0.0, self.chunk_end_ms - self.chunk_start_ms),
            "student_http_ms": student_http_ms,
            "teacher_wait_ms": teacher_wait_ms,
            "recovery_ms": recovery_ms,
            "active_samples_at_start": int(self.active_samples_at_start),
            "active_samples_at_end": int(self.active_samples_at_end),
        }


@dataclass
class TgsopdSampleTrace:
    req_id: str
    sample_index: int
    started_at_ms: float
    chunks: list[TgsopdChunkTrace] = field(default_factory=list)


def new_sample_trace(*, req_id: str, sample_index: int, started_at_ms: float) -> TgsopdSampleTrace:
    return TgsopdSampleTrace(req_id=str(req_id), sample_index=int(sample_index), started_at_ms=float(started_at_ms))


def record_chunk_trace(trace: TgsopdSampleTrace, **kwargs: Any) -> None:
    trace.chunks.append(TgsopdChunkTrace(**kwargs))


def _worker_hash(worker_url: str) -> str:
    if not worker_url:
        return ""
    return hashlib.sha1(worker_url.encode("utf-8")).hexdigest()[:8]


def _coerce_active_value(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _tail_active_le_2_ms(chunks: list[dict[str, Any]]) -> float:
    total = 0.0
    for chunk in chunks:
        # Chunk-granularity tail time while no more than two samples remain active.
        active_at_start = _coerce_active_value(chunk.get("active_samples_at_start", 0))
        active_at_end = _coerce_active_value(chunk.get("active_samples_at_end", 0))
        if (active_at_start is not None and active_at_start <= 2) or (
            active_at_end is not None and active_at_end <= 2
        ):
            total += float(chunk.get("chunk_elapsed_ms", 0.0) or 0.0)
    return total


def _tail_active_le_2_chunks(chunks: list[dict[str, Any]]) -> int:
    count = 0
    for chunk in chunks:
        active_at_start = _coerce_active_value(chunk.get("active_samples_at_start", 0))
        active_at_end = _coerce_active_value(chunk.get("active_samples_at_end", 0))
        if (active_at_start is not None and active_at_start <= 2) or (
            active_at_end is not None and active_at_end <= 2
        ):
            count += 1
    return count


def _active_min_max(chunks: list[dict[str, Any]], key: str) -> tuple[int, int]:
    values = []
    for chunk in chunks:
        value = _coerce_active_value(chunk.get(key, 0))
        if value is not None:
            values.append(value)
    if not values:
        return 0, 0
    return min(values), max(values)


def should_disable_async_completion_trace(env: dict[str, str] | None = None) -> bool:
    if env is None:
        env = os.environ
    return env.get("TGSOPD_DISABLE_ASYNC_COMPLETION_TRACE") == "1"


def finalize_sample_trace(trace: TgsopdSampleTrace, *, completed_at_ms: float) -> dict[str, Any]:
    chunk_dicts = [chunk.to_dict() for chunk in trace.chunks]
    slowest_chunk = max(chunk_dicts, key=lambda item: float(item.get("chunk_elapsed_ms", 0.0) or 0.0), default={})
    active_start_min, active_start_max = _active_min_max(chunk_dicts, "active_samples_at_start")
    active_end_min, active_end_max = _active_min_max(chunk_dicts, "active_samples_at_end")
    return {
        "req_id": trace.req_id,
        "sample_index": trace.sample_index,
        "chunks": len(chunk_dicts),
        "recovery_chunks": sum(1 for chunk in chunk_dicts if chunk.get("recovered")),
        "sample_completion_ms": max(0.0, float(completed_at_ms) - trace.started_at_ms),
        "student_http_ms_sum": sum(float(chunk.get("student_http_ms", 0.0) or 0.0) for chunk in chunk_dicts),
        "teacher_wait_ms_sum": sum(float(chunk.get("teacher_wait_ms", 0.0) or 0.0) for chunk in chunk_dicts),
        "recovery_ms_sum": sum(float(chunk.get("recovery_ms", 0.0) or 0.0) for chunk in chunk_dicts),
        "tail_active_le_2_ms": _tail_active_le_2_ms(chunk_dicts),
        "active_start_min": active_start_min,
        "active_start_max": active_start_max,
        "active_end_min": active_end_min,
        "active_end_max": active_end_max,
        "tail_active_le_2_chunks": _tail_active_le_2_chunks(chunk_dicts),
        "slowest_worker_url": str(slowest_chunk.get("worker_url", "") or ""),
        "slowest_worker_url_hash": _worker_hash(str(slowest_chunk.get("worker_url", "") or "")),
        "chunk_traces": chunk_dicts,
    }


def _coerce_active_samples(value: Any) -> int:
    coerced = _coerce_active_value(value)
    if coerced is None:
        return 0
    return coerced


def _coerce_summary_ints(sample_summaries: list[dict[str, Any]], key: str) -> list[int]:
    values = []
    for item in sample_summaries:
        value = _coerce_active_value(item.get(key, 0))
        if value is not None:
            values.append(value)
    return values


def attach_tgsopd_group_active_state(samples: list[Any], *, active_samples: int) -> dict[str, int]:
    state = {"active_samples": int(active_samples)}
    for sample in samples:
        metadata = getattr(sample, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
            sample.metadata = metadata
        metadata["_tgsopd_group_active_state"] = state
        metadata["tgsopd_active_samples"] = int(active_samples)
    return state


def read_tgsopd_active_samples(sample: Any) -> int:
    metadata = getattr(sample, "metadata", None)
    if not isinstance(metadata, dict):
        return 0
    active_state = metadata.get("_tgsopd_group_active_state")
    if isinstance(active_state, dict) and "active_samples" in active_state:
        return _coerce_active_samples(active_state.get("active_samples"))
    return _coerce_active_samples(metadata.get("tgsopd_active_samples", 0))


def _nearest_rank(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    index = math.ceil(len(sorted_values) * quantile) - 1
    index = max(0, min(len(sorted_values) - 1, index))
    return sorted_values[index]


def summarize_group_tail(sample_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    if not sample_summaries:
        return {}
    completion_ms = [float(item.get("sample_completion_ms", 0.0) or 0.0) for item in sample_summaries]
    slowest = max(sample_summaries, key=lambda item: float(item.get("sample_completion_ms", 0.0) or 0.0))
    median = _nearest_rank(completion_ms, 0.5)
    max_done = max(completion_ms)
    active_start_min_values = _coerce_summary_ints(sample_summaries, "active_start_min")
    active_start_max_values = _coerce_summary_ints(sample_summaries, "active_start_max")
    active_end_min_values = _coerce_summary_ints(sample_summaries, "active_end_min")
    active_end_max_values = _coerce_summary_ints(sample_summaries, "active_end_max")
    tail_active_le_2_chunk_values = _coerce_summary_ints(sample_summaries, "tail_active_le_2_chunks")
    return {
        "tgsopd_tail/sample_count": len(sample_summaries),
        "tgsopd_tail/sample_done_ms/median": median,
        "tgsopd_tail/sample_done_ms/p90": _nearest_rank(completion_ms, 0.9),
        "tgsopd_tail/sample_done_ms/max": max_done,
        "tgsopd_tail/last_minus_median_ms": max(0.0, max_done - median),
        "tgsopd_tail/tail_active_le_2_ms/max": max(
            float(item.get("tail_active_le_2_ms", 0.0) or 0.0) for item in sample_summaries
        ),
        "tgsopd_tail/active_start_min/min": min(active_start_min_values, default=0),
        "tgsopd_tail/active_start_max/max": max(active_start_max_values, default=0),
        "tgsopd_tail/active_end_min/min": min(active_end_min_values, default=0),
        "tgsopd_tail/active_end_max/max": max(active_end_max_values, default=0),
        "tgsopd_tail/tail_active_le_2_chunks/max": max(tail_active_le_2_chunk_values, default=0),
        "tgsopd_tail/slowest_sample_index": int(slowest.get("sample_index", -1)),
        "tgsopd_tail/slowest_sample_chunks": int(slowest.get("chunks", 0) or 0),
        "tgsopd_tail/slowest_sample_recovery_chunks": int(slowest.get("recovery_chunks", 0) or 0),
        "tgsopd_tail/slowest_worker_url_hash": _worker_hash(str(slowest.get("slowest_worker_url", "") or "")),
        "tgsopd_tail/student_http_ms_sum/max": max(
            float(item.get("student_http_ms_sum", 0.0) or 0.0) for item in sample_summaries
        ),
        "tgsopd_tail/teacher_wait_ms_sum/max": max(
            float(item.get("teacher_wait_ms_sum", 0.0) or 0.0) for item in sample_summaries
        ),
    }


async def run_group_generation_tasks_ordered(tasks: list[asyncio.Task]) -> list[Any]:
    indexed_tasks = {task: index for index, task in enumerate(tasks)}
    results: list[Any] = [None] * len(tasks)
    pending = set(tasks)
    completion_rank = 0
    active_state: dict[str, int] | None = None
    try:
        while pending:
            done = [task for task in pending if task.done()]
            if not done:
                done_set, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                done = list(done_set)
            for task in sorted(done, key=indexed_tasks.__getitem__):
                pending.remove(task)
                index = indexed_tasks[task]
                sample = await task
                if sample is not None:
                    metadata = getattr(sample, "metadata", None)
                    if metadata is None:
                        metadata = {}
                        sample.metadata = metadata
                    if isinstance(metadata, dict):
                        candidate_state = metadata.get("_tgsopd_group_active_state")
                        if isinstance(candidate_state, dict):
                            active_state = candidate_state
                        metadata["tgsopd_group_completion_rank"] = completion_rank
                        metadata["tgsopd_active_samples"] = len(tasks) - completion_rank
                completion_rank += 1
                if active_state is not None:
                    active_state["active_samples"] = len(tasks) - completion_rank
                results[index] = sample
    except asyncio.CancelledError:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        raise
    return results


def aggregate_tgsopd_tail_metrics(samples: list[Any]) -> dict[str, float | int]:
    sample_summaries = []
    for sample in samples:
        metadata = getattr(sample, "metadata", None)
        if not isinstance(metadata, dict):
            continue
        summary = metadata.get("tgsopd_critical_path")
        if isinstance(summary, dict):
            sample_summaries.append(summary)
    return {
        key: value
        for key, value in summarize_group_tail(sample_summaries).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _collect_timing_from_samples(samples: list[Any]) -> dict[str, list[float]]:
    collected: dict[str, list[float]] = {}
    for sample in samples:
        metadata = getattr(sample, "metadata", None)
        if not isinstance(metadata, dict):
            continue
        timing = metadata.get("_timing")
        if not isinstance(timing, dict):
            continue
        for key, value in timing.items():
            collected.setdefault(key, []).append(value)
    return collected


def aggregate_rollout_timing(all_samples: list[Any], get_samples_times: list[float]) -> dict[str, float | int]:
    timing_data = _collect_timing_from_samples(all_samples)
    metrics: dict[str, float | int] = {}

    for phase in ("image_processor", "mm_encode", "generate", "post_generate"):
        values = timing_data.get(phase, [])
        if not values:
            continue
        metrics[f"perf_detail/rollout/{phase}_time/mean"] = sum(values) / len(values)
        metrics[f"perf_detail/rollout/{phase}_time/max"] = max(values)

    if get_samples_times:
        metrics["perf_detail/rollout/get_samples_time/total"] = sum(get_samples_times)
        metrics["perf_detail/rollout/get_samples_time/mean"] = sum(get_samples_times) / len(get_samples_times)

    metrics.update(aggregate_tgsopd_tail_metrics(all_samples))
    return metrics
