# TGSOPD Rollout Tail Trace Async Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first rollout-tail optimization stage for TGSOPD: per-sample/per-chunk critical path trace plus a safe sample-level async completion state machine that preserves current train-batch semantics.

**Architecture:** Keep SGLang and normal `/generate` untouched. Add a small Relax-side trace utility for chunk/sample timing, integrate it only inside `zmq_draft_verify_generate.py`, then aggregate per-group tail metrics in `sglang_rollout.py`. Replace the group-level `asyncio.gather` barrier implementation with an order-preserving `asyncio.as_completed`/`asyncio.wait` state machine that records sample completion order and tail-active windows without changing how many samples enter the training batch.

**Tech Stack:** Python 3.10+, asyncio, dataclasses, pytest, Relax `Sample.metadata`, existing TGSOPD custom generation path.

---

## File Structure

- Create `relax/algorithms/tgsopd/critical_path_trace.py`
  - Responsibility: pure, testable trace data structures and aggregation helpers.
  - Must not import Ray, SGLang, HTTP utilities, or tokenizer code.
  - Exposes:
    - `TgsopdChunkTrace`
    - `TgsopdSampleTrace`
    - `new_sample_trace()`
    - `record_chunk_trace()`
    - `finalize_sample_trace()`
    - `summarize_group_tail()`
- Create `tests/algorithms/tgsopd/test_critical_path_trace.py`
  - Unit tests for per-chunk elapsed fields, sample summary, percentiles, slowest sample, and tail-active≤2 duration.
- Modify `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Responsibility: instrument the existing outer-http draft/verify loop with optional critical-path trace fields.
  - Store trace summary under `sample.metadata["tgsopd_critical_path"]` and keep existing `sample.metadata["tgsopd_zmq_draft_verify"]` unchanged except for a few scalar tail fields copied from the summary.
- Modify `relax/engine/rollout/sglang_rollout.py`
  - Responsibility: add order-preserving sample-level async state machine for group generation and aggregate TGSOPD tail metrics from completed samples.
  - Preserve result order, reward behavior, evaluation behavior, OPD behavior, and abort semantics.
- Create `tests/engine/rollout/test_tgsopd_tail_async.py`
  - Unit tests for async completion order, original order preservation, and group tail metrics aggregation without requiring SGLang/Ray.

## Guardrails

- Do not modify SGLang repositories in this plan.
- Do not change normal SGLang `/generate` behavior.
- Do not change train-batch semantics: the group still returns the same number of samples, in the same order, before reward computation.
- Do not enable active-pool replacement or dropping stragglers in this plan.
- Do not emit full token lists into logs; trace metadata may include counts, durations, chunk IDs, route/worker ID, and request IDs only.
- Keep new logging compact and opt-in through existing metadata/metrics path; avoid per-chunk log spam.

---

### Task 1: Add pure critical-path trace helpers

**Files:**
- Create: `relax/algorithms/tgsopd/critical_path_trace.py`
- Create: `tests/algorithms/tgsopd/test_critical_path_trace.py`

- [ ] **Step 1: Write failing tests for chunk/sample trace aggregation**

Create `tests/algorithms/tgsopd/test_critical_path_trace.py` with this content:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.algorithms.tgsopd.critical_path_trace import (
    finalize_sample_trace,
    new_sample_trace,
    record_chunk_trace,
    summarize_group_tail,
)


def test_record_chunk_trace_computes_stage_durations_and_sample_summary():
    trace = new_sample_trace(req_id="req-1", sample_index=3, started_at_ms=1000.0)

    record_chunk_trace(
        trace,
        chunk_id=0,
        start_step=0,
        worker_url="http://worker-a:30000",
        route_mode="direct_worker",
        draft_len=32,
        drafted_tokens=32,
        accepted_tokens=30,
        recovered=True,
        chunk_start_ms=1000.0,
        student_http_start_ms=1010.0,
        student_http_end_ms=1110.0,
        teacher_wait_start_ms=1115.0,
        teacher_wait_end_ms=1195.0,
        recovery_start_ms=1200.0,
        recovery_end_ms=1204.0,
        chunk_end_ms=1210.0,
        active_samples_at_start=6,
        active_samples_at_end=6,
    )
    record_chunk_trace(
        trace,
        chunk_id=1,
        start_step=31,
        worker_url="http://worker-a:30000",
        route_mode="direct_worker",
        draft_len=16,
        drafted_tokens=16,
        accepted_tokens=16,
        recovered=False,
        chunk_start_ms=1210.0,
        student_http_start_ms=1220.0,
        student_http_end_ms=1270.0,
        teacher_wait_start_ms=1270.0,
        teacher_wait_end_ms=1295.0,
        recovery_start_ms=None,
        recovery_end_ms=None,
        chunk_end_ms=1300.0,
        active_samples_at_start=2,
        active_samples_at_end=1,
    )

    summary = finalize_sample_trace(trace, completed_at_ms=1300.0)

    assert summary["req_id"] == "req-1"
    assert summary["sample_index"] == 3
    assert summary["chunks"] == 2
    assert summary["recovery_chunks"] == 1
    assert summary["sample_completion_ms"] == 300.0
    assert summary["student_http_ms_sum"] == 150.0
    assert summary["teacher_wait_ms_sum"] == 105.0
    assert summary["recovery_ms_sum"] == 4.0
    assert summary["tail_active_le_2_ms"] == 90.0
    assert summary["slowest_worker_url"] == "http://worker-a:30000"
    assert summary["chunk_traces"][0]["student_http_ms"] == 100.0
    assert summary["chunk_traces"][0]["teacher_wait_ms"] == 80.0
    assert summary["chunk_traces"][1]["recovery_ms"] == 0.0


def test_summarize_group_tail_reports_percentiles_and_slowest_sample():
    sample_summaries = [
        {
            "req_id": "req-fast",
            "sample_index": 0,
            "sample_completion_ms": 100.0,
            "chunks": 4,
            "recovery_chunks": 0,
            "tail_active_le_2_ms": 0.0,
            "student_http_ms_sum": 40.0,
            "teacher_wait_ms_sum": 30.0,
            "slowest_worker_url": "http://worker-a:30000",
        },
        {
            "req_id": "req-mid",
            "sample_index": 1,
            "sample_completion_ms": 200.0,
            "chunks": 5,
            "recovery_chunks": 1,
            "tail_active_le_2_ms": 40.0,
            "student_http_ms_sum": 70.0,
            "teacher_wait_ms_sum": 60.0,
            "slowest_worker_url": "http://worker-b:30000",
        },
        {
            "req_id": "req-slow",
            "sample_index": 2,
            "sample_completion_ms": 500.0,
            "chunks": 9,
            "recovery_chunks": 3,
            "tail_active_le_2_ms": 260.0,
            "student_http_ms_sum": 240.0,
            "teacher_wait_ms_sum": 90.0,
            "slowest_worker_url": "http://worker-c:30000",
        },
    ]

    summary = summarize_group_tail(sample_summaries)

    assert summary == {
        "tgsopd_tail/sample_count": 3,
        "tgsopd_tail/sample_done_ms/median": 200.0,
        "tgsopd_tail/sample_done_ms/p90": 500.0,
        "tgsopd_tail/sample_done_ms/max": 500.0,
        "tgsopd_tail/last_minus_median_ms": 300.0,
        "tgsopd_tail/tail_active_le_2_ms/max": 260.0,
        "tgsopd_tail/slowest_sample_index": 2,
        "tgsopd_tail/slowest_sample_chunks": 9,
        "tgsopd_tail/slowest_sample_recovery_chunks": 3,
        "tgsopd_tail/slowest_worker_url_hash": "f3bd4a26",
        "tgsopd_tail/student_http_ms_sum/max": 240.0,
        "tgsopd_tail/teacher_wait_ms_sum/max": 90.0,
    }
```

- [ ] **Step 2: Run the RED tests**

Run from `Relax/`:

```bash
pytest tests/algorithms/tgsopd/test_critical_path_trace.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'relax.algorithms.tgsopd.critical_path_trace'`.

- [ ] **Step 3: Implement the pure trace helper module**

Create `relax/algorithms/tgsopd/critical_path_trace.py` with this content:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Critical path trace helpers for TGSOPD rollout tail analysis."""

from __future__ import annotations

import hashlib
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


def _tail_active_le_2_ms(chunks: list[dict[str, Any]]) -> float:
    total = 0.0
    for chunk in chunks:
        if int(chunk.get("active_samples_at_start", 0) or 0) <= 2 or int(chunk.get("active_samples_at_end", 0) or 0) <= 2:
            total += float(chunk.get("chunk_elapsed_ms", 0.0) or 0.0)
    return total


def finalize_sample_trace(trace: TgsopdSampleTrace, *, completed_at_ms: float) -> dict[str, Any]:
    chunk_dicts = [chunk.to_dict() for chunk in trace.chunks]
    slowest_chunk = max(chunk_dicts, key=lambda item: float(item.get("chunk_elapsed_ms", 0.0) or 0.0), default={})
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
        "slowest_worker_url": str(slowest_chunk.get("worker_url", "") or ""),
        "slowest_worker_url_hash": _worker_hash(str(slowest_chunk.get("worker_url", "") or "")),
        "chunk_traces": chunk_dicts,
    }


def _nearest_rank(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(float(value) for value in values)
    index = max(0, min(len(sorted_values) - 1, int((len(sorted_values) - 1) * quantile + 0.999999)))
    return sorted_values[index]


def summarize_group_tail(sample_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    if not sample_summaries:
        return {}
    completion_ms = [float(item.get("sample_completion_ms", 0.0) or 0.0) for item in sample_summaries]
    slowest = max(sample_summaries, key=lambda item: float(item.get("sample_completion_ms", 0.0) or 0.0))
    median = _nearest_rank(completion_ms, 0.5)
    max_done = max(completion_ms)
    return {
        "tgsopd_tail/sample_count": len(sample_summaries),
        "tgsopd_tail/sample_done_ms/median": median,
        "tgsopd_tail/sample_done_ms/p90": _nearest_rank(completion_ms, 0.9),
        "tgsopd_tail/sample_done_ms/max": max_done,
        "tgsopd_tail/last_minus_median_ms": max(0.0, max_done - median),
        "tgsopd_tail/tail_active_le_2_ms/max": max(
            float(item.get("tail_active_le_2_ms", 0.0) or 0.0) for item in sample_summaries
        ),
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
```

- [ ] **Step 4: Run the GREEN tests**

Run from `Relax/`:

```bash
pytest tests/algorithms/tgsopd/test_critical_path_trace.py -q
```

Expected: PASS, `2 passed`.

- [ ] **Step 5: Commit Task 1**

```bash
git add relax/algorithms/tgsopd/critical_path_trace.py tests/algorithms/tgsopd/test_critical_path_trace.py
git commit -m "feat(tgsopd): add critical path trace helpers"
```

---

### Task 2: Instrument TGSOPD draft/verify chunks with sample trace metadata

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Create: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

- [ ] **Step 1: Write failing tests for metadata finalization without SGLang**

Create `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py` with this content:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.algorithms.tgsopd.critical_path_trace import new_sample_trace, record_chunk_trace
from relax.algorithms.tgsopd.zmq_draft_verify_generate import finalize_tgsopd_critical_path_trace


def test_finalize_tgsopd_critical_path_trace_writes_sample_metadata_and_stats():
    sample = type("SampleStub", (), {"metadata": {}})()
    stats = {}
    trace = new_sample_trace(req_id="req-1", sample_index=2, started_at_ms=1000.0)
    record_chunk_trace(
        trace,
        chunk_id=0,
        start_step=0,
        worker_url="http://worker-a:30000",
        route_mode="direct_worker",
        draft_len=32,
        drafted_tokens=32,
        accepted_tokens=32,
        recovered=False,
        chunk_start_ms=1000.0,
        student_http_start_ms=1010.0,
        student_http_end_ms=1080.0,
        teacher_wait_start_ms=1080.0,
        teacher_wait_end_ms=1120.0,
        recovery_start_ms=None,
        recovery_end_ms=None,
        chunk_end_ms=1130.0,
        active_samples_at_start=6,
        active_samples_at_end=3,
    )

    finalize_tgsopd_critical_path_trace(sample, stats, trace, completed_at_ms=1130.0)

    summary = sample.metadata["tgsopd_critical_path"]
    assert summary["req_id"] == "req-1"
    assert summary["sample_index"] == 2
    assert summary["sample_completion_ms"] == 130.0
    assert summary["chunk_traces"][0]["student_http_ms"] == 70.0
    assert stats["critical_path_sample_completion_ms"] == 130.0
    assert stats["critical_path_tail_active_le_2_ms"] == 0.0
    assert stats["critical_path_slowest_worker_url_hash"] == "d362f432"
```

- [ ] **Step 2: Run the RED test**

Run from `Relax/`:

```bash
pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py -q
```

Expected: FAIL with `ImportError: cannot import name 'finalize_tgsopd_critical_path_trace'`.

- [ ] **Step 3: Add imports and finalization helper**

Modify `relax/algorithms/tgsopd/zmq_draft_verify_generate.py` near the existing imports:

```python
from relax.algorithms.tgsopd.critical_path_trace import (
    TgsopdSampleTrace,
    finalize_sample_trace,
    new_sample_trace,
    record_chunk_trace,
)
```

Add this helper after `finalize_zmq_draft_stats()`:

```python
def finalize_tgsopd_critical_path_trace(
    sample: Sample,
    stats: dict[str, Any],
    trace: TgsopdSampleTrace,
    *,
    completed_at_ms: float,
) -> None:
    summary = finalize_sample_trace(trace, completed_at_ms=completed_at_ms)
    sample.metadata["tgsopd_critical_path"] = summary
    stats["critical_path_sample_completion_ms"] = float(summary.get("sample_completion_ms", 0.0) or 0.0)
    stats["critical_path_tail_active_le_2_ms"] = float(summary.get("tail_active_le_2_ms", 0.0) or 0.0)
    stats["critical_path_slowest_worker_url_hash"] = str(summary.get("slowest_worker_url_hash", "") or "")
```

- [ ] **Step 4: Run helper GREEN test**

Run from `Relax/`:

```bash
pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py -q
```

Expected: PASS, `1 passed`.

- [ ] **Step 5: Instrument the live draft/verify loop**

Modify `generate_zmq_draft_verify_tgsopd()`:

1. After `start = time.perf_counter()`, add:

```python
    trace_started_at_ms = start * 1000.0
    sample_index = int((getattr(sample, "metadata", {}) or {}).get("rollout_sample_index", -1))
    critical_path_trace = new_sample_trace(
        req_id=req_id,
        sample_index=sample_index,
        started_at_ms=trace_started_at_ms,
    )
```

2. At the top of each `while` iteration, after `start_step = len(generated_ids)`, add:

```python
            chunk_id = int(stats.get("chunks", 0) or 0)
            chunk_start_ms = time.perf_counter() * 1000.0
```

3. Before the `draft_request = await build_and_submit_student_draft(...)` call, add:

```python
                student_submit_start_ms = time.perf_counter() * 1000.0
```

4. Immediately after that `await build_and_submit_student_draft(...)` returns, add:

```python
                student_submit_end_ms = time.perf_counter() * 1000.0
```

5. In the prefetched/adopted branch, before using the prefetched `draft_request`, add:

```python
                student_submit_start_ms = chunk_start_ms
                student_submit_end_ms = chunk_start_ms + float(draft_request.get("student_draft_ms", 0.0) or 0.0)
```

6. Replace `teacher_start = time.perf_counter()` with:

```python
            teacher_start = time.perf_counter()
            teacher_wait_start_ms = teacher_start * 1000.0
```

7. Immediately after `teacher_replay_ms = (time.perf_counter() - teacher_start) * 1000.0`, add:

```python
            teacher_wait_end_ms = time.perf_counter() * 1000.0
```

8. In the recovery block, replace:

```python
                recovery_start = time.perf_counter()
                rec_token = select_recovery_token(recovery_topk, eos_token_id)
                record_zmq_draft_latency(
                    stats,
                    recovery_ms=(time.perf_counter() - recovery_start) * 1000.0,
                )
```

with:

```python
                recovery_start = time.perf_counter()
                recovery_start_ms = recovery_start * 1000.0
                rec_token = select_recovery_token(recovery_topk, eos_token_id)
                recovery_end_ms = time.perf_counter() * 1000.0
                record_zmq_draft_latency(
                    stats,
                    recovery_ms=recovery_end_ms - recovery_start_ms,
                )
```

9. Add an `else` branch immediately after the recovery `if` block:

```python
            else:
                recovery_start_ms = None
                recovery_end_ms = None
```

10. After recovery handling and before adaptive draft update, add:

```python
            record_chunk_trace(
                critical_path_trace,
                chunk_id=chunk_id,
                start_step=start_step,
                worker_url=student_route.worker_url or student_route.url,
                route_mode=student_route.mode,
                draft_len=current_draft_len,
                drafted_tokens=len(candidate_token_ids),
                accepted_tokens=accept_len,
                recovered=recovered,
                chunk_start_ms=chunk_start_ms,
                student_http_start_ms=student_submit_start_ms,
                student_http_end_ms=student_submit_end_ms,
                teacher_wait_start_ms=teacher_wait_start_ms,
                teacher_wait_end_ms=teacher_wait_end_ms,
                recovery_start_ms=recovery_start_ms,
                recovery_end_ms=recovery_end_ms,
                chunk_end_ms=time.perf_counter() * 1000.0,
                active_samples_at_start=int((getattr(sample, "metadata", {}) or {}).get("tgsopd_active_samples", 0) or 0),
                active_samples_at_end=int((getattr(sample, "metadata", {}) or {}).get("tgsopd_active_samples", 0) or 0),
            )
```

11. Before `finalize_zmq_draft_stats(stats)`, add:

```python
    finalize_tgsopd_critical_path_trace(
        sample,
        stats,
        critical_path_trace,
        completed_at_ms=time.perf_counter() * 1000.0,
    )
```

- [ ] **Step 6: Run targeted tests**

Run from `Relax/`:

```bash
pytest tests/algorithms/tgsopd/test_critical_path_trace.py tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py -q
python -m py_compile relax/algorithms/tgsopd/critical_path_trace.py relax/algorithms/tgsopd/zmq_draft_verify_generate.py
```

Expected: pytest PASS and `py_compile` exit 0.

- [ ] **Step 7: Commit Task 2**

```bash
git add relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py
git commit -m "feat(tgsopd): record draft verify critical path trace"
```

---

### Task 3: Aggregate per-group TGSOPD tail metrics in rollout

**Files:**
- Modify: `relax/engine/rollout/sglang_rollout.py`
- Create: `tests/engine/rollout/test_tgsopd_tail_async.py`

- [ ] **Step 1: Write failing tests for group tail extraction**

Create `tests/engine/rollout/test_tgsopd_tail_async.py` with this initial content:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.engine.rollout.sglang_rollout import _aggregate_tgsopd_tail_metrics


class SampleStub:
    def __init__(self, metadata):
        self.metadata = metadata


def test_aggregate_tgsopd_tail_metrics_reads_sample_metadata():
    samples = [
        SampleStub(
            {
                "tgsopd_critical_path": {
                    "req_id": "req-0",
                    "sample_index": 0,
                    "sample_completion_ms": 100.0,
                    "chunks": 4,
                    "recovery_chunks": 0,
                    "tail_active_le_2_ms": 0.0,
                    "student_http_ms_sum": 40.0,
                    "teacher_wait_ms_sum": 30.0,
                    "slowest_worker_url": "http://worker-a:30000",
                }
            }
        ),
        SampleStub(
            {
                "tgsopd_critical_path": {
                    "req_id": "req-1",
                    "sample_index": 1,
                    "sample_completion_ms": 450.0,
                    "chunks": 8,
                    "recovery_chunks": 3,
                    "tail_active_le_2_ms": 240.0,
                    "student_http_ms_sum": 220.0,
                    "teacher_wait_ms_sum": 80.0,
                    "slowest_worker_url": "http://worker-b:30000",
                }
            }
        ),
    ]

    metrics = _aggregate_tgsopd_tail_metrics(samples)

    assert metrics["tgsopd_tail/sample_count"] == 2
    assert metrics["tgsopd_tail/sample_done_ms/max"] == 450.0
    assert metrics["tgsopd_tail/last_minus_median_ms"] == 350.0
    assert metrics["tgsopd_tail/slowest_sample_index"] == 1
    assert metrics["tgsopd_tail/slowest_sample_chunks"] == 8
    assert metrics["tgsopd_tail/slowest_sample_recovery_chunks"] == 3
```

- [ ] **Step 2: Run RED test**

Run from `Relax/`:

```bash
pytest tests/engine/rollout/test_tgsopd_tail_async.py::test_aggregate_tgsopd_tail_metrics_reads_sample_metadata -q
```

Expected: FAIL with `ImportError: cannot import name '_aggregate_tgsopd_tail_metrics'`.

- [ ] **Step 3: Implement group tail metrics helper**

Modify `relax/engine/rollout/sglang_rollout.py` imports to include:

```python
from relax.algorithms.tgsopd.critical_path_trace import summarize_group_tail
```

Add this helper near `_aggregate_rollout_timing()`:

```python
def _aggregate_tgsopd_tail_metrics(samples: list[Sample]) -> dict[str, float | int | str]:
    sample_summaries = []
    for sample in samples:
        summary = sample.metadata.get("tgsopd_critical_path")
        if isinstance(summary, dict):
            sample_summaries.append(summary)
    return summarize_group_tail(sample_summaries)
```

- [ ] **Step 4: Wire metrics into rollout timing aggregation**

In `_aggregate_rollout_timing(all_samples, get_samples_times)`, before `return metrics`, add:

```python
    metrics.update(_aggregate_tgsopd_tail_metrics(all_samples))
```

- [ ] **Step 5: Run GREEN test**

Run from `Relax/`:

```bash
pytest tests/engine/rollout/test_tgsopd_tail_async.py::test_aggregate_tgsopd_tail_metrics_reads_sample_metadata -q
```

Expected: PASS.

- [ ] **Step 6: Commit Task 3**

```bash
git add relax/engine/rollout/sglang_rollout.py tests/engine/rollout/test_tgsopd_tail_async.py
git commit -m "feat(tgsopd): aggregate rollout tail metrics"
```

---

### Task 4: Replace group gather with order-preserving async completion state machine

**Files:**
- Modify: `relax/engine/rollout/sglang_rollout.py`
- Modify: `tests/engine/rollout/test_tgsopd_tail_async.py`

- [ ] **Step 1: Add failing async state-machine test**

Append this test to `tests/engine/rollout/test_tgsopd_tail_async.py`:

```python
import asyncio

import pytest

from relax.engine.rollout.sglang_rollout import _run_group_generation_tasks_ordered


@pytest.mark.asyncio
async def test_run_group_generation_tasks_ordered_preserves_input_order_and_records_completion_order():
    completion_order = []

    async def make_sample(index, delay):
        await asyncio.sleep(delay)
        sample = SampleStub({"name": f"sample-{index}"})
        completion_order.append(index)
        return sample

    tasks = [
        asyncio.create_task(make_sample(0, 0.03)),
        asyncio.create_task(make_sample(1, 0.01)),
        asyncio.create_task(make_sample(2, 0.02)),
    ]

    results = await _run_group_generation_tasks_ordered(tasks)

    assert [sample.metadata["name"] for sample in results] == ["sample-0", "sample-1", "sample-2"]
    assert completion_order == [1, 2, 0]
    assert [sample.metadata["tgsopd_group_completion_rank"] for sample in results] == [2, 0, 1]
    assert [sample.metadata["tgsopd_active_samples"] for sample in results] == [1, 3, 2]
```

- [ ] **Step 2: Run RED test**

Run from `Relax/`:

```bash
pytest tests/engine/rollout/test_tgsopd_tail_async.py::test_run_group_generation_tasks_ordered_preserves_input_order_and_records_completion_order -q
```

Expected: FAIL with `ImportError: cannot import name '_run_group_generation_tasks_ordered'`.

- [ ] **Step 3: Implement order-preserving async completion helper**

Add this helper near `generate_and_rm_group()` in `relax/engine/rollout/sglang_rollout.py`:

```python
async def _run_group_generation_tasks_ordered(tasks: list[asyncio.Task]) -> list[Sample]:
    indexed_tasks = {task: index for index, task in enumerate(tasks)}
    results: list[Sample | None] = [None] * len(tasks)
    pending = set(tasks)
    completion_rank = 0
    while pending:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        active_after_completion = len(pending)
        for task in done:
            index = indexed_tasks[task]
            sample = await task
            sample.metadata["tgsopd_group_completion_rank"] = completion_rank
            sample.metadata["tgsopd_active_samples"] = active_after_completion + 1
            results[index] = sample
            completion_rank += 1
    return [sample for sample in results if sample is not None]
```

- [ ] **Step 4: Use helper in `generate_and_rm_group()`**

Replace:

```python
    group = await asyncio.gather(*tasks)
```

with:

```python
    group = await _run_group_generation_tasks_ordered(tasks)
```

- [ ] **Step 5: Run state-machine GREEN test**

Run from `Relax/`:

```bash
pytest tests/engine/rollout/test_tgsopd_tail_async.py -q
```

Expected: PASS for both tests in the file.

- [ ] **Step 6: Commit Task 4**

```bash
git add relax/engine/rollout/sglang_rollout.py tests/engine/rollout/test_tgsopd_tail_async.py
git commit -m "feat(tgsopd): trace async sample completion order"
```

---

### Task 5: Add compact log fields for critical-path tail diagnosis

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Modify: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

- [ ] **Step 1: Add failing test for scalar fields in stats**

Append this test to `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`:

```python

def test_finalize_tgsopd_critical_path_trace_exposes_compact_log_scalars():
    sample = type("SampleStub", (), {"metadata": {}})()
    stats = {}
    trace = new_sample_trace(req_id="req-tail", sample_index=5, started_at_ms=0.0)
    record_chunk_trace(
        trace,
        chunk_id=0,
        start_step=0,
        worker_url="http://worker-tail:30000",
        route_mode="direct_worker",
        draft_len=24,
        drafted_tokens=24,
        accepted_tokens=8,
        recovered=True,
        chunk_start_ms=0.0,
        student_http_start_ms=0.0,
        student_http_end_ms=210.0,
        teacher_wait_start_ms=210.0,
        teacher_wait_end_ms=310.0,
        recovery_start_ms=310.0,
        recovery_end_ms=312.0,
        chunk_end_ms=330.0,
        active_samples_at_start=2,
        active_samples_at_end=1,
    )

    finalize_tgsopd_critical_path_trace(sample, stats, trace, completed_at_ms=330.0)

    assert stats["critical_path_chunks"] == 1
    assert stats["critical_path_recovery_chunks"] == 1
    assert stats["critical_path_student_http_ms_sum"] == 210.0
    assert stats["critical_path_teacher_wait_ms_sum"] == 100.0
```

- [ ] **Step 2: Run RED test**

Run from `Relax/`:

```bash
pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_finalize_tgsopd_critical_path_trace_exposes_compact_log_scalars -q
```

Expected: FAIL with `KeyError: 'critical_path_chunks'`.

- [ ] **Step 3: Extend finalization helper scalar copies**

In `finalize_tgsopd_critical_path_trace()`, after existing `critical_path_*` assignments, add:

```python
    stats["critical_path_chunks"] = int(summary.get("chunks", 0) or 0)
    stats["critical_path_recovery_chunks"] = int(summary.get("recovery_chunks", 0) or 0)
    stats["critical_path_student_http_ms_sum"] = float(summary.get("student_http_ms_sum", 0.0) or 0.0)
    stats["critical_path_teacher_wait_ms_sum"] = float(summary.get("teacher_wait_ms_sum", 0.0) or 0.0)
```

- [ ] **Step 4: Extend final logger format with compact scalar fields**

In the existing `[TGSOPD][zmq-draft]` `logger.info(...)` format string, append before `tok_per_s=%.2f`:

```python
        "critical_path_done_ms=%.2f critical_path_tail_le2_ms=%.2f critical_path_chunks=%s "
        "critical_path_recovery_chunks=%s critical_path_student_http_ms=%.2f critical_path_teacher_wait_ms=%.2f "
```

Add corresponding arguments before `stats["tok_per_s"]`:

```python
        stats.get("critical_path_sample_completion_ms", 0.0),
        stats.get("critical_path_tail_active_le_2_ms", 0.0),
        stats.get("critical_path_chunks", 0),
        stats.get("critical_path_recovery_chunks", 0),
        stats.get("critical_path_student_http_ms_sum", 0.0),
        stats.get("critical_path_teacher_wait_ms_sum", 0.0),
```

- [ ] **Step 5: Run targeted tests and compile**

Run from `Relax/`:

```bash
pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py tests/algorithms/tgsopd/test_critical_path_trace.py -q
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
```

Expected: pytest PASS and `py_compile` exit 0.

- [ ] **Step 6: Commit Task 5**

```bash
git add relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py
git commit -m "feat(tgsopd): log compact critical path scalars"
```

---

### Task 6: Run smoke-level validation and record next benchmark command

**Files:**
- Modify: `docs/superpowers/plans/2026-06-22-tgsopd-rollout-tail-trace-async.md` only if verification notes are appended after execution.

- [ ] **Step 1: Run full targeted test set**

Run from `Relax/`:

```bash
pytest \
  tests/algorithms/tgsopd/test_critical_path_trace.py \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py \
  tests/engine/rollout/test_tgsopd_tail_async.py \
  tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py \
  tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py \
  -q
```

Expected: PASS.

- [ ] **Step 2: Run syntax checks for modified modules**

Run from `Relax/`:

```bash
python -m py_compile \
  relax/algorithms/tgsopd/critical_path_trace.py \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py \
  relax/engine/rollout/sglang_rollout.py
```

Expected: exit 0.

- [ ] **Step 3: Run diff whitespace check**

Run from `Relax/`:

```bash
git diff --check
```

Expected: no output, exit 0.

- [ ] **Step 4: Prepare the trace benchmark command but do not run it until unit validation is green**

Use this exact command pattern from `Relax/` when ready to collect trace metrics:

```bash
TGSOPD_RUN_PROFILE=benchmark \
USE_SWANLAB=0 \
SGLANG_TGSOPD_PY=/hpc_stor01/home/enke.zhang_sx/tgsopd/SGLang-tgsopd-stateful/python \
STUDENT_SGLANG_PYTHONPATH=/hpc_stor01/home/enke.zhang_sx/tgsopd/SGLang-tgsopd-stateful/python \
TEACHER_SGLANG_PYTHONPATH=/hpc_stor01/home/enke.zhang_sx/tgsopd/SGLang-tgsopd-stateful/python \
TGSOPD_ZMQ_DRAFT_VERIFY=1 \
TGSOPD_ZMQ_DRAFT_DIRECT_WORKER=1 \
TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=1 \
TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH=0 \
SGLANG_ATTENTION_BACKEND=triton \
TGSOPD_LOG_DIR=/hpc_stor01/home/enke.zhang_sx/.claude/jobs/1e59a398/tmp/tgsopd-tail-trace-benchmark-$(date +%Y%m%d-%H%M%S) \
bash examples/tgsopd/start_all.sh
```

- [ ] **Step 5: Commit validation notes if the plan file was updated**

If execution appends validation notes to this plan, commit them separately:

```bash
git add docs/superpowers/plans/2026-06-22-tgsopd-rollout-tail-trace-async.md
git commit -m "docs(tgsopd): document rollout tail trace validation"
```

---

## Self-Review

**Spec coverage:**
- Critical path trace is covered by Tasks 1, 2, 3, and 5.
- Sample-level async state machine is covered by Task 4.
- Guardrails preserving current training semantics and SGLang default paths are covered in the Guardrails section and Task 4 tests.
- Benchmark preparation is covered by Task 6.

**Placeholder scan:**
- The plan contains no `TBD`, no `TODO`, no vague “add tests” instruction, and no references to undefined helper names without a defining task.

**Type consistency:**
- `TgsopdSampleTrace`, `new_sample_trace`, `record_chunk_trace`, `finalize_sample_trace`, and `summarize_group_tail` are defined in Task 1 and used consistently in later tasks.
- `finalize_tgsopd_critical_path_trace` is defined in Task 2 and extended in Task 5.
- `_aggregate_tgsopd_tail_metrics` and `_run_group_generation_tasks_ordered` are defined in Tasks 3 and 4 before use.
