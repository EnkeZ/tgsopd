# TGSOPD Paired Speed Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add precise attribution for the paired HTTP strict correctness baseline, then build a paired strict stateful/direct-worker backend that reduces per-token router/request overhead while preserving the same teacher-top-K → student-mask correctness contract.

**Architecture:** Keep `paired_decode_http_backend.py` as the correctness baseline and add low-risk timing metadata there first. Then add a separate `paired_decode_stateful_backend.py` that reuses `PairedDecodeAdapter`, `TGSOPDStaticTopKLogitProcessor`, and the existing `stateful_session.py` client helpers, so HTTP baseline and performance bridge can be selected independently by `--tgsopd-paired-backend-function-path`.

**Tech Stack:** Python 3.10+, Relax TGSOPD modules, SGLang `/generate`, existing TGSOPD stateful session API, pytest async tests, `relax.utils.http_utils.post`, `Sample` metadata.

## Global Constraints

- Work in `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax`, not `/workspace`.
- Do not commit unless the user explicitly asks; this overrides the generic “frequent commits” habit.
- Preserve strict correctness: student token must be accepted only if it is in teacher top-K for the same decode step.
- `TGSOPDStaticTopKLogitProcessor` must fail fast when `tgsopd_allowed_token_ids` is absent; do not add silent fallback.
- Keep paired HTTP backend as a correctness baseline; do not optimize it into a large, stateful implementation.
- Avoid blind parameter sweeps; collect attribution first, then make targeted backend changes.
- Redact any API keys if referencing real smoke logs.
- Read ordinary files without passing `pages: ""`.

---

## File Structure

- Modify: `relax/algorithms/tgsopd/paired_decode_http_backend.py`
  - Responsibility: HTTP-level strict paired decode correctness baseline.
  - Add timing attribution helpers and metadata only.

- Modify: `tests/algorithms/tgsopd/test_paired_decode_http_backend.py`
  - Responsibility: existing unit coverage for HTTP baseline.
  - Add deterministic timing test by monkeypatching a timing function.

- Create: `relax/algorithms/tgsopd/paired_decode_stateful_backend.py`
  - Responsibility: paired strict backend that uses direct worker/stateful session endpoints for student one-token steps and normal teacher HTTP for top-K, as the performance bridge before native same-scheduler work.
  - Keep this file focused on orchestration, payload construction, token parsing, session lifecycle, and metadata.

- Create: `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`
  - Responsibility: unit tests for session lifecycle, student payload constraints, fallback behavior, and Sample updates.

- Modify: `relax/algorithms/tgsopd/arguments.py`
  - Responsibility: CLI switches for paired backend selection.
  - Add opt-in stateful/direct-worker knobs only if the backend needs them; otherwise rely on function path.

- Optional Modify: `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
  - Responsibility: example script defaults.
  - Add commented env example for stateful paired backend after unit tests pass.

---

### Task 1: Add paired HTTP attribution metadata

**Files:**
- Modify: `relax/algorithms/tgsopd/paired_decode_http_backend.py`
- Test: `tests/algorithms/tgsopd/test_paired_decode_http_backend.py`

**Interfaces:**
- Consumes: `generate_paired_decode_tgsopd(args, sample, sampling_params, evaluation=False) -> Sample`
- Produces: `sample.metadata["tgsopd_paired_decode"]["timing"]`, a dict with stable keys:
  - `total_ms: float`
  - `teacher_http_ms: float`
  - `student_http_ms: float`
  - `teacher_topk_parse_ms: float`
  - `student_token_parse_ms: float`
  - `adapter_ms: float`
  - `sample_update_ms: float`
  - `steps: int`
  - `teacher_http_ms_per_step: float | None`
  - `student_http_ms_per_step: float | None`

- [ ] **Step 1: Write failing timing test**

Add this test to `tests/algorithms/tgsopd/test_paired_decode_http_backend.py` after `test_generate_paired_decode_tgsopd_updates_sample_from_teacher_and_student`:

```python
@pytest.mark.asyncio
async def test_generate_paired_decode_tgsopd_records_attribution_timing(monkeypatch):
    from relax.algorithms.tgsopd import paired_decode_http_backend as backend

    class FakeTokenizer:
        eos_token_id = 99

        def encode(self, text, add_special_tokens=False):
            return {"prompt": [1, 2], " A": [10]}[text]

    class FakeState:
        tokenizer = FakeTokenizer()
        processor = None

    times = iter([0.000, 0.010, 0.012, 0.032, 0.034, 0.040])

    async def fake_post(url, payload, headers=None):
        if "teacher" in url:
            return {"meta_info": {"output_top_logprobs": [[[-0.1, 10, " A"]]], "finish_reason": {"type": "length"}}}
        return {"text": " A", "meta_info": {"output_token_logprobs": [[-0.5, 10, " A"]], "finish_reason": {"type": "length"}}}

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)
    monkeypatch.setattr(backend.time, "perf_counter", lambda: next(times))

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="none",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_top_k=1,
        tgsopd_step_timeout_ms=1000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    result = await backend.generate_paired_decode_tgsopd(args, sample, {"max_new_tokens": 1})

    timing = result.metadata["tgsopd_paired_decode"]["timing"]
    assert timing["steps"] == 1
    assert timing["teacher_http_ms"] == pytest.approx(10.0)
    assert timing["teacher_topk_parse_ms"] == pytest.approx(2.0)
    assert timing["student_http_ms"] == pytest.approx(20.0)
    assert timing["student_token_parse_ms"] == pytest.approx(2.0)
    assert timing["total_ms"] == pytest.approx(40.0)
    assert timing["teacher_http_ms_per_step"] == pytest.approx(10.0)
    assert timing["student_http_ms_per_step"] == pytest.approx(20.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_http_backend.py::test_generate_paired_decode_tgsopd_records_attribution_timing -q
```

Expected: FAIL with `AttributeError` for `backend.time` or `KeyError: 'timing'`.

- [ ] **Step 3: Add timing implementation**

Modify `relax/algorithms/tgsopd/paired_decode_http_backend.py`:

1. Add import near the top:

```python
import time
```

2. Add helper functions after `_update_status_from_finish_reason`:

```python
def _new_timing() -> dict[str, float]:
    return {
        "teacher_http_ms": 0.0,
        "student_http_ms": 0.0,
        "teacher_topk_parse_ms": 0.0,
        "student_token_parse_ms": 0.0,
        "adapter_ms": 0.0,
        "sample_update_ms": 0.0,
    }


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _timed_add(timing: dict[str, float], key: str, start: float) -> None:
    timing[key] = timing.get(key, 0.0) + _elapsed_ms(start)


def _finalize_timing(timing: dict[str, float], total_start: float, steps: int) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = dict(timing)
    result["total_ms"] = _elapsed_ms(total_start)
    result["steps"] = int(steps)
    result["teacher_http_ms_per_step"] = timing["teacher_http_ms"] / steps if steps else None
    result["student_http_ms_per_step"] = timing["student_http_ms"] / steps if steps else None
    return result
```

3. At the beginning of `generate_paired_decode_tgsopd`, after the evaluation guard, initialize:

```python
    total_start = time.perf_counter()
    timing = _new_timing()
```

4. Replace the teacher call and parse block inside the decode loop with timed sections:

```python
        teacher_payload = _build_teacher_step_payload(prefix_ids, sampling_params, int(getattr(args, "tgsopd_top_k", 32)))
        section_start = time.perf_counter()
        teacher_output = await post(teacher_url, teacher_payload, headers=headers)
        _timed_add(timing, "teacher_http_ms", section_start)

        section_start = time.perf_counter()
        top_k_ids, top_k_log_probs = _extract_teacher_topk(teacher_output, top_k=int(getattr(args, "tgsopd_top_k", 32)))
        _timed_add(timing, "teacher_topk_parse_ms", section_start)
```

5. Wrap adapter operations:

```python
        section_start = time.perf_counter()
        adapter.teacher_topk_ready(
            req_id,
            step=step,
            top_k_ids=top_k_ids,
            top_k_log_probs=top_k_log_probs,
            now_ms=step * 2,
        )
        work = adapter.pop_student_work()
        _timed_add(timing, "adapter_ms", section_start)
```

6. Replace student call and parse block:

```python
        student_payload = _build_student_step_payload(prefix_ids, sampling_params, req_id, work[0].top_k_ids, eos_token_id)
        section_start = time.perf_counter()
        student_output = await post(student_url, student_payload, headers=headers)
        _timed_add(timing, "student_http_ms", section_start)

        section_start = time.perf_counter()
        token_id, student_log_prob, token_text = _extract_student_token(student_output, tokenizer)
        _timed_add(timing, "student_token_parse_ms", section_start)

        section_start = time.perf_counter()
        adapter.student_token_ready(req_id, step=step, token_id=token_id, now_ms=step * 2 + 1)
        _timed_add(timing, "adapter_ms", section_start)
```

7. Before updating the `Sample`, start sample update timing:

```python
    section_start = time.perf_counter()
```

8. After assigning `sample.metadata["tgsopd_paired_decode"]`, add:

```python
    _timed_add(timing, "sample_update_ms", section_start)
    sample.metadata["tgsopd_paired_decode"]["timing"] = _finalize_timing(timing, total_start, len(accepted_tokens))
```

- [ ] **Step 4: Run targeted tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_http_backend.py -q
```

Expected: `8 passed` plus existing warnings.

- [ ] **Step 5: Run paired scheduler regression set**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_http_backend.py \
       tests/algorithms/tgsopd/test_paired_decode_scheduler.py \
       tests/algorithms/tgsopd/test_paired_decode_adapter.py \
       tests/algorithms/tgsopd/test_scheduler_paired_decode_probe.py -q
```

Expected: all tests pass; expected count is previous `45 passed` plus the new timing test.

---

### Task 2: Add paired stateful backend payload and lifecycle helpers

**Files:**
- Create: `relax/algorithms/tgsopd/paired_decode_stateful_backend.py`
- Test: `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`

**Interfaces:**
- Consumes:
  - `encode_tgsopd_paired_rid(req_id: str, allowed_token_ids: list[int], eos_token_id: int | None) -> str`
  - `TGSOPDStaticTopKLogitProcessor.to_str() -> str`
  - `TgsopdStatefulSessionClient(worker_url: str, session_id: str, mode: str, enabled: bool = True, fallback_reason: str | None = None)`
- Produces:
  - `_build_stateful_student_step_payload(...) -> dict[str, Any]`
  - `_resolve_student_worker_url(args: Namespace, sample: Sample) -> str`
  - `_close_session_safely(client: TgsopdStatefulSessionClient | None) -> None`

- [ ] **Step 1: Write failing payload test file**

Create `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.utils.types import Sample


def test_build_stateful_student_step_payload_carries_static_topk_params():
    from relax.algorithms.tgsopd.paired_decode_stateful_backend import _build_stateful_student_step_payload

    payload = _build_stateful_student_step_payload(
        session_id="req-1",
        prefix_ids=[1, 2],
        sampling_params={"temperature": 0.7, "top_p": 0.9, "top_k": 50, "custom_params": {"keep": "yes"}},
        allowed_token_ids=[10, 11],
        eos_token_id=99,
    )

    assert payload["session_id"] == "req-1"
    assert payload["input_ids"] == [1, 2]
    assert payload["sampling_params"]["max_new_tokens"] == 1
    assert payload["sampling_params"]["top_k"] == -1
    assert payload["sampling_params"]["temperature"] == 0.7
    assert payload["sampling_params"]["custom_params"]["keep"] == "yes"
    assert payload["sampling_params"]["custom_params"]["tgsopd_req_id"] == "req-1"
    assert payload["sampling_params"]["custom_params"]["tgsopd_allowed_token_ids"] == [10, 11]
    assert payload["sampling_params"]["custom_params"]["eos_token_id"] == 99
    assert payload["custom_logit_processor"].endswith("TGSOPDStaticTopKLogitProcessor")
    assert payload["rid"].startswith("tgsopd-paired:")
    assert payload["routing_key"] == "req-1"
    assert payload["return_logprob"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py::test_build_stateful_student_step_payload_carries_static_topk_params -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'relax.algorithms.tgsopd.paired_decode_stateful_backend'`.

- [ ] **Step 3: Create minimal backend helper implementation**

Create `relax/algorithms/tgsopd/paired_decode_stateful_backend.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Stateful/direct-worker strict paired decode backend for TGSOPD."""

from __future__ import annotations

from argparse import Namespace
from typing import Any

from relax.algorithms.tgsopd.paired_decode_http_backend import (
    _build_teacher_step_payload,
    _elapsed_ms,
    _extract_student_token,
    _extract_teacher_topk,
    _finalize_timing,
    _new_timing,
    _resolve_req_id,
    _timed_add,
    _update_status_from_finish_reason,
)
from relax.algorithms.tgsopd.sglang_req_patch import encode_tgsopd_paired_rid
from relax.algorithms.tgsopd.stateful_session import TgsopdStatefulSessionClient
from relax.algorithms.tgsopd.static_topk_logit_processor import TGSOPDStaticTopKLogitProcessor
from relax.utils.types import Sample


def _build_stateful_student_step_payload(
    *,
    session_id: str,
    prefix_ids: list[int],
    sampling_params: dict[str, Any],
    allowed_token_ids: list[int],
    eos_token_id: int | None,
) -> dict[str, Any]:
    step_sampling_params = dict(sampling_params)
    step_sampling_params["max_new_tokens"] = 1
    step_sampling_params["top_k"] = -1
    custom_params = dict(step_sampling_params.get("custom_params") or {})
    custom_params["tgsopd_req_id"] = session_id
    custom_params["tgsopd_allowed_token_ids"] = [int(token_id) for token_id in allowed_token_ids]
    if eos_token_id is not None:
        custom_params["eos_token_id"] = int(eos_token_id)
    step_sampling_params["custom_params"] = custom_params
    rid = encode_tgsopd_paired_rid(session_id, allowed_token_ids, eos_token_id)
    return {
        "session_id": str(session_id),
        "input_ids": [int(token_id) for token_id in prefix_ids],
        "sampling_params": step_sampling_params,
        "fallback_to_generate": True,
        "return_logprob": True,
        "custom_logit_processor": TGSOPDStaticTopKLogitProcessor.to_str(),
        "rid": rid,
        "routing_key": str(session_id),
    }


def _resolve_student_worker_url(args: Namespace, sample: Sample) -> str:
    worker_url = None
    if isinstance(getattr(sample, "metadata", None), dict):
        worker_url = sample.metadata.get("tgsopd_direct_worker_url") or sample.metadata.get("sglang_worker_url")
    worker_url = worker_url or getattr(args, "tgsopd_paired_student_worker_url", None)
    if not worker_url:
        raise RuntimeError(
            "TGSOPD paired stateful backend requires a direct student worker URL. "
            "Set args.tgsopd_paired_student_worker_url or sample.metadata['tgsopd_direct_worker_url']."
        )
    return str(worker_url).rstrip("/")


async def _close_session_safely(client: TgsopdStatefulSessionClient | None, post_fn: Any) -> None:
    if client is None:
        return
    try:
        await post_fn(client.close_url, {"session_id": client.session_id}, headers=None)
    except Exception:
        pass
```

- [ ] **Step 4: Run helper test**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py::test_build_stateful_student_step_payload_carries_static_topk_params -q
```

Expected: PASS.

- [ ] **Step 5: Add worker URL resolution test**

Append to `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`:

```python
def test_resolve_student_worker_url_prefers_sample_metadata():
    from relax.algorithms.tgsopd.paired_decode_stateful_backend import _resolve_student_worker_url

    args = Namespace(tgsopd_paired_student_worker_url="http://args-worker:30000")
    sample = Sample(prompt="prompt", metadata={"tgsopd_direct_worker_url": "http://sample-worker:30000/"})

    assert _resolve_student_worker_url(args, sample) == "http://sample-worker:30000"


def test_resolve_student_worker_url_fails_without_direct_worker():
    from relax.algorithms.tgsopd.paired_decode_stateful_backend import _resolve_student_worker_url

    args = Namespace(tgsopd_paired_student_worker_url=None)
    sample = Sample(prompt="prompt", metadata={})

    with pytest.raises(RuntimeError, match="direct student worker URL"):
        _resolve_student_worker_url(args, sample)
```

- [ ] **Step 6: Run backend helper tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py -q
```

Expected: `3 passed`.

---

### Task 3: Implement paired strict stateful backend orchestration

**Files:**
- Modify: `relax/algorithms/tgsopd/paired_decode_stateful_backend.py`
- Test: `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`

**Interfaces:**
- Consumes from Task 2:
  - `_build_stateful_student_step_payload(...) -> dict[str, Any]`
  - `_resolve_student_worker_url(args, sample) -> str`
- Produces:
  - `generate_paired_decode_stateful_tgsopd(args: Namespace, sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False) -> Sample`
  - metadata backend name: `sample.metadata["tgsopd_paired_decode"]["backend"] == "stateful_strict"`
  - timing key: `sample.metadata["tgsopd_paired_decode"]["timing"]`

- [ ] **Step 1: Write failing orchestration test**

Append to `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`:

```python
@pytest.mark.asyncio
async def test_generate_paired_decode_stateful_tgsopd_updates_sample_and_closes_session(monkeypatch):
    from relax.algorithms.tgsopd import paired_decode_stateful_backend as backend

    calls = []

    class FakeTokenizer:
        eos_token_id = 99

        def encode(self, text, add_special_tokens=False):
            return {"prompt": [1, 2], " A": [10]}[text]

    class FakeState:
        tokenizer = FakeTokenizer()
        processor = None

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if "teacher" in url:
            return {"meta_info": {"output_top_logprobs": [[[-0.1, 10, " A"]]], "finish_reason": {"type": "length"}}}
        if url.endswith("/tgsopd_session_create"):
            return {"success": True, "session_id": payload["session_id"], "mode": "phase1_native"}
        if url.endswith("/tgsopd_session_generate"):
            assert payload["custom_logit_processor"].endswith("TGSOPDStaticTopKLogitProcessor")
            assert payload["sampling_params"]["custom_params"]["tgsopd_allowed_token_ids"] == [10]
            return {
                "success": True,
                "output": {"text": " A", "meta_info": {"output_token_logprobs": [[-0.5, 10, " A"]], "finish_reason": {"type": "length"}}},
            }
        if url.endswith("/tgsopd_session_close"):
            return {"success": True}
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="none",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_paired_student_worker_url="http://student-worker:30000",
        tgsopd_top_k=1,
        tgsopd_step_timeout_ms=1000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    result = await backend.generate_paired_decode_stateful_tgsopd(args, sample, {"max_new_tokens": 1, "temperature": 0.7})

    assert result is sample
    assert sample.tokens == [1, 2, 10]
    assert sample.rollout_tokens == [1, 2, 10]
    assert sample.response == " A"
    assert sample.rollout_log_probs == [-0.5]
    assert sample.teacher_topk_token_ids == [[10]]
    assert sample.teacher_log_probs == [-0.1]
    assert sample.metadata["tgsopd_paired_decode"]["backend"] == "stateful_strict"
    assert sample.metadata["tgsopd_paired_decode"]["student_worker_url"] == "http://student-worker:30000"
    assert sample.metadata["tgsopd_paired_decode"]["timing"]["steps"] == 1
    assert [url for url, _, _ in calls] == [
        "http://student-worker:30000/tgsopd_session_create",
        "http://teacher:30010/generate",
        "http://student-worker:30000/tgsopd_session_generate",
        "http://student-worker:30000/tgsopd_session_close",
    ]
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py::test_generate_paired_decode_stateful_tgsopd_updates_sample_and_closes_session -q
```

Expected: FAIL with `AttributeError: module ... has no attribute 'generate_paired_decode_stateful_tgsopd'`.

- [ ] **Step 3: Add imports for orchestration**

Modify imports in `relax/algorithms/tgsopd/paired_decode_stateful_backend.py`:

```python
import time

from relax.algorithms.tgsopd.paired_decode_adapter import PairedDecodeAdapter
from relax.algorithms.tgsopd.stateful_session import create_tgsopd_stateful_session
from relax.engine.rollout.sglang_rollout import GenerateState
from relax.utils.http_utils import post
```

- [ ] **Step 4: Add orchestration function**

Append to `relax/algorithms/tgsopd/paired_decode_stateful_backend.py`:

```python
async def generate_paired_decode_stateful_tgsopd(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    """Generate with teacher HTTP top-K and student direct-worker stateful one-token steps."""
    if evaluation:
        raise RuntimeError("TGSOPD paired stateful backend does not support evaluation")
    teacher_router_url = getattr(args, "tgsopd_teacher_router_url", None)
    if not teacher_router_url:
        raise RuntimeError("TGSOPD paired stateful backend requires --tgsopd-teacher-router-url")

    total_start = time.perf_counter()
    timing = _new_timing()
    timing["session_create_ms"] = 0.0
    timing["session_close_ms"] = 0.0

    state = GenerateState(args)
    tokenizer = state.tokenizer
    teacher_url = teacher_router_url.rstrip("/") + "/generate"
    student_worker_url = _resolve_student_worker_url(args, sample)
    req_id = _resolve_req_id(sample)
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata["tgsopd_req_id"] = req_id

    prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=False)
    if len(sample.response) > 0:
        prefix_ids = list(sample.rollout_tokens)
        max_new_tokens = int(sampling_params.get("max_new_tokens", 0) or 0) - max(0, len(sample.tokens) - len(prompt_ids))
    else:
        prefix_ids = list(sample.rollout_tokens or prompt_ids)
        if not sample.tokens:
            sample.tokens = list(prompt_ids)
        if not sample.rollout_tokens:
            sample.rollout_tokens = list(prompt_ids)
        max_new_tokens = int(sampling_params.get("max_new_tokens", 0) or 0)
    if max_new_tokens <= 0:
        sample.status = Sample.Status.TRUNCATED
        return sample

    eos_token_id = getattr(args, "eos_token_id", None)
    if eos_token_id is None:
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
    stop_token_ids = {int(t) for t in (sampling_params.get("stop_token_ids") or [])}
    if eos_token_id is not None:
        stop_token_ids.add(int(eos_token_id))

    headers = None
    if getattr(args, "sglang_router_policy", None) == "consistent_hashing" and sample.session_id:
        headers = {"X-SMG-Routing-Key": sample.session_id}

    adapter = PairedDecodeAdapter(step_timeout_ms=int(getattr(args, "tgsopd_step_timeout_ms", 5000)), now_ms=0)
    adapter.add_request(req_id, now_ms=0)

    accepted_tokens: list[int] = []
    accepted_text_parts: list[str] = []
    rollout_log_probs: list[float] = []
    teacher_topk_token_ids: list[list[int]] = []
    teacher_log_probs: list[float] = []
    last_student_meta: dict[str, Any] = {}
    client = None

    try:
        section_start = time.perf_counter()
        client = await create_tgsopd_stateful_session(student_worker_url, post, session_id=req_id)
        _timed_add(timing, "session_create_ms", section_start)

        for step in range(max_new_tokens):
            teacher_payload = _build_teacher_step_payload(prefix_ids, sampling_params, int(getattr(args, "tgsopd_top_k", 32)))
            section_start = time.perf_counter()
            teacher_output = await post(teacher_url, teacher_payload, headers=headers)
            _timed_add(timing, "teacher_http_ms", section_start)

            section_start = time.perf_counter()
            top_k_ids, top_k_log_probs = _extract_teacher_topk(teacher_output, top_k=int(getattr(args, "tgsopd_top_k", 32)))
            _timed_add(timing, "teacher_topk_parse_ms", section_start)
            if not top_k_ids:
                raise RuntimeError(f"teacher returned empty top-K for request {req_id} step {step}")

            section_start = time.perf_counter()
            adapter.teacher_topk_ready(
                req_id,
                step=step,
                top_k_ids=top_k_ids,
                top_k_log_probs=top_k_log_probs,
                now_ms=step * 2,
            )
            work = adapter.pop_student_work()
            _timed_add(timing, "adapter_ms", section_start)
            if len(work) != 1 or work[0].req_id != req_id or work[0].step != step:
                raise RuntimeError(f"paired stateful backend did not produce student work for request {req_id} step {step}")

            student_payload = _build_stateful_student_step_payload(
                session_id=client.session_id,
                prefix_ids=prefix_ids,
                sampling_params=sampling_params,
                allowed_token_ids=work[0].top_k_ids,
                eos_token_id=eos_token_id,
            )
            section_start = time.perf_counter()
            student_response = await post(client.generate_url, student_payload, headers=headers)
            _timed_add(timing, "student_http_ms", section_start)
            if not bool(student_response.get("success", False)):
                reasons = student_response.get("reasons") or []
                raise RuntimeError(f"TGSOPD paired stateful student generate failed: {','.join(str(x) for x in reasons)}")
            student_output = student_response.get("output")
            if not isinstance(student_output, dict):
                raise RuntimeError("TGSOPD paired stateful student generate returned no output")

            section_start = time.perf_counter()
            token_id, student_log_prob, token_text = _extract_student_token(student_output, tokenizer)
            _timed_add(timing, "student_token_parse_ms", section_start)

            section_start = time.perf_counter()
            adapter.student_token_ready(req_id, step=step, token_id=token_id, now_ms=step * 2 + 1)
            _timed_add(timing, "adapter_ms", section_start)

            accepted_tokens.append(token_id)
            accepted_text_parts.append(token_text)
            teacher_topk_token_ids.append(list(top_k_ids))
            if student_log_prob is not None:
                rollout_log_probs.append(student_log_prob)
            if top_k_log_probs is not None:
                teacher_log_probs.append(float(top_k_log_probs[top_k_ids.index(token_id)]))
            prefix_ids.append(token_id)
            last_student_meta = student_output.get("meta_info", {}) or {}

            if token_id in stop_token_ids:
                break
    finally:
        section_start = time.perf_counter()
        await _close_session_safely(client, post)
        _timed_add(timing, "session_close_ms", section_start)

    adapter.finish_request(req_id, now_ms=len(accepted_tokens) * 2)
    section_start = time.perf_counter()
    sample.tokens = sample.tokens + accepted_tokens
    sample.rollout_tokens = sample.rollout_tokens + accepted_tokens
    sample.response_length += len(accepted_tokens)
    sample.response += "".join(accepted_text_parts)
    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.rollout_log_probs += rollout_log_probs
    sample.teacher_topk_token_ids = teacher_topk_token_ids
    sample.teacher_log_probs = teacher_log_probs
    stopped_by_token = bool(accepted_tokens and accepted_tokens[-1] in stop_token_ids)
    _update_status_from_finish_reason(sample, last_student_meta, stopped_by_token)
    sample.metadata["tgsopd_paired_decode"] = {
        "backend": "stateful_strict",
        "req_id": req_id,
        "steps": len(accepted_tokens),
        "teacher_url": teacher_url,
        "student_worker_url": student_worker_url,
        "session_id": client.session_id if client is not None else req_id,
        "accepted_token_ids": list(accepted_tokens),
        "teacher_topk_token_ids": teacher_topk_token_ids,
    }
    _timed_add(timing, "sample_update_ms", section_start)
    sample.metadata["tgsopd_paired_decode"]["timing"] = _finalize_timing(timing, total_start, len(accepted_tokens))
    return sample
```

- [ ] **Step 5: Run orchestration test**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py::test_generate_paired_decode_stateful_tgsopd_updates_sample_and_closes_session -q
```

Expected: PASS.

- [ ] **Step 6: Add rejection test for student token outside teacher top-K**

Append to `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`:

```python
@pytest.mark.asyncio
async def test_generate_paired_decode_stateful_tgsopd_rejects_student_token_outside_teacher_topk(monkeypatch):
    from relax.algorithms.tgsopd import paired_decode_stateful_backend as backend

    class FakeTokenizer:
        eos_token_id = 99

        def encode(self, text, add_special_tokens=False):
            return {"prompt": [1, 2], " X": [30]}[text]

    class FakeState:
        tokenizer = FakeTokenizer()
        processor = None

    async def fake_post(url, payload, headers=None):
        if "teacher" in url:
            return {"meta_info": {"output_top_logprobs": [[[-0.1, 10], [-0.2, 11]]]}}
        if url.endswith("/tgsopd_session_create"):
            return {"success": True, "session_id": payload["session_id"], "mode": "phase1_native"}
        if url.endswith("/tgsopd_session_generate"):
            return {"success": True, "output": {"text": " X", "meta_info": {"output_token_logprobs": [[-0.5, 30, " X"]]}}}
        if url.endswith("/tgsopd_session_close"):
            return {"success": True}
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="none",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_paired_student_worker_url="http://student-worker:30000",
        tgsopd_top_k=2,
        tgsopd_step_timeout_ms=1000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    with pytest.raises(ValueError, match="not in teacher top-k"):
        await backend.generate_paired_decode_stateful_tgsopd(args, sample, {"max_new_tokens": 1})
```

- [ ] **Step 7: Run stateful backend tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py -q
```

Expected: `5 passed`.

---

### Task 4: Add opt-in CLI flag for paired student worker URL

**Files:**
- Modify: `relax/algorithms/tgsopd/arguments.py`
- Test: `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`

**Interfaces:**
- Produces CLI argument: `--tgsopd-paired-student-worker-url`, stored as `args.tgsopd_paired_student_worker_url`.
- Consumed by `_resolve_student_worker_url(args, sample)` from Task 2.

- [ ] **Step 1: Add parser test**

Append to `tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py`:

```python
def test_tgsopd_paired_student_worker_url_argument_parses():
    import argparse

    from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments

    parser = add_tgsopd_arguments(argparse.ArgumentParser())
    args = parser.parse_args(["--tgsopd-paired-student-worker-url", "http://worker:30000"])

    assert args.tgsopd_paired_student_worker_url == "http://worker:30000"
```

- [ ] **Step 2: Run parser test to verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py::test_tgsopd_paired_student_worker_url_argument_parses -q
```

Expected: FAIL with argparse unrecognized argument.

- [ ] **Step 3: Add CLI argument**

In `relax/algorithms/tgsopd/arguments.py`, after `--tgsopd-paired-backend-function-path`, add:

```python
    group.add_argument(
        "--tgsopd-paired-student-worker-url",
        type=str,
        default=None,
        help=(
            "Optional direct student SGLang worker base URL for experimental paired strict stateful backend. "
            "Used by relax.algorithms.tgsopd.paired_decode_stateful_backend.generate_paired_decode_stateful_tgsopd."
        ),
    )
```

- [ ] **Step 4: Run parser test**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py::test_tgsopd_paired_student_worker_url_argument_parses -q
```

Expected: PASS.

- [ ] **Step 5: Run all stateful backend tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py -q
```

Expected: `6 passed`.

---

### Task 5: Add script-level opt-in example for stateful paired backend

**Files:**
- Modify: `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
- Test: `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`

**Interfaces:**
- Consumes env vars:
  - `TGSOPD_PAIRED_SCHEDULER=1`
  - `TGSOPD_PAIRED_BACKEND_FUNCTION_PATH=relax.algorithms.tgsopd.paired_decode_stateful_backend.generate_paired_decode_stateful_tgsopd`
  - `TGSOPD_PAIRED_STUDENT_WORKER_URL=http://host:port`
- Produces train CLI args:
  - `--tgsopd-paired-scheduler`
  - `--tgsopd-paired-backend-function-path ...`
  - `--tgsopd-paired-student-worker-url ...`

- [ ] **Step 1: Inspect existing script tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q
```

Expected: current tests pass before changing the script.

- [ ] **Step 2: Add script behavior test**

Open `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py` and add a test following the existing script harness style. If the file has a helper that runs the script with env and captures the printed train command, use that helper. The test must assert that setting `TGSOPD_PAIRED_STUDENT_WORKER_URL` adds exactly one CLI flag.

Use this assertion body in the new test:

```python
assert "--tgsopd-paired-student-worker-url http://student-worker:30000" in command
assert command.count("--tgsopd-paired-student-worker-url") == 1
```

Use this environment in the test:

```python
env = {
    "TGSOPD_ZMQ_DRAFT_VERIFY": "0",
    "TGSOPD_PAIRED_SCHEDULER": "1",
    "TGSOPD_PAIRED_BACKEND_FUNCTION_PATH": "relax.algorithms.tgsopd.paired_decode_stateful_backend.generate_paired_decode_stateful_tgsopd",
    "TGSOPD_PAIRED_STUDENT_WORKER_URL": "http://student-worker:30000",
}
```

- [ ] **Step 3: Run script test to verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q
```

Expected: new test fails because the script does not yet forward `TGSOPD_PAIRED_STUDENT_WORKER_URL`.

- [ ] **Step 4: Forward env var in script**

In `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`, near the existing paired scheduler function-path handling, add:

```bash
if [[ -n "${TGSOPD_PAIRED_STUDENT_WORKER_URL:-}" ]]; then
  EXTRA_ARGS+=(--tgsopd-paired-student-worker-url "${TGSOPD_PAIRED_STUDENT_WORKER_URL}")
fi
```

- [ ] **Step 5: Run script tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q
```

Expected: all script mode tests pass.

---

### Task 6: Run regression and first attribution smoke

**Files:**
- No source changes required unless tests fail.
- Read-only log outputs only; redact secrets if summarizing.

**Interfaces:**
- Validates HTTP baseline remains correct.
- Validates stateful backend can be selected by function path.

- [ ] **Step 1: Run full targeted unit regression**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_http_backend.py \
       tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py \
       tests/algorithms/tgsopd/test_paired_decode_scheduler.py \
       tests/algorithms/tgsopd/test_paired_decode_adapter.py \
       tests/algorithms/tgsopd/test_scheduler_paired_decode_probe.py \
       tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q
```

Expected: all tests pass.

- [ ] **Step 2: Run HTTP baseline smoke with attribution**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
(ray serve shutdown -y || true)
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B \
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B \
TGSOPD_ZMQ_DRAFT_VERIFY=0 \
TGSOPD_PAIRED_SCHEDULER=1 \
TGSOPD_PAIRED_BACKEND_FUNCTION_PATH=relax.algorithms.tgsopd.paired_decode_http_backend.generate_paired_decode_tgsopd \
SMOKE=1 \
bash examples/tgsopd/start_all.sh
```

Expected:

- tokenizer preflight passes.
- SGLang Req patch applies.
- rollout starts.
- one train step completes.
- job succeeds.
- debug/sample metadata contains `tgsopd_paired_decode.timing` if debug rollout data is enabled for the run.

- [ ] **Step 3: Decide whether to run stateful smoke**

Only run stateful smoke if a real student worker URL is available from the current launch logs or direct-worker discovery. Do not guess the worker URL.

If available, run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
(ray serve shutdown -y || true)
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B \
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B \
TGSOPD_ZMQ_DRAFT_VERIFY=0 \
TGSOPD_PAIRED_SCHEDULER=1 \
TGSOPD_PAIRED_BACKEND_FUNCTION_PATH=relax.algorithms.tgsopd.paired_decode_stateful_backend.generate_paired_decode_stateful_tgsopd \
TGSOPD_PAIRED_STUDENT_WORKER_URL=<real-student-worker-url> \
SMOKE=1 \
bash examples/tgsopd/start_all.sh
```

Expected:

- job succeeds.
- metadata backend is `stateful_strict`.
- timing shows lower student path overhead than HTTP router baseline if the stateful endpoint is genuinely native and not fallback-only.

- [ ] **Step 4: Summarize bottleneck evidence**

Write a short result note in the conversation with these fields:

```text
HTTP baseline:
- perf/step_time:
- decode steps:
- teacher_http_ms total/per-step:
- student_http_ms total/per-step:
- parse/adapter/update overhead:

Stateful bridge, if run:
- perf/step_time:
- decode steps:
- session_create/session_close:
- teacher_http_ms total/per-step:
- student_http_ms total/per-step:
- observed speedup vs HTTP baseline:

Next decision:
- direct-worker/stateful is worth continuing if:
- native same-scheduler patch is required if:
```

Do not save a new memory until there is a successful smoke or a meaningful benchmark result.

---

## Self-Review

**Spec coverage:**
- Attribution for paired HTTP baseline is covered by Task 1.
- Separate paired strict direct-worker/stateful backend is covered by Tasks 2–4.
- Script-level opt-in is covered by Task 5.
- Regression and smoke validation are covered by Task 6.
- The plan intentionally does not perform parameter sweeps.

**Placeholder scan:**
- No `TBD`, `TODO`, or unspecified implementation steps remain.
- Task 5 references an existing test harness style because the exact helper names must be verified in-file before editing; the assertions and env are exact.

**Type consistency:**
- `generate_paired_decode_stateful_tgsopd(args, sample, sampling_params, evaluation=False) -> Sample` matches the existing paired backend function-path contract.
- Timing keys are consistent between HTTP and stateful backends.
- `_resolve_student_worker_url(args, sample)` consumes `args.tgsopd_paired_student_worker_url`, matching the CLI flag added in Task 4.
