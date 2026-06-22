# OPD Teacher Fail-Fast Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make OPD SGLang teacher failures fail fast by default instead of silently replacing teacher log-probs with rollout log-probs.

**Architecture:** Keep the change focused inside the OPD teacher fetch path. Add a small helper that raises a descriptive `RuntimeError` for teacher request failures, missing teacher log-probs, or teacher log-prob length mismatches, and update `fetch_teacher_log_probs()` to use it. Existing successful teacher response behavior stays unchanged.

**Tech Stack:** Python, aiohttp, pytest, Relax OPD rollout code.

---

## File Structure

- Modify: `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/relax/engine/rollout/on_policy_distillation.py`
  - Responsibility: Fetch teacher log-probs from SGLang and populate `Sample.teacher_log_probs`.
  - Change: Replace silent fallback branches with default fail-fast exceptions.
- Create: `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/tests/engine/rollout/test_on_policy_distillation.py`
  - Responsibility: Unit-test OPD teacher fetch semantics without starting SGLang.
  - Tests: Request exception, missing `input_token_logprobs`, length mismatch, and successful teacher extraction.

## Behavior Requirements

1. If the OPD teacher HTTP request raises any exception, `fetch_teacher_log_probs()` must raise `RuntimeError`.
2. If the teacher response lacks `meta_info.input_token_logprobs`, `fetch_teacher_log_probs()` must raise `RuntimeError`.
3. If teacher log-probs are shorter than `sample.response_length`, `fetch_teacher_log_probs()` must raise `RuntimeError`.
4. In all fail-fast cases, `sample.teacher_log_probs` must not be replaced with `sample.rollout_log_probs`.
5. Successful teacher responses must still populate response-aligned teacher log-probs.

---

### Task 1: Add failing tests for OPD teacher fail-fast behavior

**Files:**
- Create: `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/tests/engine/rollout/test_on_policy_distillation.py`
- Test target: `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/relax/engine/rollout/on_policy_distillation.py`

- [ ] **Step 1: Create the test file with fail-fast tests**

Create `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/tests/engine/rollout/test_on_policy_distillation.py` with this exact content:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from relax.engine.rollout import on_policy_distillation as opd
from relax.engine.rollout.on_policy_distillation import fetch_teacher_log_probs
from relax.utils.types import Sample


class _ExplodingSession:
    async def post(self, url, json=None):
        raise ConnectionError("teacher unavailable")


def _args():
    return SimpleNamespace(rm_url="http://teacher/generate", opd_log_prob_top_k=0, opd_teacher_timeout_s=1.0)


def _sample():
    return Sample(
        index=7,
        tokens=[101, 102, 103, 104],
        response_length=2,
        rollout_log_probs=[-0.11, -0.22],
    )


def test_teacher_request_exception_raises_without_rollout_logprob_fallback():
    sample = _sample()

    with pytest.raises(RuntimeError, match="OPD teacher fetch failed"):
        asyncio.run(fetch_teacher_log_probs(_args(), sample, session=_ExplodingSession()))

    assert sample.teacher_log_probs is None
    assert sample.teacher_topk_token_ids is None
    assert sample.metadata == {}


def test_missing_teacher_input_logprobs_raises_without_rollout_logprob_fallback(monkeypatch):
    sample = _sample()

    async def fake_post(args, payload, session=None):
        return {"meta_info": {}}

    monkeypatch.setattr(opd, "_post_teacher_request_with_diagnostics", fake_post)

    with pytest.raises(RuntimeError, match="missing input_token_logprobs"):
        asyncio.run(fetch_teacher_log_probs(_args(), sample, session=object()))

    assert sample.teacher_log_probs is None
    assert sample.teacher_topk_token_ids is None
    assert sample.metadata == {}


def test_short_teacher_logprobs_raises_without_rollout_logprob_fallback(monkeypatch):
    sample = _sample()

    async def fake_post(args, payload, session=None):
        return {"meta_info": {"input_token_logprobs": [[0.0, 101]]}}

    monkeypatch.setattr(opd, "_post_teacher_request_with_diagnostics", fake_post)

    with pytest.raises(RuntimeError, match="Teacher log-prob length mismatch"):
        asyncio.run(fetch_teacher_log_probs(_args(), sample, session=object()))

    assert sample.teacher_log_probs is None
    assert sample.teacher_topk_token_ids is None
    assert sample.metadata == {}


def test_valid_teacher_response_populates_response_aligned_logprobs(monkeypatch):
    sample = _sample()

    async def fake_post(args, payload, session=None):
        return {
            "meta_info": {
                "input_token_logprobs": [
                    [0.0, 101],
                    [-1.0, 102],
                    [-2.0, 103],
                    [-3.0, 104],
                ]
            }
        }

    monkeypatch.setattr(opd, "_post_teacher_request_with_diagnostics", fake_post)

    asyncio.run(fetch_teacher_log_probs(_args(), sample, session=object()))

    assert sample.teacher_log_probs == [-2.0, -3.0]
    assert sample.teacher_topk_token_ids == []
    assert sample.metadata == {}
```

- [ ] **Step 2: Run the new tests and verify RED**

Run from the Relax project root:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && pytest tests/engine/rollout/test_on_policy_distillation.py -v
```

Expected result before implementation:

```text
FAILED tests/engine/rollout/test_on_policy_distillation.py::test_teacher_request_exception_raises_without_rollout_logprob_fallback
FAILED tests/engine/rollout/test_on_policy_distillation.py::test_missing_teacher_input_logprobs_raises_without_rollout_logprob_fallback
FAILED tests/engine/rollout/test_on_policy_distillation.py::test_short_teacher_logprobs_raises_without_rollout_logprob_fallback
PASSED tests/engine/rollout/test_on_policy_distillation.py::test_valid_teacher_response_populates_response_aligned_logprobs
```

The first three tests should fail because current code silently fills `sample.teacher_log_probs` with fallback values and returns instead of raising `RuntimeError`.

---

### Task 2: Implement fail-fast for OPD teacher failures

**Files:**
- Modify: `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/relax/engine/rollout/on_policy_distillation.py`
- Test: `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/tests/engine/rollout/test_on_policy_distillation.py`

- [ ] **Step 1: Add a helper for fail-fast errors**

In `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/relax/engine/rollout/on_policy_distillation.py`, after `_fallback_teacher_topk_token_ids()` and before `_get_teacher_url()`, add:

```python
def _raise_teacher_fetch_error(args, sample: Sample, response_length: int, reason: str, exc: Exception | None = None):
    """Fail fast when OPD teacher log-probs are unavailable.

    OPD training semantics require teacher log-probs. Replacing them with
    rollout log-probs silently removes or distorts the OPD signal, so formal
    training must stop instead of continuing with polluted data.
    """
    message = (
        f"OPD teacher fetch failed for sample_index={getattr(sample, 'index', None)}, "
        f"response_length={response_length}, url={_get_teacher_url(args)}, reason={reason}"
    )
    if exc is not None:
        message = f"{message}, error={type(exc).__name__}: {str(exc)[:512]}"
    raise RuntimeError(message) from exc
```

- [ ] **Step 2: Replace the exception fallback branch**

In `fetch_teacher_log_probs()`, replace the current `except Exception as exc:` block at lines 224-242 with:

```python
    except Exception as exc:
        _raise_teacher_fetch_error(
            args,
            sample,
            response_length,
            "teacher request raised an exception",
            exc,
        )
```

- [ ] **Step 3: Replace the missing `input_token_logprobs` fallback branch**

In `fetch_teacher_log_probs()`, replace the current `if not token_logprobs:` block at lines 246-257 with:

```python
    if not token_logprobs:
        _raise_teacher_fetch_error(
            args,
            sample,
            response_length,
            "missing input_token_logprobs in teacher response",
        )
```

- [ ] **Step 4: Replace the length mismatch fallback branch**

In `fetch_teacher_log_probs()`, replace the current `if all_log_probs.numel() < response_length:` block at lines 260-275 with:

```python
    if all_log_probs.numel() < response_length:
        _raise_teacher_fetch_error(
            args,
            sample,
            response_length,
            f"Teacher log-prob length mismatch: got {all_log_probs.numel()}, expected >= {response_length}",
        )
```

- [ ] **Step 5: Run the new tests and verify GREEN**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && pytest tests/engine/rollout/test_on_policy_distillation.py -v
```

Expected result:

```text
4 passed
```

- [ ] **Step 6: Run adjacent rollout tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && pytest tests/engine/rollout tests/utils/test_http_utils.py -v
```

Expected result:

```text
all selected tests pass
```

---

### Task 3: Verify formal-training log behavior and document operational checks

**Files:**
- Modify: `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/relax/engine/rollout/on_policy_distillation.py`
- Test: `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/tests/engine/rollout/test_on_policy_distillation.py`

- [ ] **Step 1: Run a direct unit check for teacher-down behavior**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python3 - <<'PY'
import asyncio
from types import SimpleNamespace

from relax.engine.rollout.on_policy_distillation import fetch_teacher_log_probs
from relax.utils.types import Sample

class ExplodingSession:
    async def post(self, url, json=None):
        raise ConnectionError('teacher unavailable')

args = SimpleNamespace(rm_url='http://127.0.0.1:30010/generate', opd_log_prob_top_k=0)
sample = Sample(index=1, tokens=[1, 2, 3], response_length=2, rollout_log_probs=[-0.1, -0.2])

try:
    asyncio.run(fetch_teacher_log_probs(args, sample, session=ExplodingSession()))
except RuntimeError as exc:
    print(str(exc))
    assert 'OPD teacher fetch failed' in str(exc)
    assert 'teacher request raised an exception' in str(exc)
    assert sample.teacher_log_probs is None
else:
    raise SystemExit('expected RuntimeError')
PY
```

Expected output contains:

```text
OPD teacher fetch failed for sample_index=1, response_length=2, url=http://127.0.0.1:30010/generate, reason=teacher request raised an exception, error=ConnectionError: teacher unavailable
```

- [ ] **Step 2: Verify the old fallback log string is gone from OPD-sglang code path**

Run:

```bash
grep -n "Falling back to rollout log-probs" /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/relax/engine/rollout/on_policy_distillation.py
```

Expected result:

```text
no matches
```

- [ ] **Step 3: Verify teacher health before formal rerun**

Before launching the next formal training, run:

```bash
curl -sS http://127.0.0.1:30010/health_generate
```

Expected result:

```text
HTTP request succeeds and returns a health response from SGLang teacher
```

If this command fails, do not start formal OPD training because the new fail-fast behavior will stop at the first teacher fetch.

- [ ] **Step 4: Verify formal logs after rerun**

After a rerun starts, monitor:

```bash
grep -n "OPD teacher fetch failed\|Falling back to rollout log-probs\|RuntimeError: OPD teacher fetch failed" <new_training_log>
```

Expected behavior:

```text
No "Falling back to rollout log-probs" lines.
If teacher is unavailable or malformed, training logs contain RuntimeError: OPD teacher fetch failed and stop instead of silently continuing.
```

---

## Self-Review

- Spec coverage: The plan covers default fail-fast for teacher request exceptions, missing log-probs, and length mismatch. It also preserves valid teacher response behavior.
- Placeholder scan: No TBD/TODO placeholders remain. Every code change step includes exact code.
- Type consistency: Tests use `Sample`, `SimpleNamespace`, and `fetch_teacher_log_probs()` exactly as defined. The new helper uses `_get_teacher_url()` that already exists in the same module.
- Scope: This plan intentionally does not modify TGSOPD fanout fallback in `teacher_fanout.py`; that is a separate path with different fallback semantics. The current production issue is the OPD-sglang `Falling back to rollout log-probs` path.
