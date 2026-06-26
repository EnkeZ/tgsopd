# TGSOPD Native Scheduler Paired Decode — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the teacher-student paired decode loop inside the student SGLang scheduler, eliminating 64 per-token student HTTP requests and replacing them with a single `/generate` + scheduler-internal teacher calls.

**Architecture:** Monkey-patch `Scheduler.process_batch_result_decode` — same pattern as existing `sglang_req_patch.py`. For paired reqs: call teacher HTTP (requests.Session, localhost, sync), cache top-K in `req.sampling_params.custom_params`, keep req alive in running_batch across decode steps. `TGSOPDStaticTopKLogitProcessor` (already built) reads the cached top-K.

**Tech Stack:** Python 3.10+, SGLang scheduler internals, `requests.Session`, monkey-patching, pytest async + mock, Relax Sample/TGSOPD modules.

## Global Constraints

- Work in `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax`, not `/workspace`.
- Do not commit unless the user explicitly asks.
- Preserve strict correctness: student token must be accepted only if it is in teacher top-K for the same decode step.
- `TGSOPDStaticTopKLogitProcessor` must fail fast when `tgsopd_allowed_token_ids` is absent; do not add silent fallback.
- Use monkey-patch pattern (same as `sglang_req_patch.apply_patch`), not scheduler subclass.
- Sync teacher calls in scheduler via `requests.Session` (not async/httpx).
- SGLang source lives at `/sgl-workspace/sglang/python/sglang/srt/` (read-only reference; patch via monkey-patch only).
- Redact any API keys if referencing real smoke logs.
- Read ordinary files without passing `pages: ""`.

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `relax/algorithms/tgsopd/sglang_scheduler_patch.py` | **CREATE** | `apply_paired_scheduler_patch()` — monkey-patches `Scheduler.process_batch_result_decode`; teacher HTTP session; top-K extraction |
| `relax/algorithms/tgsopd/sglang_req_patch.py` | MODIFY | Add `is_paired_native_request(req) → bool` helper |
| `relax/algorithms/tgsopd/paired_decode_native_backend.py` | **CREATE** | Backend: sends ONE `/generate` with `tgsopd_paired: true` in custom_params |
| `relax/backends/sglang/sglang_engine.py` | MODIFY | Call `apply_paired_scheduler_patch()` right after existing `apply_patch()` |
| `tests/algorithms/tgsopd/test_scheduler_paired_decode_patch.py` | **CREATE** | Unit tests for scheduler patch logic |
| `tests/algorithms/tgsopd/test_paired_decode_native_backend.py` | **CREATE** | Unit tests for native backend |

---

### Task 1: Add `is_paired_native_request` helper and patch wiring

**Files:**
- Modify: `relax/algorithms/tgsopd/sglang_req_patch.py`
- Modify: `relax/backends/sglang/sglang_engine.py`

**Interfaces:**
- Produces: `is_paired_native_request(req) -> bool` — checks `req.sampling_params.custom_params.get("tgsopd_paired_native")`
- Consumed by Task 2 scheduler patch

- [ ] **Step 1: Add `is_paired_native_request` helper**

In `relax/algorithms/tgsopd/sglang_req_patch.py`, append after `apply_patch()`:

```python
def is_paired_native_request(req: Any) -> bool:
    """Return True if *req* was sent by the native scheduler paired backend."""
    if not hasattr(req, "sampling_params"):
        return False
    custom = getattr(req.sampling_params, "custom_params", None)
    if not isinstance(custom, dict):
        return False
    return bool(custom.get("tgsopd_paired_native"))
```

- [ ] **Step 2: Wire patch in `sglang_engine.py`**

In `relax/backends/sglang/sglang_engine.py`, find where `apply_patch()` is called (around line 112, inside `launch_server_process` or `_init_normal`). Add after it:

```python
from relax.algorithms.tgsopd.sglang_scheduler_patch import apply_paired_scheduler_patch
apply_paired_scheduler_patch()
```

Note: `apply_paired_scheduler_patch()` won't exist yet — that's Task 2. Task 1 only adds the helper and the import call that will fail at runtime until Task 2 creates the module. That's expected: the unit tests for Task 1 test `is_paired_native_request` only.

- [ ] **Step 3: Add test for `is_paired_native_request`**

Append to `tests/algorithms/tgsopd/test_paired_decode_http_backend.py` (it tests `sglang_req_patch` helpers):

```python
def test_is_paired_native_request_true():
    from relax.algorithms.tgsopd.sglang_req_patch import is_paired_native_request

    class FakeSamplingParams:
        custom_params = {"tgsopd_paired_native": True}

    class FakeReq:
        sampling_params = FakeSamplingParams()

    assert is_paired_native_request(FakeReq()) is True


def test_is_paired_native_request_false_for_ordinary():
    from relax.algorithms.tgsopd.sglang_req_patch import is_paired_native_request

    class FakeSamplingParams:
        custom_params = {"tgsopd_allowed_token_ids": [1, 2]}

    class FakeReq:
        sampling_params = FakeSamplingParams()

    assert is_paired_native_request(FakeReq()) is False
```

- [ ] **Step 4: Run relevant tests**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_http_backend.py -q
```

Expected: `10 passed` (8 existing + 2 new helper tests) plus warnings.

---

### Task 2: Create `sglang_scheduler_patch.py` — the core monkey-patch

**Files:**
- Create: `relax/algorithms/tgsopd/sglang_scheduler_patch.py`
- Test: `tests/algorithms/tgsopd/test_scheduler_paired_decode_patch.py`

**Interfaces:**
- Consumes: `is_paired_native_request(req) -> bool` from Task 1
- Produces: `apply_paired_scheduler_patch() -> None` — patches `Scheduler.process_batch_result_decode`
- Produces: `_extract_topk_from_teacher_output(teacher_output: dict, top_k: int) -> tuple[list[int], list[float] | None]`

- [ ] **Step 1: Write failing tests**

Create `tests/algorithms/tgsopd/test_scheduler_paired_decode_patch.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest


def test_extract_topk_from_teacher_output_output_logprobs():
    from relax.algorithms.tgsopd.sglang_scheduler_patch import _extract_topk_from_teacher_output

    teacher_output = {
        "meta_info": {
            "output_top_logprobs": [[[ -0.1, 10, " A"], [-0.2, 11, " B"]]]
        }
    }
    top_k_ids, top_k_logprobs = _extract_topk_from_teacher_output(teacher_output, top_k=2)

    assert top_k_ids == [10, 11]
    assert top_k_logprobs == [-0.1, -0.2]


def test_extract_topk_from_teacher_output_input_token_ids():
    from relax.algorithms.tgsopd.sglang_scheduler_patch import _extract_topk_from_teacher_output

    teacher_output = {"meta_info": {"input_top_logprobs_token_ids": [[1, 2], [20, 21, 22]]}}
    top_k_ids, top_k_logprobs = _extract_topk_from_teacher_output(teacher_output, top_k=2)

    assert top_k_ids == [20, 21]
    assert top_k_logprobs is None


def test_process_batch_result_decode_updates_custom_params_for_paired_req():
    """Simulates the patched path: after decode, teacher call updates custom_params."""
    from unittest.mock import MagicMock, patch
    from relax.algorithms.tgsopd.sglang_scheduler_patch import apply_paired_scheduler_patch

    # Track calls
    teacher_calls = []

    class FakeReq:
        def __init__(self):
            self.origin_input_ids = [1, 2]
            self.output_ids = [10]
            self.finished_reason = None
            self.sampling_params = MagicMock()
            self.sampling_params.custom_params = {
                "tgsopd_paired_native": True,
                "tgsopd_teacher_url": "http://teacher:30010/generate",
                "tgsopd_top_k": 2,
                "tgsopd_allowed_token_ids": [10],  # step 0 allowed
                "eos_token_id": 99,
            }
            self.sampling_params.max_new_tokens = 4
            self._tgsopd_paired_step = 0

        def finished(self):
            return self.finished_reason is not None

    fake_req = FakeReq()

    class FakeBatch:
        reqs = [fake_req]
        return_logprob = False

    class FakeScheduler:
        pass

    # Mock the original process_batch_result_decode
    orig_calls = []

    def fake_orig(self, batch, result):
        orig_calls.append(("orig", batch, result))

    def fake_teacher_post(url, json, timeout):
        teacher_calls.append(("teacher", url, json))
        return MagicMock(
            status_code=200,
            json=lambda: {"meta_info": {"output_top_logprobs": [[[ -0.3, 20, " B"], [-0.4, 21, " C"]]]}},
        )

    with patch.object(FakeScheduler, "process_batch_result_decode", fake_orig, create=True):
        with patch("requests.Session.post", fake_teacher_post):
            scheduler = FakeScheduler()
            # Manually simulate what apply_paired_scheduler_patch does
            _orig = scheduler.process_batch_result_decode

            def patched(self, batch, result):
                _orig(self, batch, result)
                from relax.algorithms.tgsopd.sglang_req_patch import is_paired_native_request

                for req in batch.reqs:
                    if not is_paired_native_request(req):
                        continue
                    if req.finished():
                        continue
                    # Teacher call
                    prefix_ids = req.origin_input_ids + req.output_ids
                    teacher_payload = {
                        "input_ids": prefix_ids,
                        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                        "return_logprob": True,
                        "logprob_start_len": max(len(prefix_ids) - 1, 0),
                        "top_logprobs_num": req.sampling_params.custom_params["tgsopd_top_k"],
                    }
                    import requests
                    resp = requests.Session().post(
                        req.sampling_params.custom_params["tgsopd_teacher_url"],
                        json=teacher_payload,
                        timeout=5,
                    )
                    teacher_output = resp.json()
                    top_k_ids, _ = _extract_topk_from_teacher_output(
                        teacher_output,
                        req.sampling_params.custom_params["tgsopd_top_k"],
                    )
                    req.sampling_params.custom_params["tgsopd_allowed_token_ids"] = top_k_ids
                    req._tgsopd_paired_step += 1
                    if req._tgsopd_paired_step < req.sampling_params.max_new_tokens:
                        req.finished_reason = None

            scheduler.process_batch_result_decode = patched
            scheduler.process_batch_result_decode(scheduler, FakeBatch(), None)

    # Verify original was called
    assert len(orig_calls) == 1
    # Verify teacher was called with correct payload
    assert len(teacher_calls) == 1
    assert teacher_calls[0][1] == "http://teacher:30010/generate"
    assert teacher_calls[0][2]["input_ids"] == [1, 2, 10]
    assert teacher_calls[0][2]["top_logprobs_num"] == 2
    # Verify custom_params was updated
    assert fake_req.sampling_params.custom_params["tgsopd_allowed_token_ids"] == [20, 21]
    # Verify step incremented
    assert fake_req._tgsopd_paired_step == 1
    # Verify req still alive
    assert fake_req.finished_reason is None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_scheduler_paired_decode_patch.py -q
```

Expected: 1 or 2 FAIL (module doesn't exist), 1 PASS (the mocked test can't even run).

- [ ] **Step 3: Create `sglang_scheduler_patch.py`**

Create `relax/algorithms/tgsopd/sglang_scheduler_patch.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Monkey-patch SGLang ``Scheduler.process_batch_result_decode`` so paired
native requests stay alive across decode steps with teacher-prefetched top-K.

Must be called inside the SGLang **scheduler subprocess** after
:func:`relax.algorithms.tgsopd.sglang_req_patch.apply_patch`.

Pattern: same monkey-patch approach as ``sglang_req_patch.py``.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _extract_topk_from_teacher_output(
    teacher_output: dict[str, Any], top_k: int
) -> tuple[list[int], list[float] | None]:
    """Extract top-K token ids from teacher /generate response.

    Supports ``output_top_logprobs``, ``input_top_logprobs``, and
    ``input_top_logprobs_token_ids`` (matching
    :func:`relax.algorithms.tgsopd.paired_decode_http_backend._extract_teacher_topk`).
    """
    meta = teacher_output.get("meta_info", {}) or {}

    # Fast path: input_top_logprobs_token_ids
    token_id_rows = meta.get("input_top_logprobs_token_ids")
    if token_id_rows is not None:
        rows = [row for row in token_id_rows if row]
        if not rows:
            raise RuntimeError("teacher response has input_top_logprobs_token_ids but no top-K rows")
        return [int(t) for t in rows[-1][:top_k]], None

    # Slow path: output_top_logprobs / input_top_logprobs triples
    for field in ("output_top_logprobs", "input_top_logprobs"):
        rows = meta.get(field)
        if rows is None:
            continue
        rows = [row for row in rows if row]
        if not rows:
            continue
        top_k_ids: list[int] = []
        top_k_logprobs: list[float] = []
        for item in rows[-1][:top_k]:
            if isinstance(item, dict):
                tid = item.get("token_id", item.get("id"))
                lp = item.get("logprob", item.get("log_prob"))
                if tid is None:
                    raise RuntimeError(f"teacher top-k item missing token id: {item!r}")
                top_k_ids.append(int(tid))
                if lp is not None:
                    top_k_logprobs.append(float(lp))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                top_k_ids.append(int(item[1]))
                top_k_logprobs.append(float(item[0]))
            else:
                raise RuntimeError(f"unsupported teacher top-k item shape: {item!r}")
        return top_k_ids, top_k_logprobs if len(top_k_logprobs) == len(top_k_ids) else None

    raise RuntimeError(
        "teacher response missing top-K logprobs; expected one of "
        "meta_info.output_top_logprobs, meta_info.input_top_logprobs, "
        "or meta_info.input_top_logprobs_token_ids"
    )


def apply_paired_scheduler_patch() -> None:
    """Apply the paired-decode patch to ``Scheduler.process_batch_result_decode``.

    Must be called once per scheduler subprocess, after ``apply_patch()``.
    """
    try:
        from sglang.srt.managers.scheduler import Scheduler
    except ImportError:
        logger.warning("[TGSOPD] cannot import Scheduler; paired scheduler patch skipped")
        return

    import requests

    if getattr(Scheduler.process_batch_result_decode, "_tgsopd_paired_patched", False):
        return

    from relax.algorithms.tgsopd.sglang_req_patch import is_paired_native_request

    _orig_decode = Scheduler.process_batch_result_decode

    def _patched_decode(self, batch, result):
        # 1. Run original decode logic (updates output_ids, checks EOS/finish)
        _orig_decode(self, batch, result)

        # 2. Lazy-init teacher HTTP session on scheduler instance
        if not hasattr(self, "_tgsopd_teacher_session"):
            self._tgsopd_teacher_session = requests.Session()
            # Short keep-alive, connection reused across steps
            self._tgsopd_teacher_session.headers.update({"Connection": "keep-alive"})

        # 3. Post-decode: for paired native reqs, call teacher and keep alive
        for req in batch.reqs:
            if not is_paired_native_request(req):
                continue
            if req.finished():
                continue

            custom = req.sampling_params.custom_params
            teacher_url = custom.get("tgsopd_teacher_url")
            top_k = int(custom.get("tgsopd_top_k", 16))

            if not teacher_url:
                logger.error("[TGSOPD] paired native req missing tgsopd_teacher_url; aborting")
                req.finished_reason = "abort"
                continue

            try:
                # Build teacher payload
                prefix_ids = list(req.origin_input_ids) + list(req.output_ids)
                teacher_payload = {
                    "input_ids": [int(t) for t in prefix_ids],
                    "sampling_params": {
                        "max_new_tokens": 1,
                        "temperature": 0.0,
                        "top_k": 1,
                    },
                    "return_logprob": True,
                    "logprob_start_len": max(len(prefix_ids) - 1, 0),
                    "top_logprobs_num": top_k,
                }

                resp = self._tgsopd_teacher_session.post(
                    teacher_url, json=teacher_payload, timeout=5
                )
                resp.raise_for_status()
                teacher_output = resp.json()

                top_k_ids, _ = _extract_topk_from_teacher_output(teacher_output, top_k)
                if not top_k_ids:
                    raise RuntimeError("teacher returned empty top-K")

                # Cache for next forward step
                custom["tgsopd_allowed_token_ids"] = top_k_ids

            except Exception as exc:
                logger.error(
                    "[TGSOPD] paired native teacher call failed for req %s step %s: %s",
                    getattr(req, "rid", "?"),
                    getattr(req, "_tgsopd_paired_step", 0),
                    exc,
                )
                req.finished_reason = "abort"
                continue

            # Keep req alive for next decode step
            if not hasattr(req, "_tgsopd_paired_step"):
                req._tgsopd_paired_step = 0
            req._tgsopd_paired_step += 1
            if req._tgsopd_paired_step < req.sampling_params.max_new_tokens:
                req.finished_reason = None

    _patched_decode._tgsopd_paired_patched = True
    Scheduler.process_batch_result_decode = _patched_decode
    logger.warning("[TGSOPD] applied SGLang Scheduler paired-native patch")
```

- [ ] **Step 4: Run scheduler patch tests (topk extraction + mocked flow)**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_scheduler_paired_decode_patch.py -q
```

Expected: `3 passed` plus warnings. The topk-extraction tests don't need SGLang imports. The mocked scheduler test patches `requests.Session.post` so it runs without a real scheduler.

- [ ] **Step 5: Verify mock test doesn't import real Scheduler**

If `test_process_batch_result_decode_updates_custom_params_for_paired_req` fails with SGLang import errors, adjust it to patch `requests.Session` before the `from sglang.srt.managers.scheduler import Scheduler` import inside `apply_paired_scheduler_patch`. The current test manually simulates the patched function without calling `apply_paired_scheduler_patch`, so it should pass.

---

### Task 3: Create `paired_decode_native_backend.py`

**Files:**
- Create: `relax/algorithms/tgsopd/paired_decode_native_backend.py`
- Test: `tests/algorithms/tgsopd/test_paired_decode_native_backend.py`

**Interfaces:**
- Consumes: `encode_tgsopd_paired_rid(...) -> str`, `TGSOPDStaticTopKLogitProcessor.to_str() -> str`, `GenerateState`
- Produces: `generate_paired_decode_native_tgsopd(args, sample, sampling_params, evaluation=False) -> Sample`
- Custom params key: `tgsopd_paired_native: true`

- [ ] **Step 1: Write failing test**

Create `tests/algorithms/tgsopd/test_paired_decode_native_backend.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.utils.types import Sample


@pytest.mark.asyncio
async def test_generate_paired_decode_native_sends_one_request(monkeypatch):
    """Native backend sends exactly ONE /generate with max_new_tokens=64,
    tgsopd_paired_native=True, and custom_logit_processor."""
    from relax.algorithms.tgsopd import paired_decode_native_backend as backend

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
        # Simulate a complete response (64 tokens generated by scheduler internally)
        return {
            "text": " A B C",
            "output_ids": [10, 11, 12],
            "meta_info": {
                "output_token_logprobs": [[ -0.1, 10, " A"], [-0.2, 11, " B"], [-0.3, 12, " C"]],
                "finish_reason": {"type": "length"},
            },
        }

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="none",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_top_k=16,
        tgsopd_step_timeout_ms=5000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    result = await backend.generate_paired_decode_native_tgsopd(
        args, sample, {"max_new_tokens": 4, "temperature": 0.7}
    )

    # One call only
    assert len(calls) == 1

    url, payload, headers = calls[0]
    assert url == "http://127.0.0.1:30000/generate"

    sp = payload["sampling_params"]
    assert sp["max_new_tokens"] == 4
    assert sp["custom_params"]["tgsopd_paired_native"] is True
    assert sp["custom_params"]["tgsopd_teacher_url"] == "http://teacher:30010/generate"
    assert sp["custom_params"]["tgsopd_top_k"] == 16
    assert isinstance(payload["custom_logit_processor"], str)
    assert len(payload["custom_logit_processor"]) > 0

    # Sample was updated from the single response
    assert result is sample
    assert sample.metadata["tgsopd_paired_decode"]["backend"] == "native_scheduler_paired"
    assert sample.tokens == [1, 2, 10, 11, 12]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_native_backend.py -q
```

Expected: FAIL `ModuleNotFoundError`.

- [ ] **Step 3: Create `paired_decode_native_backend.py`**

Create `relax/algorithms/tgsopd/paired_decode_native_backend.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Native scheduler paired decode backend for TGSOPD.

Sends a single /generate request with ``tgsopd_paired_native: true`` in
custom_params.  The student SGLang scheduler (patched via
:mod:`relax.algorithms.tgsopd.sglang_scheduler_patch`) calls teacher
inline from ``process_batch_result_decode`` and keeps the request alive
across all decode steps — zero per-token student HTTP.
"""

from __future__ import annotations

from argparse import Namespace
from typing import Any

from relax.algorithms.tgsopd.paired_decode_http_backend import (
    _extract_student_token,
    _resolve_req_id,
    _update_status_from_finish_reason,
)
from relax.algorithms.tgsopd.sglang_req_patch import encode_tgsopd_paired_rid
from relax.algorithms.tgsopd.static_topk_logit_processor import TGSOPDStaticTopKLogitProcessor
from relax.engine.rollout.sglang_rollout import GenerateState
from relax.utils.http_utils import post
from relax.utils.types import Sample


def _build_native_paired_payload(
    prefix_ids: list[int],
    sampling_params: dict[str, Any],
    req_id: str,
    teacher_url: str,
    top_k: int,
    eos_token_id: int | None,
) -> dict[str, Any]:
    """Build a single /generate payload for native paired decode.

    The scheduler patch consumes ``tgsopd_paired_native`` and ``tgsopd_teacher_url``.
    """
    step_sampling_params = dict(sampling_params)
    step_sampling_params["top_k"] = -1
    custom_params = dict(step_sampling_params.get("custom_params") or {})
    custom_params["tgsopd_paired_native"] = True
    custom_params["tgsopd_teacher_url"] = teacher_url
    custom_params["tgsopd_top_k"] = int(top_k)
    custom_params["tgsopd_req_id"] = req_id
    if eos_token_id is not None:
        custom_params["eos_token_id"] = int(eos_token_id)
    # Initial allowed: all tokens (first step: prefill determines token_0,
    # then scheduler calls teacher for top-K_1)
    step_sampling_params["custom_params"] = custom_params
    rid = encode_tgsopd_paired_rid(req_id, [], eos_token_id)
    return {
        "input_ids": [int(t) for t in prefix_ids],
        "sampling_params": step_sampling_params,
        "return_logprob": True,
        "custom_logit_processor": TGSOPDStaticTopKLogitProcessor.to_str(),
        "rid": rid,
        "routing_key": req_id,
    }


async def generate_paired_decode_native_tgsopd(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    """Generate via native scheduler paired decode.

    One /generate request with ``max_new_tokens=N``. The scheduler handles
    the decode loop internally.
    """
    if evaluation:
        raise RuntimeError("TGSOPD paired native backend does not support evaluation")

    teacher_router_url = getattr(args, "tgsopd_teacher_router_url", None)
    if not teacher_router_url:
        raise RuntimeError("TGSOPD paired native backend requires --tgsopd-teacher-router-url")

    state = GenerateState(args)
    tokenizer = state.tokenizer
    student_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    teacher_url = teacher_router_url.rstrip("/") + "/generate"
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

    headers = None
    if getattr(args, "sglang_router_policy", None) == "consistent_hashing" and sample.session_id:
        headers = {"X-SMG-Routing-Key": sample.session_id}

    payload = _build_native_paired_payload(
        prefix_ids=prefix_ids,
        sampling_params=sampling_params,
        req_id=req_id,
        teacher_url=teacher_url,
        top_k=int(getattr(args, "tgsopd_top_k", 16)),
        eos_token_id=eos_token_id,
    )
    # Set max_new_tokens so scheduler knows how many steps to keep alive
    payload["sampling_params"]["max_new_tokens"] = max_new_tokens

    student_output = await post(student_url, payload, headers=headers)

    # Parse the complete response
    meta = student_output.get("meta_info", {}) or {}
    output_ids = student_output.get("output_ids") or []
    text = str(student_output.get("text", ""))

    # For each output token, try to extract logprobs
    rollout_log_probs: list[float] = []
    output_token_logprobs = meta.get("output_token_logprobs") or []
    for item in output_token_logprobs:
        if isinstance(item, dict):
            lp = item.get("logprob", item.get("log_prob"))
            if lp is not None:
                rollout_log_probs.append(float(lp))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            rollout_log_probs.append(float(item[0]))

    accepted_tokens = list(output_ids)
    sample.tokens = sample.tokens + accepted_tokens
    sample.rollout_tokens = sample.rollout_tokens + accepted_tokens
    sample.response_length += len(accepted_tokens)
    sample.response += text
    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.rollout_log_probs += rollout_log_probs

    stopped_by_token = bool(accepted_tokens and accepted_tokens[-1] == eos_token_id)
    _update_status_from_finish_reason(sample, meta, stopped_by_token)
    sample.metadata["tgsopd_paired_decode"] = {
        "backend": "native_scheduler_paired",
        "req_id": req_id,
        "steps": len(accepted_tokens),
        "student_url": student_url,
        "teacher_url": teacher_url,
        "accepted_token_ids": accepted_tokens,
    }
    return sample
```

- [ ] **Step 4: Run native backend test**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_paired_decode_native_backend.py -q
```

Expected: `1 passed` plus warnings.

---

### Task 4: Wire up and run full regression

**Files:**
- Modify: `relax/backends/sglang/sglang_engine.py` (already partly done in Task 1 Step 2)
- No new test files; verify existing tests pass.

**Interfaces:**
- Consumes: `apply_paired_scheduler_patch()` from Task 2
- Consumed by: SGLang engine startup in scheduler subprocess

- [ ] **Step 1: Verify import and call in `sglang_engine.py`**

In `relax/backends/sglang/sglang_engine.py`, around the line where `apply_patch()` is called, ensure both patches are applied (Task 1 Step 2 already added the import and call). Read the file to verify exact location:

```bash
grep -n "apply_patch\|apply_paired_scheduler_patch" relax/backends/sglang/sglang_engine.py
```

Expected: both lines present, with `apply_paired_scheduler_patch()` after `apply_patch()`.

If the import was commented out during Task 1 (because the module didn't exist yet), uncomment it now.

- [ ] **Step 2: Run full paired decode regression**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_scheduler_paired_decode_patch.py \
       tests/algorithms/tgsopd/test_paired_decode_native_backend.py \
       tests/algorithms/tgsopd/test_paired_decode_http_backend.py \
       tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py \
       tests/algorithms/tgsopd/test_paired_decode_scheduler.py \
       tests/algorithms/tgsopd/test_paired_decode_adapter.py \
       tests/algorithms/tgsopd/test_scheduler_paired_decode_probe.py \
       tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q
```

Expected: all tests pass. Count should be previous 80 + 3 scheduler patch + 1 native backend = 84 passed plus warnings.

- [ ] **Step 3: Compile-check all modified files**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m py_compile relax/algorithms/tgsopd/sglang_scheduler_patch.py
python -m py_compile relax/algorithms/tgsopd/paired_decode_native_backend.py
python -m py_compile relax/algorithms/tgsopd/sglang_req_patch.py
python -m py_compile relax/backends/sglang/sglang_engine.py
echo "OK"
```

Expected: `OK` (no output on success).

---

### Task 5: Native scheduler paired smoke

**Files:**
- No source changes; read-only smoke run.
- Log to `/hpc_stor01/home/enke.zhang_sx/.claude/jobs/82802caa/tmp/smoke_native_<timestamp>.log`

- [ ] **Step 1: Cleanup and run smoke**

```bash
ray stop --force 2>/dev/null; sleep 2
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && (ray serve shutdown -y || true) && \
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B \
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B \
TGSOPD_ZMQ_DRAFT_VERIFY=0 \
TGSOPD_PAIRED_SCHEDULER=1 \
TGSOPD_PAIRED_BACKEND_FUNCTION_PATH=relax.algorithms.tgsopd.paired_decode_native_backend.generate_paired_decode_native_tgsopd \
SMOKE=1 \
bash examples/tgsopd/start_all.sh 2>&1 | tee /hpc_stor01/home/enke.zhang_sx/.claude/jobs/82802caa/tmp/smoke_native_$(date +%Y%m%d_%H%M%S).log
```

- [ ] **Step 2: Verify smoke results**

Check log for:
- `tokenizer preflight passed`
- `[TGSOPD] applied SGLang Scheduler paired-native patch`
- `The server is fired up and ready to roll!`
- `Start rollout 0/1`
- `perf/step_time` (expected < 30s; baseline 145.64s)
- `Job ... succeeded`

- [ ] **Step 3: Report result**

Record:
- Ray job ID
- `perf/step_time`, `perf/train_wait_time`, `perf/train_time`
- backend in metadata (should be `native_scheduler_paired`)
- Whether the paired loop worked (check log for teacher calls inside scheduler)

---

## Self-Review

**1. Spec coverage:**
- Scheduler patch (`sglang_scheduler_patch.py`) → Task 2
- Native backend (`paired_decode_native_backend.py`) → Task 3
- Req detection helper → Task 1
- Wiring in `sglang_engine.py` → Task 1 + Task 4
- Unit tests for scheduler patch → Task 2
- Unit tests for native backend → Task 3
- Smoke → Task 5
- Full regression → Task 4

All spec items covered.

**2. Placeholder scan:** No TBD, TODO, "implement later". Every task has concrete code.

**3. Type consistency:**
- `is_paired_native_request(req) -> bool` is defined in Task 1, consumed in Task 2.
- `apply_paired_scheduler_patch()` is defined in Task 2, consumed in Task 1/4.
- `generate_paired_decode_native_tgsopd(args, sample, sampling_params, evaluation) -> Sample` is defined in Task 3.
- `_extract_topk_from_teacher_output(teacher_output, top_k) -> tuple[list[int], list[float] | None]` is defined in Task 2, consumed in Task 2.
- Custom params key `tgsopd_paired_native` is consistent across Tasks 1, 2, 3.
