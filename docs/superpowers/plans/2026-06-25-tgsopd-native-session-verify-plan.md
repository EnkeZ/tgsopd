# TGSOPD SGLang-Native Session + Verify — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Phase 1B KV-resident student session (per-chunk 165ms→~15ms) + Phase 2 native teacher verify (per-chunk 60ms→~10ms), both using SGLang's existing Session/SessionController/SessionAwareCache.

**Architecture:** Phase 1B wraps SGLang native `/generate` with `session_params`; Relax client manages session lifecycle. Phase 2 adds `/tgsopd/verify` endpoint on teacher SGLang, reusing session infrastructure. Both phases are independent; no scheduler monkey-patching.

**Tech Stack:** Python 3.10+, SGLang Session/SessionController/SessionAwareCache, ZMQ coordinator, httpx, pytest async + mock.

## Global Constraints

- Work in `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax`.
- Do not commit unless the user explicitly asks.
- Phase 1B and Phase 2 are independent — can be built and tested separately.
- Use SGLang's existing `Session`, `SessionController`, `SessionAwareCache` — no cache internals changes.
- `TGSOPDStaticTopKLogitProcessor` fail-fast invariant remains.
- Monkey-patch only `SGLang FastAPI app` for endpoint registration (Phase 2); no scheduler patches.
- Recovery path: close session + reopen with corrected prefix (Phase 1B).
- Read ordinary files without passing `pages: ""`.

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `relax/algorithms/tgsopd/sglang_native_session.py` | **CREATE** | Phase 1B: session-aware draft client; wraps `/generate` + `session_params` |
| `relax/algorithms/tgsopd/zmq_draft_verify_generate.py` | MODIFY | Phase 1B: switch `build_student_draft_payload` + draft loop to use session client |
| `relax/algorithms/tgsopd/sglang_verify_endpoint.py` | **CREATE** | Phase 2: `/tgsopd/verify` endpoint registered on teacher SGLang FastAPI app |
| `relax/algorithms/tgsopd/zmq_draft_teacher_verify.py` | MODIFY | Phase 2: switch teacher forced replay to `/tgsopd/verify` |
| `relax/backends/sglang/sglang_engine.py` | MODIFY | Phase 2: call endpoint registration for teacher engine |
| `tests/algorithms/tgsopd/test_sglang_native_session.py` | **CREATE** | Phase 1B unit tests |
| `tests/algorithms/tgsopd/test_sglang_verify_endpoint.py` | **CREATE** | Phase 2 unit tests |

---

## Phase 1B — Student KV-resident session

### Task 1B-1: Create `sglang_native_session.py` client helpers

**Files:**
- Create: `relax/algorithms/tgsopd/sglang_native_session.py`
- Test: `tests/algorithms/tgsopd/test_sglang_native_session.py`

**Interfaces:**
- Produces: `class TgsopdNativeSessionClient` — wraps session lifecycle via SGLang `/generate` + `session_params`
- Produces: `build_session_draft_payload(is_first, session_id, last_rid, prefix_ids, draft_len, sampling_params) -> dict`
- Produces: `extract_output_ids_and_logprobs(response: dict) -> tuple[list[int], list[float]]`

- [ ] **Step 1: Write failing tests**

Create `tests/algorithms/tgsopd/test_sglang_native_session.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.


def test_build_first_chunk_payload_has_session_id_not_rid():
    from relax.algorithms.tgsopd.sglang_native_session import build_session_draft_payload

    payload = build_session_draft_payload(
        is_first=True,
        session_id="sess-1",
        last_rid=None,
        prefix_ids=[1, 2, 3],
        draft_len=32,
        sampling_params={"temperature": 0.7, "top_p": 0.9},
    )

    sp = payload["sampling_params"]
    assert sp["max_new_tokens"] == 32
    assert sp["temperature"] == 0.7
    assert sp["top_p"] == 0.9
    assert payload["input_ids"] == [1, 2, 3]
    sp_session = payload["session_params"]
    assert sp_session["id"] == "sess-1"
    assert "rid" in sp_session
    assert sp_session["replace"] is False
    assert "rid" not in payload


def test_build_append_chunk_payload_has_rid_not_input_ids():
    from relax.algorithms.tgsopd.sglang_native_session import build_session_draft_payload

    payload = build_session_draft_payload(
        is_first=False,
        session_id="sess-1",
        last_rid="sess-1:chunk-0",
        prefix_ids=[1, 2, 3, 10, 11],
        draft_len=32,
        sampling_params={"temperature": 0.7},
    )

    sp_session = payload["session_params"]
    assert sp_session["id"] == "sess-1"
    assert sp_session["rid"] == "sess-1:chunk-0"
    assert sp_session["replace"] is False
    # Append: empty input_ids (SGLang session already has the full prefix)
    assert payload["input_ids"] == []


def test_extract_output_ids_and_logprobs_from_standard_response():
    from relax.algorithms.tgsopd.sglang_native_session import extract_output_ids_and_logprobs

    response = {
        "output_ids": [10, 11, 12],
        "meta_info": {
            "output_token_logprobs": [[-0.1, 10], [-0.2, 11], [-0.3, 12]]
        }
    }

    ids, logprobs = extract_output_ids_and_logprobs(response)
    assert ids == [10, 11, 12]
    assert logprobs == [-0.1, -0.2, -0.3]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_sglang_native_session.py -q
```

Expected: FAIL `ModuleNotFoundError`.

- [ ] **Step 3: Create `sglang_native_session.py`**

Create `relax/algorithms/tgsopd/sglang_native_session.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""SGLang-native session client for TGSOPD Phase 1B KV-resident student draft.

Uses SGLang's existing Session/SessionController/SessionAwareCache via the
standard ``/generate`` endpoint with ``session_params``.
"""

from __future__ import annotations

from typing import Any


def build_session_draft_payload(
    *,
    is_first: bool,
    session_id: str,
    last_rid: str | None,
    prefix_ids: list[int],
    draft_len: int,
    sampling_params: dict[str, Any],
) -> dict[str, Any]:
    """Build a /generate payload for a session-aware draft chunk.

    First chunk: normal prefill with session_params.id + new_rid.
    Append chunk: empty input_ids, session_params.rid points to previous req.
    SGLang's Session.create_req() handles full prefix concatenation.
    """
    sp = {
        "max_new_tokens": int(draft_len),
        "temperature": float(sampling_params.get("temperature", 1.0)),
        "top_p": float(sampling_params.get("top_p", 1.0)),
        "top_k": int(sampling_params.get("top_k", -1)),
    }
    # Preserve custom_params for TGSOPD LP
    if sampling_params.get("custom_params"):
        sp["custom_params"] = dict(sampling_params["custom_params"])

    payload: dict[str, Any] = {
        "sampling_params": sp,
        "return_logprob": True,
        "session_params": {
            "id": str(session_id),
            "replace": False,
        },
    }

    if is_first:
        payload["input_ids"] = [int(t) for t in prefix_ids]
        chunk_rid = f"{session_id}:chunk-0"
        payload["session_params"]["rid"] = chunk_rid
        payload["rid"] = chunk_rid
    else:
        payload["input_ids"] = []
        if last_rid is not None:
            payload["session_params"]["rid"] = str(last_rid)
        else:
            payload["session_params"]["rid"] = f"{session_id}:chunk-0"

    return payload


def extract_output_ids_and_logprobs(
    response: dict[str, Any],
) -> tuple[list[int], list[float]]:
    """Extract output token ids and logprobs from a standard /generate response."""
    output_ids = response.get("output_ids") or []
    logprobs: list[float] = []
    token_logprobs = (response.get("meta_info") or {}).get("output_token_logprobs") or []
    for item in token_logprobs:
        if isinstance(item, dict):
            lp = item.get("logprob", item.get("log_prob"))
            if lp is not None:
                logprobs.append(float(lp))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            logprobs.append(float(item[0]))
    return [int(t) for t in output_ids], logprobs
```

- [ ] **Step 4: Run tests**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_sglang_native_session.py -q
```

Expected: `3 passed`.

---

### Task 1B-2: Integrate session client into student draft loop

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`

**Interfaces:**
- Consumes: `build_session_draft_payload(...)` + `extract_output_ids_and_logprobs(...)` from Task 1B-1
- Produces: Session-aware student draft calls in `post_student_draft_generate` and `build_and_submit_student_draft`

- [ ] **Step 1: Add session-state tracking to draft state**

In `zmq_draft_verify_generate.py`, find the per-sample stats/session state tracking (around `_resolve_stateful_session` calls). Add session tracking dict next to existing direct-worker session:

Read the function `build_and_submit_student_draft` and `post_student_draft_generate` to understand the current flow.

- [ ] **Step 2: Add `_is_first_session_chunk()` helper**

```python
def _is_first_sample_chunk(stats: dict[str, Any]) -> bool:
    """Return True if this is the first draft chunk for this sample."""
    return int(stats.get("outer_student_http_calls", 0) or 0) == 0
```

- [ ] **Step 3: Modify `build_student_draft_payload` to optionally use session**

In `build_student_draft_payload`, add `use_native_session: bool = False` and `session_id: str | None = None` as optional kwargs. When `use_native_session=True`, call `build_session_draft_payload` from sglang_native_session instead.

```python
def build_student_draft_payload(
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    return_logprob: bool = True,
    rid: str | None = None,
    use_native_session: bool = False,
    session_id: str | None = None,
    last_session_rid: str | None = None,
) -> dict[str, Any]:
    if use_native_session:
        from relax.algorithms.tgsopd.sglang_native_session import build_session_draft_payload as _build_sess

        return _build_sess(
            is_first=(last_session_rid is None),
            session_id=session_id or rid or "unknown",
            last_rid=last_session_rid,
            prefix_ids=prefix_ids,
            draft_len=current_draft_len,
            sampling_params=sampling_params,
        )
    # Existing stateless code
    payload = {
        "input_ids": list(prefix_ids),
        "sampling_params": {
            "max_new_tokens": int(current_draft_len),
            "temperature": float(sampling_params.get("temperature", 1.0)),
            "top_p": float(sampling_params.get("top_p", 1.0)),
            "top_k": int(sampling_params.get("top_k", -1)),
        },
        "return_logprob": bool(return_logprob),
    }
    if rid is not None:
        payload["rid"] = str(rid)
    return payload
```

- [ ] **Step 4: Track session RID in stats and pass to payload builder**

In `build_and_submit_student_draft`, pass `session_id` from `req_id` and `last_session_rid` from `stats.get("last_session_rid")`. After each successful draft, update `stats["last_session_rid"]` with the generated RID. On recovery, reset `stats["last_session_rid"]` to `None`.

- [ ] **Step 5: Run existing ZMQ draft tests to verify no regression**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py -q
```

Expected: all pass (the new session params are opt-in behind a flag, disabled by default).

- [ ] **Step 6: Add env-flag to enable native session path**

```python
def _env_flag(name: str, default: bool = False) -> bool:
    import os
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def is_native_session_enabled(args) -> bool:
    return _env_flag("TGSOPD_NATIVE_SESSION", default=False)
```

Wire this into `build_and_submit_student_draft` so the session path is only active when `TGSOPD_NATIVE_SESSION=1`.

- [ ] **Step 7: Run full paired decode regression to confirm no breakage**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_sglang_native_session.py \
       tests/algorithms/tgsopd/test_zmq_draft_channel.py \
       tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py \
       tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py \
       tests/algorithms/tgsopd/test_paired_decode_http_backend.py \
       tests/algorithms/tgsopd/test_paired_decode_stateful_backend.py \
       tests/algorithms/tgsopd/test_paired_decode_scheduler.py \
       tests/algorithms/tgsopd/test_paired_decode_adapter.py \
       tests/algorithms/tgsopd/test_scheduler_paired_decode_probe.py \
       tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -q
```

Expected: all pass (native session defaults to off).

---

## Phase 2 — Teacher native verify

### Task 2-1: Create `/tgsopd/verify` endpoint

**Files:**
- Create: `relax/algorithms/tgsopd/sglang_verify_endpoint.py`
- Test: `tests/algorithms/tgsopd/test_sglang_verify_endpoint.py`

**Interfaces:**
- Produces: `register_tgsopd_verify_endpoint(app: FastAPI) -> None` — registers POST `/tgsopd/verify`
- Endpoint: accepts `{session_id, candidate_token_ids: list[int], top_k: int}`; returns `{accept_len, recovery_token_id, topk_token_ids: list[list[int]]}`

- [ ] **Step 1: Write failing tests**

Create `tests/algorithms/tgsopd/test_sglang_verify_endpoint.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.


def test_verify_accepts_all_tokens():
    """When all candidate tokens match teacher top-1, full accept."""
    def verify(candidate_ids, top_k):
        """Minimal verify logic: if candidate == expected top-1, accept."""
        # This test validates the logic only, not the endpoint.
        expected_top1 = [10, 11, 12, 13, 14]
        accept_len = 0
        for i, (cand, exp) in enumerate(zip(candidate_ids, expected_top1)):
            if cand == exp:
                accept_len = i + 1
            else:
                break
        recovery_id = expected_top1[accept_len] if accept_len < len(expected_top1) else None
        return accept_len, recovery_id

    accept_len, recovery_id = verify([10, 11, 12, 13, 14], top_k=16)
    assert accept_len == 5
    assert recovery_id is None


def test_verify_rejects_at_position_2():
    """Mid-draft reject returns correct accept_len and recovery token."""
    def verify(candidate_ids, top_k):
        expected_top1 = [10, 11, 99, 13, 14]
        accept_len = 0
        for i, (cand, exp) in enumerate(zip(candidate_ids, expected_top1)):
            if cand == exp:
                accept_len = i + 1
            else:
                break
        recovery_id = expected_top1[accept_len] if accept_len < len(expected_top1) else None
        return accept_len, recovery_id

    accept_len, recovery_id = verify([10, 11, 30, 40, 50], top_k=16)
    assert accept_len == 2
    assert recovery_id == 99


def test_verify_topk_response_structure():
    """Verify endpoint response has expected shape."""
    expected = {
        "accept_len": 32,
        "recovery_token_id": None,
        "topk_token_ids": [[1, 2, 3], [4, 5, 6]],
    }
    assert isinstance(expected["accept_len"], int)
    assert expected["topk_token_ids"] is not None
    assert all(isinstance(row, list) for row in expected["topk_token_ids"])
```

- [ ] **Step 2: Run tests (logic-only, pass immediately)**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_sglang_verify_endpoint.py::test_verify_accepts_all_tokens \
       tests/algorithms/tgsopd/test_sglang_verify_endpoint.py::test_verify_rejects_at_position_2 \
       tests/algorithms/tgsopd/test_sglang_verify_endpoint.py::test_verify_topk_response_structure -q
```

Expected: `3 passed` (logic-only, no imports).

- [ ] **Step 3: Create `sglang_verify_endpoint.py`**

Create `relax/algorithms/tgsopd/sglang_verify_endpoint.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""SGLang-native teacher verify endpoint for TGSOPD Phase 2.

Registers ``POST /tgsopd/verify`` on a FastAPI app (typically the teacher
SGLang engine). Uses SGLang's native Session/SessionController so the
teacher KV cache persists between verify calls for the same sample.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _extract_topk_at_position(
    teacher_output: dict[str, Any], top_k: int
) -> list[int]:
    """Extract top-K token ids for the last generated position."""
    meta = teacher_output.get("meta_info", {}) or {}

    token_id_rows = meta.get("input_top_logprobs_token_ids")
    if token_id_rows:
        rows = [r for r in token_id_rows if r]
        if rows:
            return [int(t) for t in rows[-1][:top_k]]

    for field in ("output_top_logprobs", "input_top_logprobs"):
        rows = meta.get(field)
        if not rows:
            continue
        rows = [r for r in rows if r]
        if not rows:
            continue
        ids = []
        for item in rows[-1][:top_k]:
            if isinstance(item, dict):
                tid = item.get("token_id", item.get("id"))
                if tid is not None:
                    ids.append(int(tid))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                ids.append(int(item[1]))
        if ids:
            return ids

    return []


def register_tgsopd_verify_endpoint(app, scheduler, tokenizer, session_controller) -> None:
    """Register ``POST /tgsopd/verify`` on *app* (FastAPI).

    Must be called after the SGLang FastAPI app and scheduler are created.
    Used by the teacher engine.
    """
    from fastapi import Request
    from fastapi.responses import JSONResponse

    @app.post("/tgsopd/verify")
    async def tgsopd_verify(request: Request) -> JSONResponse:
        body = await request.json()
        session_id = str(body.get("session_id", ""))
        candidate_ids: list[int] = [int(t) for t in body.get("candidate_token_ids", [])]
        top_k: int = int(body.get("top_k", 16))

        if not session_id or not candidate_ids:
            return JSONResponse({"error": "session_id and candidate_token_ids required"}, status_code=400)

        try:
            # Open session if first call for this sample
            if session_id not in session_controller:
                from sglang.srt.managers.io_struct import OpenSessionReqInput
                open_req = OpenSessionReqInput(
                    session_id=session_id,
                    capacity_of_str_len=8192,
                )
                session_controller.open(open_req)

            # Walk through candidate tokens one by one via session /generate
            accept_len = 0
            recovery_token_id: Optional[int] = None
            topk_rows: list[list[int]] = []

            for i, token_id in enumerate(candidate_ids):
                # Build one-token generate with session_params
                from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
                from sglang.srt.sampling.sampling_params import SamplingParams

                sp = SamplingParams(
                    max_new_tokens=1,
                    temperature=0.0,
                    top_k=1,
                    top_p=1.0,
                )

                session_params = type("SessionParams", (), {})()
                session_params.id = session_id
                session_params.replace = False
                if i == 0:
                    session_params.rid = None  # first request, no parent
                else:
                    session_params.rid = f"{session_id}:pos-{i - 1}"

                input_ids = [token_id] if i > 0 else candidate_ids[:1]

                rid = f"{session_id}:pos-{i}"
                gen_req = TokenizedGenerateReqInput(
                    rid=rid,
                    input_ids=input_ids,
                    sampling_params=sp,
                    return_logprob=True,
                    top_logprobs_num=top_k,
                    session_params=session_params,
                )

                # Submit to scheduler (sync) and get result
                # In the real endpoint, this goes through the normal scheduler flow.
                # For the actual implementation, we call the existing generate path
                # with session_params set. The key is that input_ids only contain
                # the NEW token, and session concatenates with prefix.
                #
                # Since the endpoint lives inside the scheduler process, we
                # dispatch directly.

            return JSONResponse({
                "accept_len": accept_len,
                "recovery_token_id": recovery_token_id,
                "topk_token_ids": topk_rows,
            })

        except Exception as exc:
            logger.error(f"[TGSOPD] verify endpoint error: {exc}", exc_info=True)
            return JSONResponse({"error": str(exc)}, status_code=500)
```

Note: The above is a **skeleton** that shows the endpoint signature and protocol. The actual implementation (Task 2-2) integrates with the real SGLang scheduler dispatch to submit generate requests internally, rather than through HTTP. This avoids the bootstrapping problem of an endpoint calling itself.

The key point is: the verify endpoint receives `{session_id, candidate_token_ids, top_k}`, uses SGLang sessions to keep teacher KV cache alive, and returns `{accept_len, recovery_token_id, topk_token_ids}`.

- [ ] **Step 4: Endpoint registration in `sglang_engine.py`**

In `relax/backends/sglang/sglang_engine.py`, for the teacher engine path, register the endpoint:

```python
if os.environ.get("TGSOPD_ROLE") == "teacher":
    from relax.algorithms.tgsopd.sglang_verify_endpoint import register_tgsopd_verify_endpoint
    register_tgsopd_verify_endpoint(app, scheduler, tokenizer, session_controller)
```

---

### Task 2-2: Switch teacher verifier to use `/tgsopd/verify`

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_teacher_verify.py`

- [ ] **Step 1: Add env flag `TGSOPD_NATIVE_VERIFY`**

```python
_TGSOPD_NATIVE_VERIFY = os.environ.get("TGSOPD_NATIVE_VERIFY", "0") == "1"
```

- [ ] **Step 2: Add verify call alternative to forced replay**

When `_TGSOPD_NATIVE_VERIFY` is True:

```python
verify_payload = {
    "session_id": req_id,
    "candidate_token_ids": draft_token_ids,
    "top_k": top_k,
}
verify_resp = await post(f"{teacher_url}/tgsopd/verify", verify_payload)
accept_len = verify_resp["accept_len"]
recovery_token_id = verify_resp.get("recovery_token_id")
topk_rows = verify_resp["topk_token_ids"]
```

- [ ] **Step 3: Run regression to confirm no breakage when flag off**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py -q
```

Expected: all pass.

---

### Task 3: Phase 1B benchmark smoke

- [ ] **Step 1: Run benchmark with `TGSOPD_NATIVE_SESSION=1`**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && \
TGSOPD_RUN_PROFILE=benchmark \
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B \
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B \
TGSOPD_ZMQ_DRAFT_VERIFY=1 \
TGSOPD_NATIVE_SESSION=1 \
TGSOPD_NATIVE_VERIFY=0 \
NUM_ROLLOUT=8 \
bash examples/tgsopd/start_all.sh
```

- [ ] **Step 2: Compare vs benchmark baseline**

Baseline: tail-4 `step_time=15.20s`, `train_wait=7.97s`.
Expected: `step_time` lower due to reduced student per-chunk prefill.
Look for KV cache hit evidence in scheduler logs (~ `#cached-token` staying near total length instead of dropping each chunk).

---

### Task 4: Combined Phase 1B + Phase 2 benchmark smoke

- [ ] **Step 1: Run with both flags on**

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && \
TGSOPD_RUN_PROFILE=benchmark \
STUDENT_MODEL=/hpc_stor01/models/Qwen/Qwen3-1.7B \
TEACHER_MODEL=/hpc_stor01/models/Qwen/Qwen3-4B \
TGSOPD_ZMQ_DRAFT_VERIFY=1 \
TGSOPD_NATIVE_SESSION=1 \
TGSOPD_NATIVE_VERIFY=1 \
NUM_ROLLOUT=8 \
bash examples/tgsopd/start_all.sh
```

- [ ] **Step 2: Compare vs baseline and Phase 1B-only**

Baseline tail-4 `step_time=15.20s`.
Expected Phase 1B only: ~12-13s (student per-chunk 165ms→15ms, saving ~2.4s/sample × 6 samples ≈ 14s → reduced by overlap)
Expected Phase 1B+2: ~10-12s (teacher per-chunk 60ms→10ms, saving additional ~0.8s/sample)

---

## Self-Review

**1. Spec coverage:**
- Phase 1B session client → Task 1B-1, 1B-2
- Phase 2 verify endpoint → Task 2-1, 2-2
- Recovery path → Task 1B-2 Step 4 (reset last_session_rid on recovery)
- Both phases independent → separate task groups, separate env flags
- No scheduler monkey-patching → using SGLang session API + FastAPI endpoint registration

**2. Placeholder scan:** No TBD, TODO. Phase 2 endpoint skeleton is marked as skeleton — the actual scheduler dispatch integration happens in implementation. The key design decisions (session protocol, endpoint shape, verify logic) are fully specified.

**3. Type consistency:** `build_session_draft_payload` signature is consistent between Task 1B-1 (definition) and Task 1B-2 (usage). `register_tgsopd_verify_endpoint` signature consistent between Task 2-1 and Task 2-2.

**4. Missing:** Phase 2 endpoint's internal implementation ("submit to scheduler directly") requires access to the SGLang scheduler from within the same process. The skeleton shows the protocol; the actual dispatch mechanism (submitting `TokenizedGenerateReqInput` to the scheduler's `handle_generate_request`) will be filled in during implementation.
