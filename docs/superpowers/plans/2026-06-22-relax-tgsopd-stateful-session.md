# Relax TGSOPD Stateful Session Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in Relax-side path that uses the SGLang TGSOPD Phase 1 stateful session API for student draft generation, while falling back safely to the current stateless direct-worker `/generate` path on any probe/session/generate failure.

**Architecture:** Keep the existing `legacy-zmq + outer-http` draft/verify loop as the control plane. Add a small helper module that probes a sticky direct worker, creates a per-sample session, wraps `session_generate` responses into the existing `/generate` response shape, and closes the session in `finally`; the main generator only chooses between session vs existing stateless calls. Phase 1 still sends full `prefix_ids` in each session generate and still verifies teacher top-K in Relax.

**Tech Stack:** Python 3.10+, `argparse`, Relax TGSOPD modules, existing `relax.utils.http_utils.get/post`, pytest with `pytest.mark.asyncio`, shell launch scripts under `examples/tgsopd`.

---

## Scope and invariants

This plan implements only the Relax client side for the SGLang Phase 1 session skeleton already added in `/hpc_stor01/home/enke.zhang_sx/tgsopd/SGLang-tgsopd-stateful`.

Hard invariants:

1. Default behavior remains unchanged: `TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION` defaults to off.
2. The existing current-best path remains the default:
   - `legacy-zmq + outer-http`
   - `TGSOPD_ZMQ_DRAFT_DIRECT_WORKER=1`
   - `TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY=accepted_per_call`
   - `TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH=0`
3. Session mode must be opt-in and fallback-safe.
4. Phase 1 must not assume KV-resident decode. It accepts `kv_resident=false` and `mode=phase1_fallback_only` from probe.
5. Teacher verification stays in Relax; no server-side `/tgsopd_generate` loop is added here.
6. If probe/create/generate/reset/close fails, Relax must continue through existing stateless `/generate` route when possible.
7. Do not change coordinator protocol or teacher verifier protocol in this plan.

---

## File structure

### Create

- `relax/algorithms/tgsopd/stateful_session.py`
  - Owns all client-side SGLang Phase 1 session API logic.
  - Provides focused pure helpers for tests:
    - `is_student_draft_stateful_session_enabled(args)`
    - `build_tgsopd_session_generate_payload(...)`
    - `unwrap_tgsopd_session_generate_response(...)`
    - `probe_tgsopd_stateful_session(...)`
    - `create_tgsopd_stateful_session(...)`
    - `generate_tgsopd_stateful_session(...)`
    - `reset_tgsopd_stateful_session(...)`
    - `close_tgsopd_stateful_session(...)`
  - Provides a tiny dataclass `TgsopdStatefulSessionClient` storing `worker_url`, `session_id`, `mode`, `enabled`, and `fallback_reason`.

- `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`
  - Unit tests for opt-in flag parsing, payload shape, response unwrapping, probe/create/generate/reset/close wrappers, and fallback behavior.

### Modify

- `relax/algorithms/tgsopd/arguments.py`
  - Add `--tgsopd-zmq-draft-stateful-session` as an opt-in flag.

- `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Add stateful-session metrics keys in `init_zmq_draft_stats()`.
  - Resolve a stateful session after direct-worker route resolution.
  - Route student draft calls through session API when available.
  - Fallback to existing stateless `post_student_draft_generate()` on session failure.
  - Close the session in `finally`.
  - Log session metrics in the existing final logger.

- `examples/tgsopd/smoke_preset.sh`
  - Default `TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=0`.
  - Exporting this default makes the mode visible without enabling it by accident.

- `examples/tgsopd/start_all.sh`
  - Include `stateful_session=${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}` in the fast-path sanity line.
  - Export `TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION` for the Ray job.

- `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
  - Pass `--tgsopd-zmq-draft-stateful-session` when `TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=1`.

- `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`
  - Add script assertions for env forwarding and CLI flag emission.

---

## Task 1: Add stateful session helper module

**Files:**

- Create: `relax/algorithms/tgsopd/stateful_session.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`

- [ ] **Step 1: Write failing tests for opt-in flag parsing and payload/response helpers**

Create `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py` with this initial content:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.algorithms.tgsopd.stateful_session import (
    TgsopdStatefulSessionClient,
    build_tgsopd_session_generate_payload,
    is_student_draft_stateful_session_enabled,
    unwrap_tgsopd_session_generate_response,
)


def test_stateful_session_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION", raising=False)
    args = Namespace()

    assert is_student_draft_stateful_session_enabled(args) is False


def test_stateful_session_can_be_enabled_by_args():
    args = Namespace(tgsopd_zmq_draft_stateful_session=True)

    assert is_student_draft_stateful_session_enabled(args) is True


def test_stateful_session_can_be_enabled_by_env(monkeypatch):
    monkeypatch.setenv("TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION", "1")
    args = Namespace(tgsopd_zmq_draft_stateful_session=None)

    assert is_student_draft_stateful_session_enabled(args) is True


def test_build_tgsopd_session_generate_payload_uses_full_prefix_ids_and_sampling_params():
    payload = build_tgsopd_session_generate_payload(
        session_id="sess-1",
        prefix_ids=[1, 2, 3],
        current_draft_len=8,
        sampling_params={"temperature": 0.7, "top_p": 0.9, "top_k": 20},
        fallback_to_generate=True,
    )

    assert payload == {
        "session_id": "sess-1",
        "input_ids": [1, 2, 3],
        "sampling_params": {
            "max_new_tokens": 8,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 20,
        },
        "fallback_to_generate": True,
    }


def test_unwrap_tgsopd_session_generate_response_returns_inner_generate_output():
    response = {
        "success": True,
        "session_id": "sess-1",
        "mode": "fallback_generate",
        "output": {"output_ids": [11, 22], "meta_info": {"completion_tokens": 2}},
    }

    output = unwrap_tgsopd_session_generate_response(response)

    assert output == {"output_ids": [11, 22], "meta_info": {"completion_tokens": 2}}


def test_unwrap_tgsopd_session_generate_response_rejects_failed_wrapper():
    response = {
        "success": False,
        "session_id": "sess-1",
        "mode": "unavailable",
        "message": "TGSOPD session does not exist",
        "reasons": ["session_not_found"],
    }

    with pytest.raises(RuntimeError, match="session_not_found"):
        unwrap_tgsopd_session_generate_response(response)


def test_stateful_session_client_generate_url_points_to_session_endpoint():
    client = TgsopdStatefulSessionClient(worker_url="http://worker-a:30000", session_id="sess-1", mode="phase1")

    assert client.generate_url == "http://worker-a:30000/tgsopd_session_generate"
    assert client.reset_url == "http://worker-a:30000/tgsopd_session_reset"
    assert client.close_url == "http://worker-a:30000/tgsopd_session_close"
```

- [ ] **Step 2: Run the new tests and verify they fail because the module does not exist**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py -v
```

Expected failure:

```text
ModuleNotFoundError: No module named 'relax.algorithms.tgsopd.stateful_session'
```

- [ ] **Step 3: Implement the minimal helper module**

Create `relax/algorithms/tgsopd/stateful_session.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Client helpers for the opt-in TGSOPD SGLang Phase 1 session API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def is_student_draft_stateful_session_enabled(args: Any) -> bool:
    value = getattr(args, "tgsopd_zmq_draft_stateful_session", None)
    if value is None:
        return _env_flag("TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION", default=False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


@dataclass
class TgsopdStatefulSessionClient:
    worker_url: str
    session_id: str
    mode: str
    enabled: bool = True
    fallback_reason: str | None = None

    @property
    def base_url(self) -> str:
        return self.worker_url.rstrip("/")

    @property
    def generate_url(self) -> str:
        return f"{self.base_url}/tgsopd_session_generate"

    @property
    def reset_url(self) -> str:
        return f"{self.base_url}/tgsopd_session_reset"

    @property
    def close_url(self) -> str:
        return f"{self.base_url}/tgsopd_session_close"


def build_tgsopd_session_generate_payload(
    *,
    session_id: str,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    fallback_to_generate: bool = True,
) -> dict[str, Any]:
    return {
        "session_id": str(session_id),
        "input_ids": [int(x) for x in prefix_ids],
        "sampling_params": {
            "max_new_tokens": int(current_draft_len),
            "temperature": float(sampling_params.get("temperature", 1.0)),
            "top_p": float(sampling_params.get("top_p", 1.0)),
            "top_k": int(sampling_params.get("top_k", -1)),
        },
        "fallback_to_generate": bool(fallback_to_generate),
    }


def unwrap_tgsopd_session_generate_response(response: dict[str, Any]) -> dict[str, Any]:
    if not bool(response.get("success", False)):
        reasons = response.get("reasons") or []
        message = response.get("message") or "TGSOPD session generate failed"
        reason_text = ",".join(str(x) for x in reasons) if reasons else "unknown"
        raise RuntimeError(f"{message}: {reason_text}")
    output = response.get("output")
    if not isinstance(output, dict):
        raise RuntimeError("TGSOPD session generate returned no output")
    return output
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py -v
```

Expected:

```text
7 passed
```

- [ ] **Step 5: Commit Task 1**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/stateful_session.py tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py
git commit -m "feat(tgsopd): add stateful session helpers"
```

---

## Task 2: Add HTTP wrappers for probe/create/generate/reset/close

**Files:**

- Modify: `relax/algorithms/tgsopd/stateful_session.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`

- [ ] **Step 1: Add failing tests for wrapper endpoints and fallback decisions**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`:

```python
@pytest.mark.asyncio
async def test_probe_tgsopd_stateful_session_accepts_phase1_fallback_only():
    from relax.algorithms.tgsopd.stateful_session import probe_tgsopd_stateful_session

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {
            "available": True,
            "mode": "phase1_fallback_only",
            "kv_resident": False,
            "reasons": [],
            "constraints": {"tokenizer_worker_num": 1},
        }

    result = await probe_tgsopd_stateful_session("http://worker-a:30000", fake_post)

    assert calls == [("http://worker-a:30000/tgsopd/direct_worker/probe", {}, None)]
    assert result[0] is True
    assert result[1] == "phase1_fallback_only"
    assert result[2] == []


@pytest.mark.asyncio
async def test_probe_tgsopd_stateful_session_rejects_unavailable_probe():
    from relax.algorithms.tgsopd.stateful_session import probe_tgsopd_stateful_session

    async def fake_post(url, payload, headers=None):
        return {"available": False, "mode": "unavailable", "kv_resident": False, "reasons": ["tp_size must be 1"]}

    result = await probe_tgsopd_stateful_session("http://worker-a:30000", fake_post)

    assert result == (False, "unavailable", ["tp_size must be 1"])


@pytest.mark.asyncio
async def test_create_tgsopd_stateful_session_returns_client():
    from relax.algorithms.tgsopd.stateful_session import create_tgsopd_stateful_session

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"success": True, "session_id": "sess-1", "mode": "phase1_fallback_only", "reasons": []}

    client = await create_tgsopd_stateful_session("http://worker-a:30000", fake_post, session_id="req-1")

    assert calls == [
        ("http://worker-a:30000/tgsopd_session_create", {"session_id": "req-1", "fallback_to_generate": True}, None)
    ]
    assert client == TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000", session_id="sess-1", mode="phase1_fallback_only"
    )


@pytest.mark.asyncio
async def test_generate_tgsopd_stateful_session_unwraps_output():
    from relax.algorithms.tgsopd.stateful_session import generate_tgsopd_stateful_session

    calls = []
    client = TgsopdStatefulSessionClient(worker_url="http://worker-a:30000", session_id="sess-1", mode="phase1")

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"success": True, "session_id": "sess-1", "mode": "fallback_generate", "output": {"output_ids": [11]}}

    output = await generate_tgsopd_stateful_session(
        client,
        fake_post,
        prefix_ids=[1, 2],
        current_draft_len=4,
        sampling_params={"temperature": 0.0},
        headers={"X-SMG-Routing-Key": "req-1"},
    )

    assert calls == [
        (
            "http://worker-a:30000/tgsopd_session_generate",
            {
                "session_id": "sess-1",
                "input_ids": [1, 2],
                "sampling_params": {"max_new_tokens": 4, "temperature": 0.0, "top_p": 1.0, "top_k": -1},
                "fallback_to_generate": True,
            },
            {"X-SMG-Routing-Key": "req-1"},
        )
    ]
    assert output == {"output_ids": [11]}


@pytest.mark.asyncio
async def test_reset_and_close_tgsopd_stateful_session_are_best_effort():
    from relax.algorithms.tgsopd.stateful_session import close_tgsopd_stateful_session, reset_tgsopd_stateful_session

    calls = []
    client = TgsopdStatefulSessionClient(worker_url="http://worker-a:30000", session_id="sess-1", mode="phase1")

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"success": True}

    assert await reset_tgsopd_stateful_session(client, fake_post) is True
    assert await close_tgsopd_stateful_session(client, fake_post) is True
    assert calls == [
        ("http://worker-a:30000/tgsopd_session_reset", {"session_id": "sess-1"}, None),
        ("http://worker-a:30000/tgsopd_session_close", {"session_id": "sess-1"}, None),
    ]
```

- [ ] **Step 2: Run tests and verify they fail on missing wrapper functions**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py -v
```

Expected failure contains one or more of:

```text
ImportError: cannot import name 'probe_tgsopd_stateful_session'
ImportError: cannot import name 'create_tgsopd_stateful_session'
```

- [ ] **Step 3: Implement wrappers in `stateful_session.py`**

Append this code to `relax/algorithms/tgsopd/stateful_session.py`:

```python
async def probe_tgsopd_stateful_session(worker_url: str, post_fn: Any) -> tuple[bool, str, list[str]]:
    response = await post_fn(f"{worker_url.rstrip('/')}/tgsopd/direct_worker/probe", {}, headers=None)
    available = bool(response.get("available", False))
    mode = str(response.get("mode", "unavailable") or "unavailable")
    reasons = [str(x) for x in (response.get("reasons") or [])]
    return available, mode, reasons


async def create_tgsopd_stateful_session(
    worker_url: str,
    post_fn: Any,
    *,
    session_id: str,
) -> TgsopdStatefulSessionClient:
    base_url = worker_url.rstrip("/")
    response = await post_fn(
        f"{base_url}/tgsopd_session_create",
        {"session_id": str(session_id), "fallback_to_generate": True},
        headers=None,
    )
    if not bool(response.get("success", False)):
        reasons = response.get("reasons") or []
        message = response.get("message") or "TGSOPD session create failed"
        raise RuntimeError(f"{message}: {','.join(str(x) for x in reasons)}")
    created_session_id = str(response.get("session_id") or session_id)
    mode = str(response.get("mode", "phase1_fallback_only") or "phase1_fallback_only")
    return TgsopdStatefulSessionClient(worker_url=base_url, session_id=created_session_id, mode=mode)


async def generate_tgsopd_stateful_session(
    client: TgsopdStatefulSessionClient,
    post_fn: Any,
    *,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    payload = build_tgsopd_session_generate_payload(
        session_id=client.session_id,
        prefix_ids=prefix_ids,
        current_draft_len=current_draft_len,
        sampling_params=sampling_params,
        fallback_to_generate=True,
    )
    response = await post_fn(client.generate_url, payload, headers=headers)
    return unwrap_tgsopd_session_generate_response(response)


async def reset_tgsopd_stateful_session(client: TgsopdStatefulSessionClient, post_fn: Any) -> bool:
    response = await post_fn(client.reset_url, {"session_id": client.session_id}, headers=None)
    return bool(response.get("success", False))


async def close_tgsopd_stateful_session(client: TgsopdStatefulSessionClient, post_fn: Any) -> bool:
    response = await post_fn(client.close_url, {"session_id": client.session_id}, headers=None)
    return bool(response.get("success", False))
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py -v
```

Expected:

```text
12 passed
```

- [ ] **Step 5: Commit Task 2**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/stateful_session.py tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py
git commit -m "feat(tgsopd): add stateful session HTTP wrappers"
```

---

## Task 3: Add CLI/env and script plumbing

**Files:**

- Modify: `relax/algorithms/tgsopd/arguments.py`
- Modify: `examples/tgsopd/smoke_preset.sh`
- Modify: `examples/tgsopd/start_all.sh`
- Modify: `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_channel.py`
- Test: `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`

- [ ] **Step 1: Add failing argparse test**

In `tests/algorithms/tgsopd/test_zmq_draft_channel.py`, locate `test_tgsopd_arguments_register_zmq_draft_flags` near the existing TGSOPD argument tests. Add these assertions to that test:

```python
    assert args.tgsopd_zmq_draft_stateful_session is True
    assert default_args.tgsopd_zmq_draft_stateful_session is False
```

Also add this flag to the parse list inside the same test, next to `--tgsopd-zmq-draft-direct-worker`:

```python
            "--tgsopd-zmq-draft-stateful-session",
```

- [ ] **Step 2: Run the targeted argparse test and verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_tgsopd_arguments_register_zmq_draft_flags -v
```

Expected failure:

```text
error: unrecognized arguments: --tgsopd-zmq-draft-stateful-session
```

- [ ] **Step 3: Add CLI flag in `arguments.py`**

In `relax/algorithms/tgsopd/arguments.py`, after the existing `--tgsopd-zmq-draft-direct-worker` argument and before `--tgsopd-zmq-draft-one-step-prefetch`, add:

```python
    group.add_argument(
        "--tgsopd-zmq-draft-stateful-session",
        action="store_true",
        help=(
            "Opt-in: use the SGLang TGSOPD Phase 1 stateful session API for student draft calls "
            "after probing a sticky direct worker. Falls back to stateless direct-worker /generate on any failure."
        ),
    )
```

- [ ] **Step 4: Run the argparse test and verify it passes**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_tgsopd_arguments_register_zmq_draft_flags -v
```

Expected:

```text
1 passed
```

- [ ] **Step 5: Add failing script tests**

In `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`, add assertions in the existing tests that inspect the TGSOPD branch:

```python
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}" = "1" ]; then' in branch
    assert "TGSOPD_ARGS+=(--tgsopd-zmq-draft-stateful-session)" in branch
```

In the test that inspects `start_all.sh` exports, add:

```python
    assert "export TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION" in text
    assert "stateful_session=${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}" in text
```

In the test that inspects `smoke_preset.sh` fast path defaults, add:

```python
    assert 'export TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION="${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}"' in text
```

- [ ] **Step 6: Run script tests and verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -v
```

Expected failure includes missing `TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION` strings.

- [ ] **Step 7: Update shell scripts**

In `examples/tgsopd/smoke_preset.sh`, inside `relax_tgsopd_apply_fast_path_defaults()` after the direct-worker default, add:

```bash
    export TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION="${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}"
```

In `examples/tgsopd/start_all.sh`, change the fast-path sanity line from:

```bash
echo "  ZMQ draft fast path:     verify=${TGSOPD_ZMQ_DRAFT_VERIFY:-0}, mode=${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}, direct_worker=${TGSOPD_ZMQ_DRAFT_DIRECT_WORKER:-0}, adaptive=${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY:-off}, prefetch=${TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH:-0}"
```

to:

```bash
echo "  ZMQ draft fast path:     verify=${TGSOPD_ZMQ_DRAFT_VERIFY:-0}, mode=${TGSOPD_ZMQ_DRAFT_MODE:-outer-http}, direct_worker=${TGSOPD_ZMQ_DRAFT_DIRECT_WORKER:-0}, stateful_session=${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}, adaptive=${TGSOPD_ZMQ_DRAFT_ADAPTIVE_POLICY:-off}, prefetch=${TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH:-0}"
```

In `examples/tgsopd/start_all.sh`, change the export line from:

```bash
export TGSOPD_ZMQ_DRAFT_DIRECT_WORKER TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY
```

to:

```bash
export TGSOPD_ZMQ_DRAFT_DIRECT_WORKER TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION TGSOPD_ZMQ_DRAFT_ONE_STEP_PREFETCH TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY
```

In `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`, after the existing direct-worker flag block:

```bash
    if [ "${TGSOPD_ZMQ_DRAFT_DIRECT_WORKER:-0}" = "1" ]; then
        TGSOPD_ARGS+=(--tgsopd-zmq-draft-direct-worker)
    fi
```

add:

```bash
    if [ "${TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION:-0}" = "1" ]; then
        TGSOPD_ARGS+=(--tgsopd-zmq-draft-stateful-session)
    fi
```

- [ ] **Step 8: Run targeted tests and verify they pass**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_tgsopd_arguments_register_zmq_draft_flags tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -v
```

Expected:

```text
passed
```

- [ ] **Step 9: Commit Task 3**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/arguments.py examples/tgsopd/smoke_preset.sh examples/tgsopd/start_all.sh examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh tests/algorithms/tgsopd/test_zmq_draft_channel.py tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py
git commit -m "feat(tgsopd): expose stateful session opt-in"
```

---

## Task 4: Integrate session generate into ZMQ draft loop with stateless fallback

**Files:**

- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Modify: `tests/algorithms/tgsopd/test_zmq_draft_channel.py`

- [ ] **Step 1: Add failing unit tests for route resolution and fallback**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_channel.py` near existing direct-worker route tests:

```python
@pytest.mark.asyncio
async def test_stateful_session_is_not_used_without_direct_worker():
    from relax.algorithms.tgsopd.zmq_draft_verify_generate import resolve_student_draft_stateful_session

    async def fake_post(url, payload, headers=None):
        raise AssertionError("stateful session should not probe when direct worker is disabled")

    args = Namespace(tgsopd_zmq_draft_direct_worker=False, tgsopd_zmq_draft_stateful_session=True)
    stats = init_zmq_draft_stats(draft_len=32)

    client = await resolve_student_draft_stateful_session(args, None, "req-1", fake_post, stats)

    assert client is None
    assert stats["student_stateful_session_requested"] is True
    assert stats["student_stateful_session_enabled"] is False
    assert stats["student_stateful_session_fallback_chunks"] == 0


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_probes_and_creates_client():
    from relax.algorithms.tgsopd.zmq_draft_verify_generate import resolve_student_draft_stateful_session

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload))
        if url.endswith("/tgsopd/direct_worker/probe"):
            return {"available": True, "mode": "phase1_fallback_only", "kv_resident": False, "reasons": []}
        if url.endswith("/tgsopd_session_create"):
            return {"success": True, "session_id": "req-1", "mode": "phase1_fallback_only", "reasons": []}
        raise AssertionError(url)

    args = Namespace(tgsopd_zmq_draft_direct_worker=True, tgsopd_zmq_draft_stateful_session=True)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate", mode="direct_worker", worker_url="http://worker-a:30000"
    )
    stats = init_zmq_draft_stats(draft_len=32)

    client = await resolve_student_draft_stateful_session(args, route, "req-1", fake_post, stats)

    assert client is not None
    assert client.worker_url == "http://worker-a:30000"
    assert client.session_id == "req-1"
    assert stats["student_stateful_session_probe_attempts"] == 1
    assert stats["student_stateful_session_create_attempts"] == 1
    assert stats["student_stateful_session_enabled"] is True
    assert calls == [
        ("http://worker-a:30000/tgsopd/direct_worker/probe", {}),
        ("http://worker-a:30000/tgsopd_session_create", {"session_id": "req-1", "fallback_to_generate": True}),
    ]


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_falls_back_on_probe_failure():
    from relax.algorithms.tgsopd.zmq_draft_verify_generate import resolve_student_draft_stateful_session

    async def fake_post(url, payload, headers=None):
        raise RuntimeError("404")

    args = Namespace(tgsopd_zmq_draft_direct_worker=True, tgsopd_zmq_draft_stateful_session=True)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate", mode="direct_worker", worker_url="http://worker-a:30000"
    )
    stats = init_zmq_draft_stats(draft_len=32)

    client = await resolve_student_draft_stateful_session(args, route, "req-1", fake_post, stats)

    assert client is None
    assert stats["student_stateful_session_probe_errors"] == 1
    assert stats["student_stateful_session_fallback_reason"] == "RuntimeError"
```

- [ ] **Step 2: Run the new tests and verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_stateful_session_is_not_used_without_direct_worker tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_resolve_student_draft_stateful_session_probes_and_creates_client tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_resolve_student_draft_stateful_session_falls_back_on_probe_failure -v
```

Expected failure:

```text
ImportError: cannot import name 'resolve_student_draft_stateful_session'
```

- [ ] **Step 3: Add metrics keys and imports**

In `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`, add imports near the existing coalescer imports:

```python
from relax.algorithms.tgsopd.stateful_session import (
    TgsopdStatefulSessionClient,
    close_tgsopd_stateful_session,
    generate_tgsopd_stateful_session,
    is_student_draft_stateful_session_enabled,
    probe_tgsopd_stateful_session,
    create_tgsopd_stateful_session,
    reset_tgsopd_stateful_session,
)
```

In `init_zmq_draft_stats()`, after direct-worker keys, add:

```python
        "student_stateful_session_requested": False,
        "student_stateful_session_enabled": False,
        "student_stateful_session_mode": "off",
        "student_stateful_session_probe_attempts": 0,
        "student_stateful_session_probe_errors": 0,
        "student_stateful_session_create_attempts": 0,
        "student_stateful_session_create_errors": 0,
        "student_stateful_session_generate_chunks": 0,
        "student_stateful_session_generate_errors": 0,
        "student_stateful_session_reset_attempts": 0,
        "student_stateful_session_reset_errors": 0,
        "student_stateful_session_close_attempts": 0,
        "student_stateful_session_close_errors": 0,
        "student_stateful_session_fallback_chunks": 0,
        "student_stateful_session_fallback_reason": "",
        "student_stateful_session_probe_ms_sum": 0.0,
        "student_stateful_session_create_ms_sum": 0.0,
        "student_stateful_session_generate_ms_sum": 0.0,
        "student_stateful_session_generate_ms_max": 0.0,
```

- [ ] **Step 4: Implement stateful session resolver**

Add this function after `resolve_student_draft_generate_route()`:

```python
async def resolve_student_draft_stateful_session(
    args: Namespace,
    route: StudentDraftGenerateRoute | None,
    req_id: str,
    post_fn: Any,
    stats: dict[str, Any],
) -> TgsopdStatefulSessionClient | None:
    stats["student_stateful_session_requested"] = is_student_draft_stateful_session_enabled(args)
    if not stats["student_stateful_session_requested"]:
        return None
    if route is None or route.mode != "direct_worker" or not route.worker_url:
        stats["student_stateful_session_enabled"] = False
        stats["student_stateful_session_mode"] = "direct_worker_required"
        stats["student_stateful_session_fallback_reason"] = "direct_worker_required"
        return None

    worker_url = route.worker_url.rstrip("/")
    try:
        probe_start = time.perf_counter()
        stats["student_stateful_session_probe_attempts"] += 1
        available, mode, reasons = await probe_tgsopd_stateful_session(worker_url, post_fn)
        stats["student_stateful_session_probe_ms_sum"] += (time.perf_counter() - probe_start) * 1000.0
        if not available:
            stats["student_stateful_session_mode"] = mode
            stats["student_stateful_session_fallback_reason"] = ",".join(reasons) or "probe_unavailable"
            return None

        create_start = time.perf_counter()
        stats["student_stateful_session_create_attempts"] += 1
        client = await create_tgsopd_stateful_session(worker_url, post_fn, session_id=req_id)
        stats["student_stateful_session_create_ms_sum"] += (time.perf_counter() - create_start) * 1000.0
        stats["student_stateful_session_enabled"] = True
        stats["student_stateful_session_mode"] = client.mode
        return client
    except Exception as exc:
        if stats["student_stateful_session_create_attempts"]:
            stats["student_stateful_session_create_errors"] += 1
        else:
            stats["student_stateful_session_probe_errors"] += 1
        stats["student_stateful_session_enabled"] = False
        stats["student_stateful_session_mode"] = "fallback_stateless"
        stats["student_stateful_session_fallback_reason"] = type(exc).__name__
        logger.warning("[TGSOPD][zmq-draft] stateful session setup failed for req=%s: %s", req_id, exc)
        return None
```

- [ ] **Step 5: Run resolver tests and verify they pass**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_stateful_session_is_not_used_without_direct_worker tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_resolve_student_draft_stateful_session_probes_and_creates_client tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_resolve_student_draft_stateful_session_falls_back_on_probe_failure -v
```

Expected:

```text
3 passed
```

- [ ] **Step 6: Add failing tests for `build_and_submit_student_draft()` using session first and fallback second**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_channel.py`:

```python
@pytest.mark.asyncio
async def test_build_and_submit_student_draft_uses_stateful_session(monkeypatch):
    from relax.algorithms.tgsopd.zmq_draft_verify_generate import build_and_submit_student_draft
    from relax.algorithms.tgsopd.stateful_session import TgsopdStatefulSessionClient

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {
            "success": True,
            "session_id": "sess-1",
            "mode": "fallback_generate",
            "output": {"output_ids": [11, 22], "meta_info": {"output_token_logprobs": [(-0.1, 11), (-0.2, 22)]}},
        }

    class _Channel:
        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids=None):
            return "handle"

    args = Namespace(tgsopd_step_timeout_ms=30000)
    stats = init_zmq_draft_stats(draft_len=32)
    client = TgsopdStatefulSessionClient(worker_url="http://worker-a:30000", session_id="sess-1", mode="phase1")
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate", mode="direct_worker", worker_url="http://worker-a:30000"
    )

    result = await build_and_submit_student_draft(
        args=args,
        post_fn=fake_post,
        ch=_Channel(),
        stats=stats,
        student_url="http://worker-a:30000/generate",
        router_student_url="http://router:30000/generate",
        student_route=route,
        student_headers={"X-SMG-Routing-Key": "req-1"},
        req_id="req-1",
        start_step=0,
        prefix_ids=[1, 2],
        current_draft_len=2,
        sampling_params={"temperature": 0.0},
        stateful_session=client,
    )

    assert calls[0][0] == "http://worker-a:30000/tgsopd_session_generate"
    assert calls[0][1]["session_id"] == "sess-1"
    assert calls[0][1]["input_ids"] == [1, 2]
    assert result["candidate_token_ids"] == [11, 22]
    assert stats["student_stateful_session_generate_chunks"] == 1
    assert stats["student_stateful_session_fallback_chunks"] == 0


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_falls_back_to_stateless_on_session_generate_error():
    from relax.algorithms.tgsopd.zmq_draft_verify_generate import build_and_submit_student_draft
    from relax.algorithms.tgsopd.stateful_session import TgsopdStatefulSessionClient

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/tgsopd_session_generate"):
            raise RuntimeError("session gone")
        return {"output_ids": [33], "meta_info": {"output_token_logprobs": [(-0.3, 33)]}}

    class _Channel:
        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids=None):
            return "handle"

    args = Namespace(tgsopd_step_timeout_ms=30000)
    stats = init_zmq_draft_stats(draft_len=32)
    client = TgsopdStatefulSessionClient(worker_url="http://worker-a:30000", session_id="sess-1", mode="phase1")
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate", mode="direct_worker", worker_url="http://worker-a:30000"
    )

    result = await build_and_submit_student_draft(
        args=args,
        post_fn=fake_post,
        ch=_Channel(),
        stats=stats,
        student_url="http://worker-a:30000/generate",
        router_student_url="http://router:30000/generate",
        student_route=route,
        student_headers=None,
        req_id="req-1",
        start_step=0,
        prefix_ids=[1, 2],
        current_draft_len=1,
        sampling_params={"temperature": 0.0},
        stateful_session=client,
    )

    assert calls[0][0] == "http://worker-a:30000/tgsopd_session_generate"
    assert calls[1][0] == "http://worker-a:30000/generate"
    assert result["candidate_token_ids"] == [33]
    assert stats["student_stateful_session_generate_errors"] == 1
    assert stats["student_stateful_session_fallback_chunks"] == 1
```

- [ ] **Step 7: Run new tests and verify they fail on unexpected keyword**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_build_and_submit_student_draft_uses_stateful_session tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_build_and_submit_student_draft_falls_back_to_stateless_on_session_generate_error -v
```

Expected failure:

```text
TypeError: build_and_submit_student_draft() got an unexpected keyword argument 'stateful_session'
```

- [ ] **Step 8: Modify `build_and_submit_student_draft()` to use session first**

In `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`, add a new keyword parameter to `build_and_submit_student_draft()`:

```python
    stateful_session: TgsopdStatefulSessionClient | None = None,
```

Replace the existing student request block:

```python
    student_response = await post_student_draft_generate(
        args,
        post_fn,
        stats,
        student_url,
        draft_payload,
        student_headers,
        req_id,
        start_step,
        int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
        fallback_url=router_student_url if student_route.mode == "direct_worker" else None,
        route_mode=student_route.mode,
    )
```

with:

```python
    if stateful_session is not None:
        try:
            session_start = time.perf_counter()
            student_response = await generate_tgsopd_stateful_session(
                stateful_session,
                post_fn,
                prefix_ids=prefix_ids,
                current_draft_len=current_draft_len,
                sampling_params=sampling_params,
                headers=student_headers,
            )
            session_ms = (time.perf_counter() - session_start) * 1000.0
            stats["student_stateful_session_generate_chunks"] += 1
            stats["student_stateful_session_generate_ms_sum"] += session_ms
            stats["student_stateful_session_generate_ms_max"] = max(
                float(stats.get("student_stateful_session_generate_ms_max", 0.0) or 0.0), session_ms
            )
        except Exception as exc:
            stats["student_stateful_session_generate_errors"] += 1
            stats["student_stateful_session_fallback_chunks"] += 1
            stats["student_stateful_session_fallback_reason"] = type(exc).__name__
            logger.warning(
                "[TGSOPD][zmq-draft] stateful session generate failed for req=%s step=%s; fallback to stateless",
                req_id,
                start_step,
            )
            student_response = await post_student_draft_generate(
                args,
                post_fn,
                stats,
                student_url,
                draft_payload,
                student_headers,
                req_id,
                start_step,
                int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
                fallback_url=router_student_url if student_route.mode == "direct_worker" else None,
                route_mode=student_route.mode,
            )
    else:
        student_response = await post_student_draft_generate(
            args,
            post_fn,
            stats,
            student_url,
            draft_payload,
            student_headers,
            req_id,
            start_step,
            int(getattr(args, "tgsopd_step_timeout_ms", 30000)),
            fallback_url=router_student_url if student_route.mode == "direct_worker" else None,
            route_mode=student_route.mode,
        )
```

- [ ] **Step 9: Pass the stateful client through the generation loop**

In `generate_zmq_draft_verify_tgsopd()`, after:

```python
    student_route = await resolve_student_draft_generate_route(args, req_id, get, stats=stats)
    student_url = student_route.url
```

add:

```python
    stateful_session = await resolve_student_draft_stateful_session(args, student_route, req_id, post, stats)
```

In both calls to `build_and_submit_student_draft()` inside the loop, add:

```python
                    stateful_session=stateful_session,
```

For the optimistic prefetch call with `submit_to_teacher=False`, also pass the same `stateful_session`. This is acceptable for Phase 1 because the server session is fallback-only and receives full prefix ids. If Phase 2 becomes KV-resident, revisit this prefetch behavior.

In the rejection/recovery branch after selecting and appending `rec_token`, call reset best-effort:

```python
                if stateful_session is not None:
                    try:
                        stats["student_stateful_session_reset_attempts"] += 1
                        await reset_tgsopd_stateful_session(stateful_session, post)
                    except Exception as exc:
                        stats["student_stateful_session_reset_errors"] += 1
                        logger.warning(
                            "[TGSOPD][zmq-draft] stateful session reset failed for req=%s step=%s: %s",
                            req_id,
                            start_step,
                            exc,
                        )
```

In the `finally` block before `ch.notify_eos(req_id)`, close best-effort:

```python
        if stateful_session is not None:
            try:
                stats["student_stateful_session_close_attempts"] += 1
                await close_tgsopd_stateful_session(stateful_session, post)
            except Exception as exc:
                stats["student_stateful_session_close_errors"] += 1
                logger.warning("[TGSOPD][zmq-draft] stateful session close failed for req=%s: %s", req_id, exc)
```

- [ ] **Step 10: Run targeted unit tests and verify they pass**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_build_and_submit_student_draft_uses_stateful_session tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_build_and_submit_student_draft_falls_back_to_stateless_on_session_generate_error -v
```

Expected:

```text
2 passed
```

- [ ] **Step 11: Add logger metrics**

In the final `logger.info(...)` format string in `generate_zmq_draft_verify_tgsopd()`, after the existing direct-worker fields, add:

```python
        "stateful_session_requested=%s stateful_session_enabled=%s stateful_session_mode=%s "
        "stateful_probe_attempts=%s stateful_probe_errors=%s stateful_create_attempts=%s stateful_create_errors=%s "
        "stateful_generate_chunks=%s stateful_generate_errors=%s stateful_fallback_chunks=%s "
        "stateful_reset_attempts=%s stateful_reset_errors=%s stateful_close_attempts=%s stateful_close_errors=%s "
        "stateful_probe_ms=%.2f stateful_create_ms=%.2f stateful_generate_ms=%.2f stateful_generate_ms_max=%.2f "
        "stateful_fallback_reason=%s "
```

Add these corresponding arguments at the same position in the logger argument list:

```python
        stats["student_stateful_session_requested"],
        stats["student_stateful_session_enabled"],
        stats["student_stateful_session_mode"],
        stats["student_stateful_session_probe_attempts"],
        stats["student_stateful_session_probe_errors"],
        stats["student_stateful_session_create_attempts"],
        stats["student_stateful_session_create_errors"],
        stats["student_stateful_session_generate_chunks"],
        stats["student_stateful_session_generate_errors"],
        stats["student_stateful_session_fallback_chunks"],
        stats["student_stateful_session_reset_attempts"],
        stats["student_stateful_session_reset_errors"],
        stats["student_stateful_session_close_attempts"],
        stats["student_stateful_session_close_errors"],
        stats["student_stateful_session_probe_ms_sum"],
        stats["student_stateful_session_create_ms_sum"],
        stats["student_stateful_session_generate_ms_sum"],
        stats["student_stateful_session_generate_ms_max"],
        stats["student_stateful_session_fallback_reason"],
```

- [ ] **Step 12: Run the focused TGSOPD unit tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py tests/algorithms/tgsopd/test_zmq_draft_channel.py -v
```

Expected:

```text
passed
```

- [ ] **Step 13: Commit Task 4**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_channel.py
git commit -m "feat(tgsopd): use stateful session for student draft"
```

---

## Task 5: End-to-end smoke and benchmark guardrails

**Files:**

- Modify only if tests reveal a bug:
  - `relax/algorithms/tgsopd/stateful_session.py`
  - `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - `examples/tgsopd/*.sh`

- [ ] **Step 1: Run formatting/static checks**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
ruff check relax/algorithms/tgsopd tests/algorithms/tgsopd
ruff format --check relax/algorithms/tgsopd tests/algorithms/tgsopd
git diff --check
```

Expected:

```text
All checks passed!
```

If `ruff` is unavailable in the current environment, run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python3 -m py_compile \
  relax/algorithms/tgsopd/stateful_session.py \
  relax/algorithms/tgsopd/arguments.py \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py
git diff --check
```

Expected: no output from `git diff --check` and no `py_compile` exception.

- [ ] **Step 2: Run all TGSOPD unit tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
pytest tests/algorithms/tgsopd -v
```

Expected:

```text
passed
```

- [ ] **Step 3: Start a SGLang stateful worker for local endpoint validation**

Use the SGLang experimental repo with the Phase 1 endpoints:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/SGLang-tgsopd-stateful
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python python3 -m sglang.launch_server \
  --model-path /workspace/Qwen3-1.7B-Base \
  --host 127.0.0.1 --port 30110 \
  --attention-backend triton \
  --disable-cuda-graph --mem-fraction-static 0.65
```

Expected server log:

```text
Uvicorn running on http://127.0.0.1:30110
The server is fired up and ready to roll!
```

- [ ] **Step 4: Manually validate Relax helper against live endpoint**

In another shell:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
PYTHONPATH=. python3 - <<'PY'
import asyncio
from relax.algorithms.tgsopd.stateful_session import (
    close_tgsopd_stateful_session,
    create_tgsopd_stateful_session,
    generate_tgsopd_stateful_session,
    probe_tgsopd_stateful_session,
)
from relax.utils.http_utils import post

async def main():
    ok, mode, reasons = await probe_tgsopd_stateful_session("http://127.0.0.1:30110", post)
    print("probe", ok, mode, reasons)
    assert ok is True
    client = await create_tgsopd_stateful_session("http://127.0.0.1:30110", post, session_id="relax-smoke")
    print("client", client)
    out = await generate_tgsopd_stateful_session(
        client,
        post,
        prefix_ids=[50, 5927, 220, 16, 10, 220, 17, 30],
        current_draft_len=8,
        sampling_params={"temperature": 0.0, "top_p": 1.0, "top_k": -1},
        headers=None,
    )
    print("output_ids", out.get("output_ids"))
    assert out.get("output_ids")
    assert await close_tgsopd_stateful_session(client, post) is True

asyncio.run(main())
PY
```

Expected:

```text
probe True phase1_fallback_only []
client TgsopdStatefulSessionClient(...)
output_ids [...]
```

- [ ] **Step 5: Run Relax smoke with stateful session disabled to confirm default path unchanged**

Run the normal smoke or benchmark profile without enabling the new flag:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
TGSOPD_RUN_PROFILE=smoke TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=0 bash examples/tgsopd/start_all.sh
```

Expected logs include:

```text
stateful_session=0
student_route=direct_worker
stateful_session_requested=False
stateful_session_enabled=False
```

Training should reach at least step 1. If this is a long-running job, monitor the produced log for `step`, `Traceback`, `Error`, `Exception`, `OOM`.

- [ ] **Step 6: Run Relax smoke with stateful session enabled and SGLang Phase 1 worker**

Use the same profile with the new flag:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
TGSOPD_RUN_PROFILE=smoke TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=1 bash examples/tgsopd/start_all.sh
```

Expected logs include:

```text
stateful_session=1
stateful_session_requested=True
stateful_session_enabled=True
stateful_session_mode=phase1_fallback_only
stateful_generate_chunks=...
stateful_fallback_chunks=0
```

If the SGLang worker does not have the `/tgsopd...` endpoints, expected safe fallback logs are:

```text
stateful_session_requested=True
stateful_session_enabled=False
stateful_fallback_reason=RuntimeError
student_route=direct_worker
```

The job should still proceed via the existing stateless direct-worker `/generate` path.

- [ ] **Step 7: Run benchmark profile only after smoke passes**

Run a short benchmark profile using the current best baseline and then stateful opt-in:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
TGSOPD_RUN_PROFILE=benchmark NUM_ROLLOUT=6 TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=0 bash examples/tgsopd/start_all.sh
TGSOPD_RUN_PROFILE=benchmark NUM_ROLLOUT=6 TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=1 bash examples/tgsopd/start_all.sh
```

Compare:

- `step` duration
- `student_http_ms_per_chunk`
- `student_http_ms_max`
- `stateful_generate_ms_sum / stateful_generate_chunks`
- `stateful_fallback_chunks`
- `router_fallback_chunks`
- `direct_post_errors`

Acceptance for Phase 1 Relax integration:

```text
stateful_fallback_chunks == 0 when endpoint exists
stateful_generate_chunks > 0 when enabled
no training failure
no default disabled-path regression beyond normal benchmark noise
```

Phase 1 may not be faster because the SGLang server still does fallback `/generate`; performance wins are expected in Phase 2 when server/worker state stops full-prefix resend.

- [ ] **Step 8: Record benchmark result in memory if meaningful**

If the smoke/benchmark result changes the TGSOPD state of the world, update memory at:

```text
/hpc_stor01/home/enke.zhang_sx/.claude/projects/-workspace/memory/
```

Use this one-file-per-fact format:

```markdown
---
name: tgsopd-relax-stateful-session-phase1-2026-06-22
description: Relax-side opt-in integration result for SGLang TGSOPD Phase 1 session API.
metadata:
  type: project
---

2026-06-22 Relax-side `TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION=1` result: ...

**Why:** ...
**How to apply:** ...
```

Also add one index line to `MEMORY.md`:

```markdown
- [TGSOPD Relax stateful session Phase 1 2026-06-22](tgsopd-relax-stateful-session-phase1-2026-06-22.md) — opt-in Relax client integration result for SGLang Phase 1 session API.
```

- [ ] **Step 9: Commit verification/docs follow-up if files changed**

If only code/tests were already committed and no docs/memory inside repo changed, skip this commit. If implementation required follow-up fixes, commit them:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add <changed-files>
git commit -m "fix(tgsopd): stabilize stateful session fallback"
```

---

## Self-review

### Spec coverage

- Opt-in only: covered by Task 3 CLI/env flag and default `0` in `smoke_preset.sh`.
- Probe before use: covered by Task 2 wrappers and Task 4 `resolve_student_draft_stateful_session()`.
- `create/generate/reset/close`: covered by Task 2 wrappers and Task 4 loop integration.
- Fallback on errors: covered by Task 4 probe failure and generate failure tests.
- Default stateless direct-worker path unchanged: covered by Task 5 disabled smoke.
- Metrics/logging: covered by Task 4 metrics keys and final logger additions.
- Teacher verification remains in Relax: no coordinator/teacher verifier protocol changes in this plan.
- Phase 1 full-prefix behavior: `build_tgsopd_session_generate_payload()` sends full `prefix_ids` each chunk.

### Placeholder scan

No `TBD`, `TODO`, “similar to”, or undefined helper names remain. Every new helper used in later tasks is defined in Task 1, Task 2, or Task 4.

### Type consistency

- `TgsopdStatefulSessionClient` is consistently used as the session client dataclass.
- `stateful_session` is consistently typed as `TgsopdStatefulSessionClient | None`.
- Metrics keys all use the `student_stateful_session_*` prefix.
- `post_fn(url, payload, headers=None)` matches existing Relax helper usage in `zmq_draft_verify_generate.py`.
