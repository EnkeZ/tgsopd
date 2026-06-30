# TGSOPD Tail-Aware Critical Path Scheduler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Phase 1 Tail-Aware Critical Path Scheduler for Relax/TGSOPD so long `resp2048` rollout tails can reduce chunk count and critical-path latency without changing token acceptance or GRPO group semantics.

**Architecture:** Add an explicitly gated tail-aware scheduler layer on top of the existing ZMQ draft/verify `two_speed` risk scheduler. The layer classifies each response by generated token count, chunk count, recent acceptance, recovery, and risk level, then adjusts only the next draft length cap and one-step prefetch policy; teacher top-K verification remains the only token acceptance authority. Metrics and script plumbing make the behavior observable and opt-in for benchmark/formal train runs.

**Tech Stack:** Python 3.10+, Relax TGSOPD ZMQ draft/verify generation, argparse CLI flags, shell launch scripts, pytest targeted tests, py_compile, bash syntax checks.

## Global Constraints

- Teacher top-K membership remains the only authority for accepting a token.
- Risk, confidence, tail state, prefetch, and route selection may only affect scheduling and latency; they must not accept or reject tokens directly.
- GRPO prompt group semantics remain unchanged: each prompt still contributes `n_samples_per_prompt` completed samples to the training batch.
- No cross-prompt replacement is allowed in Phase 1.
- No partial prompt group enters training in Phase 1.
- No `max_staleness` change is included in Phase 1.
- New behavior must be gated by explicit config/env and observable through stable metrics.
- Default behavior remains disabled until benchmark validation.
- Phase 1 experiments must run with teacher ids-only compact responses enabled: `TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=0`.
- Do not alter TGSOPD accept/recover semantics, sample contents, reward computation, advantage computation, TransferQueue partition rules, or collective order.
- Do not use broad process cleanup such as bare `pkill python`; do not submit `.claude/worktrees/`.
- Validation must not claim ruff passes; use targeted pytest, `py_compile`, `bash -n`, and `git diff --check`.

---

## File Structure

- Modify: `relax/algorithms/tgsopd/arguments.py`
  - Adds additive CLI flags for tail-aware scheduling and thresholds.
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Adds pure tail-state/policy helpers, metrics initialization/formatting/finalization, and integration into the existing adaptive draft + risk scheduler update path.
- Modify: `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
  - Forwards tail-aware env vars to the Relax train CLI only when enabled.
- Modify: `examples/tgsopd/start_all.sh`
  - Exports and prints tail-aware env settings for TGSOPD experiment reproducibility.
- Modify: `examples/tgsopd/smoke_preset.sh`
  - Keeps tail-aware default off and provides profile-safe env defaults where needed.
- Modify: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`
  - Adds unit tests for pure tail-state/policy helpers and metrics formatting.
- Modify: `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`
  - Adds shell script env/CLI plumbing tests.
- Verify existing: `tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py`
  - Confirms ids-only compact request behavior remains intact.

---

### Task 1: Add tail-aware CLI flags and script plumbing

**Files:**
- Modify: `relax/algorithms/tgsopd/arguments.py`
- Modify: `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
- Modify: `examples/tgsopd/start_all.sh`
- Modify: `examples/tgsopd/smoke_preset.sh`
- Test: `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`

**Interfaces:**
- Consumes: existing `args.tgsopd_zmq_draft_risk_scheduler`, `args.tgsopd_zmq_draft_one_step_prefetch`, and shell env forwarding patterns.
- Produces:
  - `args.tgsopd_zmq_draft_tail_aware_scheduler: bool`
  - `args.tgsopd_zmq_draft_tail_watch_chunks: int`
  - `args.tgsopd_zmq_draft_tail_chunks: int`
  - `args.tgsopd_zmq_draft_tail_severe_chunks: int`
  - `args.tgsopd_zmq_draft_tail_small_prefetch: int`
  - `args.tgsopd_zmq_draft_tail_medium_prefetch: int`
  - `args.tgsopd_zmq_draft_tail_fast_draft: int`

- [ ] **Step 1: Add failing script plumbing test for train CLI forwarding**

Add this test near existing risk scheduler env tests in `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`:

```python
def test_zmq_draft_tail_aware_env_is_forwarded_to_train_cli():
    branch = _draft_verify_args_branch(
        {
            "TGSOPD_ZMQ_DRAFT_TAIL_AWARE": "1",
            "TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS": "40",
            "TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS": "60",
            "TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS": "88",
            "TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH": "10",
            "TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH": "28",
            "TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT": "72",
        }
    )

    assert "--tgsopd-zmq-draft-tail-aware-scheduler" in branch
    assert "--tgsopd-zmq-draft-tail-watch-chunks" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS}"' in branch
    assert "--tgsopd-zmq-draft-tail-chunks" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS}"' in branch
    assert "--tgsopd-zmq-draft-tail-severe-chunks" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS}"' in branch
    assert "--tgsopd-zmq-draft-tail-small-prefetch" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH}"' in branch
    assert "--tgsopd-zmq-draft-tail-medium-prefetch" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH}"' in branch
    assert "--tgsopd-zmq-draft-tail-fast-draft" in branch
    assert '"${TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT}"' in branch
```

- [ ] **Step 2: Add failing start_all export/summary test**

Add this test near existing `start_all` env/export tests in `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`:

```python
def test_start_all_exports_and_prints_tail_aware_controls():
    script = START_ALL.read_text()

    assert "TGSOPD_ZMQ_DRAFT_TAIL_AWARE" in script
    assert "tail-aware scheduler" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH" in script
    assert "TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT" in script
    assert "export TGSOPD_ZMQ_DRAFT_TAIL_AWARE" in script
```

- [ ] **Step 3: Run the new tests to verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q \
  tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py::test_zmq_draft_tail_aware_env_is_forwarded_to_train_cli \
  tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py::test_start_all_exports_and_prints_tail_aware_controls
```

Expected: FAIL because the new tail-aware flags and env plumbing do not exist yet.

- [ ] **Step 4: Add CLI flags in `arguments.py`**

In `relax/algorithms/tgsopd/arguments.py`, near existing `--tgsopd-zmq-draft-risk-scheduler` flags, add:

```python
    group.add_argument(
        "--tgsopd-zmq-draft-tail-aware-scheduler",
        action="store_true",
        help="Enable tail-aware scheduling on top of ZMQ draft/verify risk scheduling.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-watch-chunks",
        type=int,
        default=48,
        help="Chunk threshold for tail-aware watch state once enough response tokens are generated.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-chunks",
        type=int,
        default=64,
        help="Chunk threshold for tail-aware tail state once enough response tokens are generated.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-severe-chunks",
        type=int,
        default=80,
        help="Chunk threshold for tail-aware severe state once enough response tokens are generated.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-small-prefetch",
        type=int,
        default=12,
        help="Bounded draft length used for red/recovery tail prefetch.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-medium-prefetch",
        type=int,
        default=32,
        help="Bounded draft length used for yellow/watch tail prefetch.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-tail-fast-draft",
        type=int,
        default=64,
        help="Minimum draft target for good-accept tail responses.",
    )
```

- [ ] **Step 5: Forward env vars in `run-qwen3-1p7B-tgsopd-sglang.sh`**

In the draft-verify args branch near existing risk scheduler forwarding, add:

```bash
if [[ "${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-0}" == "1" ]]; then
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-tail-aware-scheduler)
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-tail-watch-chunks "${TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS:-48}")
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-tail-chunks "${TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS:-64}")
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-tail-severe-chunks "${TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS:-80}")
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-tail-small-prefetch "${TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH:-12}")
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-tail-medium-prefetch "${TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH:-32}")
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-tail-fast-draft "${TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT:-64}")
fi
```

- [ ] **Step 6: Export and print env vars in `start_all.sh`**

Near the TGSOPD summary block, add one low-cardinality summary line:

```bash
echo "  tail-aware scheduler:    ${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-0} watch=${TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS:-48} tail=${TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS:-64} severe=${TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS:-80} small=${TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH:-12} medium=${TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH:-32} fast=${TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT:-64}"
```

Near existing TGSOPD env exports, add:

```bash
export TGSOPD_ZMQ_DRAFT_TAIL_AWARE TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS
export TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH
export TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT
```

- [ ] **Step 7: Keep smoke defaults disabled in `smoke_preset.sh`**

Near existing TGSOPD ZMQ draft defaults, add default-off values:

```bash
export TGSOPD_ZMQ_DRAFT_TAIL_AWARE="${TGSOPD_ZMQ_DRAFT_TAIL_AWARE:-0}"
export TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS="${TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS:-48}"
export TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS="${TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS:-64}"
export TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS="${TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS:-80}"
export TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH="${TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH:-12}"
export TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH="${TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH:-32}"
export TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT="${TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT:-64}"
```

- [ ] **Step 8: Run Task 1 tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q \
  tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py::test_zmq_draft_tail_aware_env_is_forwarded_to_train_cli \
  tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py::test_start_all_exports_and_prints_tail_aware_controls
python -m py_compile relax/algorithms/tgsopd/arguments.py
bash -n examples/tgsopd/start_all.sh
bash -n examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
bash -n examples/tgsopd/smoke_preset.sh
git diff --check
```

Expected: all commands pass.

- [ ] **Step 9: Commit Task 1**

```bash
git add \
  relax/algorithms/tgsopd/arguments.py \
  examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh \
  examples/tgsopd/start_all.sh \
  examples/tgsopd/smoke_preset.sh \
  tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py
git commit -m "feat(tgsopd): add tail-aware scheduler plumbing" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: Add pure tail-state detector and policy helper

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

**Interfaces:**
- Consumes:
  - `args.tgsopd_zmq_draft_tail_aware_scheduler`
  - threshold fields from Task 1
  - existing risk decision dict returned by `resolve_two_speed_scheduler_decision(...)`
- Produces:
  - `classify_tail_state(...) -> dict[str, Any]`
  - `resolve_tail_aware_scheduler_decision(...) -> dict[str, Any]`

- [ ] **Step 1: Add failing detector threshold tests**

Add imports if missing in `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`:

```python
from types import SimpleNamespace
```

Add these tests near existing pure helper tests:

```python
def _tail_args(**overrides):
    values = {
        "tgsopd_zmq_draft_tail_aware_scheduler": True,
        "tgsopd_zmq_draft_tail_watch_chunks": 48,
        "tgsopd_zmq_draft_tail_chunks": 64,
        "tgsopd_zmq_draft_tail_severe_chunks": 80,
        "tgsopd_zmq_draft_tail_small_prefetch": 12,
        "tgsopd_zmq_draft_tail_medium_prefetch": 32,
        "tgsopd_zmq_draft_tail_fast_draft": 64,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_classify_tail_state_thresholds():
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=900, chunks=80)["tail_level"] == "none"
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=1024, chunks=48)["tail_level"] == "watch"
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=1024, chunks=64)["tail_level"] == "tail"
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=1536, chunks=80)["tail_level"] == "severe"
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=1200, chunks=96)["tail_level"] == "severe"


def test_classify_tail_state_disabled_is_none():
    state = tgsopd_gen.classify_tail_state(
        _tail_args(tgsopd_zmq_draft_tail_aware_scheduler=False), generated_tokens=2048, chunks=120
    )

    assert state["tail_aware_enabled"] is False
    assert state["tail_level"] == "none"
    assert state["tail_reason"] == "disabled"
```

Use the module alias already used in this test file for `zmq_draft_verify_generate.py`; if no alias exists, add:

```python
from relax.algorithms.tgsopd import zmq_draft_verify_generate as tgsopd_gen
```

- [ ] **Step 2: Add failing policy tests**

Add:

```python
def test_tail_aware_good_accept_boosts_draft_cap_and_allows_prefetch():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(),
        tail_state={"tail_aware_enabled": True, "tail_level": "tail", "tail_reason": "chunks_tail"},
        risk_decision={"risk_level": "green", "prefetch_allowed": True, "draft_cap": None},
        next_draft_len=32,
        recent_accept_ratio=0.95,
        recent_recovery_chunks=0,
    )

    assert decision["tail_policy"] == "good_accept_fast"
    assert decision["draft_len"] == 64
    assert decision["prefetch_allowed"] is True
    assert decision["tail_draft_len_boosted"] is True


def test_tail_aware_red_tail_uses_small_prefetch_cap():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(),
        tail_state={"tail_aware_enabled": True, "tail_level": "tail", "tail_reason": "chunks_tail"},
        risk_decision={"risk_level": "red", "prefetch_allowed": False, "draft_cap": 8},
        next_draft_len=48,
        recent_accept_ratio=0.50,
        recent_recovery_chunks=2,
    )

    assert decision["tail_policy"] == "red_small_prefetch"
    assert decision["draft_len"] == 12
    assert decision["prefetch_allowed"] is True
    assert decision["tail_small_prefetch"] is True


def test_tail_aware_watch_yellow_uses_medium_prefetch_cap():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(),
        tail_state={"tail_aware_enabled": True, "tail_level": "watch", "tail_reason": "chunks_watch"},
        risk_decision={"risk_level": "yellow", "prefetch_allowed": True, "draft_cap": 24},
        next_draft_len=48,
        recent_accept_ratio=0.75,
        recent_recovery_chunks=0,
    )

    assert decision["tail_policy"] == "yellow_medium_prefetch"
    assert decision["draft_len"] == 32
    assert decision["prefetch_allowed"] is True
    assert decision["tail_medium_prefetch"] is True


def test_tail_aware_disabled_preserves_existing_decision():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(tgsopd_zmq_draft_tail_aware_scheduler=False),
        tail_state={"tail_aware_enabled": False, "tail_level": "none", "tail_reason": "disabled"},
        risk_decision={"risk_level": "red", "prefetch_allowed": False, "draft_cap": 8},
        next_draft_len=24,
        recent_accept_ratio=0.25,
        recent_recovery_chunks=4,
    )

    assert decision["tail_policy"] == "disabled"
    assert decision["draft_len"] == 24
    assert decision["prefetch_allowed"] is False
    assert decision["tail_draft_len_boosted"] is False
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_classify_tail_state_thresholds \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_classify_tail_state_disabled_is_none \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_good_accept_boosts_draft_cap_and_allows_prefetch \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_red_tail_uses_small_prefetch_cap \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_watch_yellow_uses_medium_prefetch_cap \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_disabled_preserves_existing_decision
```

Expected: FAIL because helpers do not exist yet.

- [ ] **Step 4: Implement `classify_tail_state`**

In `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`, near existing risk helper functions, add:

```python
def classify_tail_state(args: Any, generated_tokens: int, chunks: int) -> dict[str, Any]:
    enabled = bool(getattr(args, "tgsopd_zmq_draft_tail_aware_scheduler", False))
    if not enabled:
        return {
            "tail_aware_enabled": False,
            "tail_level": "none",
            "tail_reason": "disabled",
            "tail_chunks": int(chunks),
            "tail_generated_tokens": int(generated_tokens),
        }

    watch_chunks = int(getattr(args, "tgsopd_zmq_draft_tail_watch_chunks", 48))
    tail_chunks = int(getattr(args, "tgsopd_zmq_draft_tail_chunks", 64))
    severe_chunks = int(getattr(args, "tgsopd_zmq_draft_tail_severe_chunks", 80))
    generated_tokens = int(generated_tokens)
    chunks = int(chunks)

    if chunks >= 96:
        level = "severe"
        reason = "chunks_severe_absolute"
    elif generated_tokens >= 1536 and chunks >= severe_chunks:
        level = "severe"
        reason = "chunks_severe"
    elif generated_tokens >= 1024 and chunks >= tail_chunks:
        level = "tail"
        reason = "chunks_tail"
    elif generated_tokens >= 1024 and chunks >= watch_chunks:
        level = "watch"
        reason = "chunks_watch"
    else:
        level = "none"
        reason = "below_threshold"

    return {
        "tail_aware_enabled": True,
        "tail_level": level,
        "tail_reason": reason,
        "tail_chunks": chunks,
        "tail_generated_tokens": generated_tokens,
    }
```

- [ ] **Step 5: Implement `resolve_tail_aware_scheduler_decision`**

Add:

```python
def resolve_tail_aware_scheduler_decision(
    args: Any,
    tail_state: dict[str, Any],
    risk_decision: dict[str, Any] | None,
    next_draft_len: int,
    recent_accept_ratio: float,
    recent_recovery_chunks: int,
) -> dict[str, Any]:
    risk_decision = risk_decision or {}
    risk_level = str(risk_decision.get("risk_level") or "green")
    prefetch_allowed = bool(risk_decision.get("prefetch_allowed", True))
    enabled = bool(tail_state.get("tail_aware_enabled"))
    tail_level = str(tail_state.get("tail_level") or "none")
    result = {
        "tail_policy": "disabled" if not enabled else "none",
        "tail_level": tail_level,
        "tail_reason": str(tail_state.get("tail_reason") or "none"),
        "risk_level": risk_level,
        "draft_len": int(next_draft_len),
        "prefetch_allowed": prefetch_allowed,
        "tail_draft_len_boosted": False,
        "tail_small_prefetch": False,
        "tail_medium_prefetch": False,
        "tail_fast_prefetch": False,
        "tail_recovery_limited": False,
        "tail_good_accept": False,
    }
    if not enabled or tail_level == "none":
        return result

    small_prefetch = int(getattr(args, "tgsopd_zmq_draft_tail_small_prefetch", 12))
    medium_prefetch = int(getattr(args, "tgsopd_zmq_draft_tail_medium_prefetch", 32))
    fast_draft = int(getattr(args, "tgsopd_zmq_draft_tail_fast_draft", 64))
    recent_accept_ratio = float(recent_accept_ratio or 0.0)
    recent_recovery_chunks = int(recent_recovery_chunks or 0)

    if tail_level in ("tail", "severe") and risk_level != "red" and recent_accept_ratio >= 0.90 and recent_recovery_chunks <= 0:
        boosted_len = max(int(next_draft_len), fast_draft)
        result.update(
            {
                "tail_policy": "good_accept_fast",
                "draft_len": boosted_len,
                "prefetch_allowed": True,
                "tail_draft_len_boosted": boosted_len > int(next_draft_len),
                "tail_fast_prefetch": True,
                "tail_good_accept": True,
            }
        )
        return result

    if risk_level == "red" or recent_recovery_chunks > 0:
        result.update(
            {
                "tail_policy": "red_small_prefetch",
                "draft_len": min(int(next_draft_len), small_prefetch),
                "prefetch_allowed": True,
                "tail_small_prefetch": True,
                "tail_recovery_limited": True,
            }
        )
        return result

    if risk_level == "yellow" or tail_level == "watch":
        result.update(
            {
                "tail_policy": "yellow_medium_prefetch",
                "draft_len": min(int(next_draft_len), medium_prefetch),
                "prefetch_allowed": True,
                "tail_medium_prefetch": True,
            }
        )
        return result

    result.update(
        {
            "tail_policy": "tail_fast_prefetch",
            "prefetch_allowed": True,
            "tail_fast_prefetch": True,
        }
    )
    return result
```

If the file does not currently import `Any`, add `Any` to the existing typing import rather than creating a duplicate import.

- [ ] **Step 6: Run Task 2 tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_classify_tail_state_thresholds \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_classify_tail_state_disabled_is_none \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_good_accept_boosts_draft_cap_and_allows_prefetch \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_red_tail_uses_small_prefetch_cap \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_watch_yellow_uses_medium_prefetch_cap \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_disabled_preserves_existing_decision
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
git diff --check
```

Expected: all commands pass.

- [ ] **Step 7: Commit Task 2**

```bash
git add \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py
git commit -m "feat(tgsopd): add tail-aware scheduler helpers" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Add tail-aware metrics initialization and formatting

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

**Interfaces:**
- Consumes: helper output from Task 2.
- Produces stable stats keys:
  - `tail_aware_enabled`
  - `tail_level_last`
  - `tail_policy_last`
  - `tail_watch_chunks`
  - `tail_tail_chunks`
  - `tail_severe_chunks`
  - `tail_good_accept_chunks`
  - `tail_recovery_limited_chunks`
  - `tail_draft_len_boosted_chunks`
  - `tail_small_prefetch_chunks`
  - `tail_medium_prefetch_chunks`
  - `tail_fast_prefetch_chunks`
  - `tail_prefetch_submitted_chunks`
  - `tail_prefetch_adopted_chunks`
  - `tail_prefetch_discarded_chunks`
  - `tail_prefetch_cancelled_chunks`
  - `tail_red_small_prefetch_chunks`
  - `tail_yellow_medium_prefetch_chunks`

- [ ] **Step 1: Add failing metrics formatting test**

Extend `test_format_tgsopd_attribution_log_fields_includes_compact_phase0_fields` or add a new adjacent test:

```python
def test_format_tgsopd_attribution_log_fields_includes_tail_aware_fields():
    stats = tgsopd_gen.init_zmq_draft_stats(draft_len=32)
    stats.update(
        {
            "tail_aware_enabled": 1,
            "tail_level_last": "tail",
            "tail_policy_last": "good_accept_fast",
            "tail_watch_chunks": 2,
            "tail_tail_chunks": 3,
            "tail_severe_chunks": 1,
            "tail_good_accept_chunks": 4,
            "tail_recovery_limited_chunks": 5,
            "tail_draft_len_boosted_chunks": 6,
            "tail_small_prefetch_chunks": 7,
            "tail_medium_prefetch_chunks": 8,
            "tail_fast_prefetch_chunks": 9,
            "tail_prefetch_submitted_chunks": 10,
            "tail_prefetch_adopted_chunks": 11,
            "tail_prefetch_discarded_chunks": 12,
            "tail_prefetch_cancelled_chunks": 13,
            "tail_red_small_prefetch_chunks": 14,
            "tail_yellow_medium_prefetch_chunks": 15,
        }
    )

    fields = tgsopd_gen.format_tgsopd_attribution_log_fields(stats)

    assert "tail_aware_enabled=1" in fields
    assert "tail_level=tail" in fields
    assert "tail_policy=good_accept_fast" in fields
    assert "tail_tail_chunks=3" in fields
    assert "tail_severe_chunks=1" in fields
    assert "tail_draft_len_boosted_chunks=6" in fields
    assert "tail_red_small_prefetch_chunks=14" in fields
```

- [ ] **Step 2: Add failing stat update helper test**

Add:

```python
def test_update_tail_aware_scheduler_stats_counts_levels_and_policies():
    stats = tgsopd_gen.init_zmq_draft_stats(draft_len=32)
    decision = {
        "tail_level": "tail",
        "tail_policy": "red_small_prefetch",
        "tail_draft_len_boosted": False,
        "tail_small_prefetch": True,
        "tail_medium_prefetch": False,
        "tail_fast_prefetch": False,
        "tail_recovery_limited": True,
        "tail_good_accept": False,
    }

    tgsopd_gen.update_tail_aware_scheduler_stats(stats, decision)

    assert stats["tail_aware_enabled"] == 1
    assert stats["tail_level_last"] == "tail"
    assert stats["tail_policy_last"] == "red_small_prefetch"
    assert stats["tail_tail_chunks"] == 1
    assert stats["tail_small_prefetch_chunks"] == 1
    assert stats["tail_red_small_prefetch_chunks"] == 1
    assert stats["tail_recovery_limited_chunks"] == 1
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_format_tgsopd_attribution_log_fields_includes_tail_aware_fields \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_update_tail_aware_scheduler_stats_counts_levels_and_policies
```

Expected: FAIL because metrics keys/helper are not wired yet.

- [ ] **Step 4: Initialize stats**

In `init_risk_scheduler_stats(...)` or `init_zmq_draft_stats(...)`, add defaults. If the file currently groups risk stats in `init_risk_scheduler_stats`, keep tail-aware metrics nearby:

```python
            "tail_aware_enabled": 0,
            "tail_level_last": "none",
            "tail_policy_last": "none",
            "tail_watch_chunks": 0,
            "tail_tail_chunks": 0,
            "tail_severe_chunks": 0,
            "tail_good_accept_chunks": 0,
            "tail_recovery_limited_chunks": 0,
            "tail_draft_len_boosted_chunks": 0,
            "tail_small_prefetch_chunks": 0,
            "tail_medium_prefetch_chunks": 0,
            "tail_fast_prefetch_chunks": 0,
            "tail_prefetch_submitted_chunks": 0,
            "tail_prefetch_adopted_chunks": 0,
            "tail_prefetch_discarded_chunks": 0,
            "tail_prefetch_cancelled_chunks": 0,
            "tail_red_small_prefetch_chunks": 0,
            "tail_yellow_medium_prefetch_chunks": 0,
```

Ensure these keys are present in the `stats` dict returned by `init_zmq_draft_stats(...)`. If `init_zmq_draft_stats(...)` currently merges `init_risk_scheduler_stats(...)` later in generation rather than at initialization, update the generation setup to merge tail-aware defaults before tests rely on `init_zmq_draft_stats(...)`.

- [ ] **Step 5: Implement stats update helper**

Near existing `update_risk_scheduler_stats(...)`, add:

```python
def update_tail_aware_scheduler_stats(stats: dict[str, Any], decision: dict[str, Any]) -> None:
    if not decision:
        return
    stats["tail_aware_enabled"] = 1
    tail_level = str(decision.get("tail_level") or "none")
    tail_policy = str(decision.get("tail_policy") or "none")
    stats["tail_level_last"] = tail_level
    stats["tail_policy_last"] = tail_policy
    if tail_level == "watch":
        stats["tail_watch_chunks"] = int(stats.get("tail_watch_chunks", 0)) + 1
    elif tail_level == "tail":
        stats["tail_tail_chunks"] = int(stats.get("tail_tail_chunks", 0)) + 1
    elif tail_level == "severe":
        stats["tail_severe_chunks"] = int(stats.get("tail_severe_chunks", 0)) + 1
    if decision.get("tail_good_accept"):
        stats["tail_good_accept_chunks"] = int(stats.get("tail_good_accept_chunks", 0)) + 1
    if decision.get("tail_recovery_limited"):
        stats["tail_recovery_limited_chunks"] = int(stats.get("tail_recovery_limited_chunks", 0)) + 1
    if decision.get("tail_draft_len_boosted"):
        stats["tail_draft_len_boosted_chunks"] = int(stats.get("tail_draft_len_boosted_chunks", 0)) + 1
    if decision.get("tail_small_prefetch"):
        stats["tail_small_prefetch_chunks"] = int(stats.get("tail_small_prefetch_chunks", 0)) + 1
    if decision.get("tail_medium_prefetch"):
        stats["tail_medium_prefetch_chunks"] = int(stats.get("tail_medium_prefetch_chunks", 0)) + 1
    if decision.get("tail_fast_prefetch"):
        stats["tail_fast_prefetch_chunks"] = int(stats.get("tail_fast_prefetch_chunks", 0)) + 1
    if tail_policy == "red_small_prefetch":
        stats["tail_red_small_prefetch_chunks"] = int(stats.get("tail_red_small_prefetch_chunks", 0)) + 1
    if tail_policy == "yellow_medium_prefetch":
        stats["tail_yellow_medium_prefetch_chunks"] = int(stats.get("tail_yellow_medium_prefetch_chunks", 0)) + 1
```

- [ ] **Step 6: Extend log formatting**

In `format_tgsopd_attribution_log_fields(stats)`, add tail-aware int fields to the low-cardinality int field list:

```python
        "tail_aware_enabled",
        "tail_watch_chunks",
        "tail_tail_chunks",
        "tail_severe_chunks",
        "tail_good_accept_chunks",
        "tail_recovery_limited_chunks",
        "tail_draft_len_boosted_chunks",
        "tail_small_prefetch_chunks",
        "tail_medium_prefetch_chunks",
        "tail_fast_prefetch_chunks",
        "tail_prefetch_submitted_chunks",
        "tail_prefetch_adopted_chunks",
        "tail_prefetch_discarded_chunks",
        "tail_prefetch_cancelled_chunks",
        "tail_red_small_prefetch_chunks",
        "tail_yellow_medium_prefetch_chunks",
```

Add string formatting for:

```python
    if stats.get("tail_level_last"):
        fields.append(f"tail_level={stats.get('tail_level_last')}")
    if stats.get("tail_policy_last"):
        fields.append(f"tail_policy={stats.get('tail_policy_last')}")
```

- [ ] **Step 7: Run Task 3 tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_format_tgsopd_attribution_log_fields_includes_tail_aware_fields \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_update_tail_aware_scheduler_stats_counts_levels_and_policies
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
git diff --check
```

Expected: all commands pass.

- [ ] **Step 8: Commit Task 3**

```bash
git add \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py
git commit -m "feat(tgsopd): report tail-aware scheduler metrics" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Integrate tail-aware policy into the ZMQ draft/verify generation loop

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

**Interfaces:**
- Consumes:
  - `classify_tail_state(...)`
  - `resolve_tail_aware_scheduler_decision(...)`
  - `update_tail_aware_scheduler_stats(...)`
  - existing `risk_scheduler_decision`
  - existing `active_samples_at_chunk_start = read_tgsopd_active_samples(sample)`
- Produces:
  - Tail-aware changes to `next_adaptive_draft_len` only after existing adaptive/risk logic.
  - Tail-aware prefetch permission for future chunk only; it does not alter token verification or recovery.
  - Updated tail-aware metrics in final TGSOPD summary.

- [ ] **Step 1: Add disabled-path regression test**

Add a focused helper-level test that proves disabled policy does not change the existing risk decision. Use existing pure helpers, not a full generation integration test:

```python
def test_tail_aware_disabled_keeps_risk_prefetch_blocked():
    tail_state = tgsopd_gen.classify_tail_state(
        _tail_args(tgsopd_zmq_draft_tail_aware_scheduler=False), generated_tokens=2048, chunks=120
    )
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(tgsopd_zmq_draft_tail_aware_scheduler=False),
        tail_state=tail_state,
        risk_decision={"risk_level": "red", "prefetch_allowed": False, "draft_cap": 8},
        next_draft_len=8,
        recent_accept_ratio=0.0,
        recent_recovery_chunks=1,
    )

    assert decision["draft_len"] == 8
    assert decision["prefetch_allowed"] is False
    assert decision["tail_policy"] == "disabled"
```

- [ ] **Step 2: Add enabled-path cap invariant test**

Add:

```python
def test_tail_aware_policy_never_exceeds_fast_draft_for_good_accept_tail():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(tgsopd_zmq_draft_tail_fast_draft=64),
        tail_state={"tail_aware_enabled": True, "tail_level": "severe", "tail_reason": "chunks_severe"},
        risk_decision={"risk_level": "green", "prefetch_allowed": True, "draft_cap": None},
        next_draft_len=96,
        recent_accept_ratio=0.95,
        recent_recovery_chunks=0,
    )

    assert decision["draft_len"] == 96
    assert decision["tail_fast_prefetch"] is True
```

This protects the policy from reducing already-larger adaptive draft lengths in good-accept tail state.

- [ ] **Step 3: Run tests to verify current helper behavior**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_disabled_keeps_risk_prefetch_blocked \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_tail_aware_policy_never_exceeds_fast_draft_for_good_accept_tail
```

Expected: PASS if Tasks 2-3 helpers are correct; if FAIL, fix helper behavior before loop integration.

- [ ] **Step 4: Initialize previous-chunk tail policy state in generation**

In `generate_zmq_draft_verify_tgsopd(...)`, where current prefetch/risk state variables are initialized near `prefetch_task`, add:

```python
    tail_prefetch_allowed = True
    tail_scheduler_decision: dict[str, Any] | None = None
```

If the function scope already uses Python versions or style that avoid explicit variable annotations inside function, match existing style.

- [ ] **Step 5: Apply tail-aware gate to one-step prefetch submission**

In the prefetch submission block after `should_submit_gated_one_step_prefetch(...)` returns true and before creating the prefetch task, add a guard:

```python
            if not tail_prefetch_allowed:
                stats["tail_prefetch_cancelled_chunks"] = int(stats.get("tail_prefetch_cancelled_chunks", 0)) + 1
            else:
                # existing prefetch submit code
```

Keep the existing normal prefetch behavior exactly the same when tail-aware is disabled. If the current block is simpler to preserve by adding `and tail_prefetch_allowed` to the condition, increment `tail_prefetch_cancelled_chunks` only when tail-aware is enabled and would otherwise submit.

When a prefetch task is submitted while the current `tail_scheduler_decision` has a non-`none`/non-`disabled` policy, increment:

```python
stats["tail_prefetch_submitted_chunks"] = int(stats.get("tail_prefetch_submitted_chunks", 0)) + 1
```

- [ ] **Step 6: Count prefetch adoption/discard/cancel under tail-aware policy**

In existing prefetch adoption path, when `tail_scheduler_decision` is active:

```python
stats["tail_prefetch_adopted_chunks"] = int(stats.get("tail_prefetch_adopted_chunks", 0)) + 1
```

In existing prefetch discard/cap-invariant path, when the discard is due to tail-aware cap or active tail policy:

```python
stats["tail_prefetch_discarded_chunks"] = int(stats.get("tail_prefetch_discarded_chunks", 0)) + 1
```

In existing cancellation paths for recovery/risk/final cleanup, increment `tail_prefetch_cancelled_chunks` only if an active tail policy submitted or controlled that prefetch. Do not double-count a single prefetch as both discarded and cancelled.

- [ ] **Step 7: Compute tail state after adaptive and risk decision**

In the main loop after existing adaptive update and existing risk scheduler decision for `next_adaptive_draft_len`, add:

```python
            tail_state = classify_tail_state(
                args,
                generated_tokens=len(generated),
                chunks=int(stats.get("chunks", 0)),
            )
            tail_scheduler_decision = resolve_tail_aware_scheduler_decision(
                args=args,
                tail_state=tail_state,
                risk_decision=risk_scheduler_decision,
                next_draft_len=next_adaptive_draft_len,
                recent_accept_ratio=accept_ratio,
                recent_recovery_chunks=1 if recovered else 0,
            )
            if tail_scheduler_decision.get("tail_policy") not in ("disabled", "none"):
                next_adaptive_draft_len = int(tail_scheduler_decision["draft_len"])
                tail_prefetch_allowed = bool(tail_scheduler_decision.get("prefetch_allowed", True))
                update_tail_aware_scheduler_stats(stats, tail_scheduler_decision)
            else:
                tail_prefetch_allowed = bool(risk_scheduler_decision.get("prefetch_allowed", True)) if risk_scheduler_decision else True
```

Use the actual local names in `generate_zmq_draft_verify_tgsopd(...)` for generated token list, recovered flag, accept ratio, and risk decision. If `accept_ratio` is only scoped inside a smaller block, compute a safe `recent_accept_ratio` before this snippet using the same value currently passed to `estimate_draft_risk(...)`.

- [ ] **Step 8: Preserve prefetch cap invariant**

After tail-aware modifies `next_adaptive_draft_len`, reuse the existing invariant pattern that discards or cancels prefetched draft when `prefetch_draft_len > next_adaptive_draft_len`. Do not allow a prefetched longer draft to bypass tail red/yellow caps.

If existing invariant code only runs inside risk scheduler block, move it to run after both risk and tail-aware adjustments.

- [ ] **Step 9: Run focused tests and py_compile**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
git diff --check
```

Expected: all commands pass.

- [ ] **Step 10: Commit Task 4**

```bash
git add \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py
git commit -m "feat(tgsopd): apply tail-aware draft scheduling" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Add direct-worker route reuse metrics audit

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

**Interfaces:**
- Consumes existing student direct-worker routing/discovery metrics in `zmq_draft_verify_generate.py`.
- Produces stable metrics:
  - `student_direct_worker_route_reused_chunks`
  - `student_direct_worker_route_discovery_chunks`
  - `student_direct_worker_route_changed_chunks`
  - `student_direct_worker_route_fallback_chunks`

- [ ] **Step 1: Inspect existing direct-worker variables before editing**

Read the sections in `relax/algorithms/tgsopd/zmq_draft_verify_generate.py` that update:

- `student_direct_worker_discovery_ms_sum`
- direct worker URL/worker id route variables
- fallback/router path variables

Do not introduce a new cache if existing code already reuses per-response route. Prefer counting existing behavior.

- [ ] **Step 2: Add failing metrics formatting test**

Add:

```python
def test_format_tgsopd_attribution_log_fields_includes_direct_worker_route_metrics():
    stats = tgsopd_gen.init_zmq_draft_stats(draft_len=32)
    stats.update(
        {
            "student_direct_worker_route_reused_chunks": 4,
            "student_direct_worker_route_discovery_chunks": 3,
            "student_direct_worker_route_changed_chunks": 2,
            "student_direct_worker_route_fallback_chunks": 1,
        }
    )

    fields = tgsopd_gen.format_tgsopd_attribution_log_fields(stats)

    assert "student_direct_worker_route_reused_chunks=4" in fields
    assert "student_direct_worker_route_discovery_chunks=3" in fields
    assert "student_direct_worker_route_changed_chunks=2" in fields
    assert "student_direct_worker_route_fallback_chunks=1" in fields
```

- [ ] **Step 3: Run test to verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_format_tgsopd_attribution_log_fields_includes_direct_worker_route_metrics
```

Expected: FAIL because route metrics are not formatted yet.

- [ ] **Step 4: Initialize and format route metrics**

Add defaults to stats initialization:

```python
            "student_direct_worker_route_reused_chunks": 0,
            "student_direct_worker_route_discovery_chunks": 0,
            "student_direct_worker_route_changed_chunks": 0,
            "student_direct_worker_route_fallback_chunks": 0,
```

Add these names to the int field list in `format_tgsopd_attribution_log_fields(...)`.

- [ ] **Step 5: Count route reuse/discovery/change/fallback**

At the direct-worker route selection point:

- Increment `student_direct_worker_route_discovery_chunks` when a chunk performs route discovery.
- Increment `student_direct_worker_route_reused_chunks` when the chunk reuses a previously resolved direct-worker route for the same response/session.
- Increment `student_direct_worker_route_changed_chunks` when the resolved direct-worker identity/URL differs from the previous direct route for the same response/session.
- Increment `student_direct_worker_route_fallback_chunks` when the code falls back to router/HTTP non-direct path.

Keep the route cache local to one response/session. Do not cache across prompts or responses in Phase 1.

- [ ] **Step 6: Run route metrics tests and syntax checks**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_format_tgsopd_attribution_log_fields_includes_direct_worker_route_metrics
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
git diff --check
```

Expected: all commands pass.

- [ ] **Step 7: Commit Task 5**

```bash
git add \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py
git commit -m "feat(tgsopd): report direct-worker route reuse" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: Verify ids-only compact path remains enabled for tail-aware experiments

**Files:**
- Modify: `tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py`
- Modify: `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py` if script defaults need explicit test coverage
- Verify: `relax/algorithms/tgsopd/zmq_draft_teacher_verify.py`

**Interfaces:**
- Consumes existing `build_teacher_replay_payload(...)`, `build_teacher_session_replay_payload(...)`, and ids-only metrics.
- Produces validation that tail-aware experiment commands can set `TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=0` and that payloads still request compact token-id-only top-logprobs.

- [ ] **Step 1: Re-run existing ids-only compact tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q \
  tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py \
  tests/algorithms/tgsopd/test_zmq_draft_channel.py::test_build_teacher_replay_payload_sets_ids_only_in_sampling_params
```

Expected: pass. If the exact test name differs, run `python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k ids_only`.

- [ ] **Step 2: Add script test that benchmark env can force ids-only on**

If no current script test asserts ids-only env behavior, add:

```python
def test_tail_aware_benchmark_can_enable_teacher_ids_only():
    branch = _draft_verify_args_branch(
        {
            "TGSOPD_ZMQ_DRAFT_TAIL_AWARE": "1",
            "TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY": "0",
        }
    )

    assert "TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY" in RUN_SCRIPT.read_text()
    assert "--tgsopd-zmq-draft-tail-aware-scheduler" in branch
```

If `RUN_SCRIPT` helper name differs, use the existing constant for `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`.

- [ ] **Step 3: Run Task 6 tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py
python -m pytest -q tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -k "tail_aware or ids_only"
python -m py_compile relax/algorithms/tgsopd/zmq_draft_teacher_verify.py
git diff --check
```

Expected: all commands pass.

- [ ] **Step 4: Commit Task 6 if files changed**

If no files changed, do not create an empty commit. If tests were added, commit:

```bash
git add tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py
git commit -m "test(tgsopd): guard tail-aware ids-only experiments" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: Run targeted verification suite

**Files:**
- Verify only; no code changes expected.

**Interfaces:**
- Consumes all previous tasks.
- Produces local proof that the new tail-aware scheduler is syntactically valid, unit-covered, and script-plumbed.

- [ ] **Step 1: Run targeted pytest files**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py
python -m pytest -q tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py
```

Expected: all targeted tests pass. If any test fails, inspect the failure, root-cause it, and apply the smallest fix before continuing.

- [ ] **Step 2: Run syntax checks**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m py_compile \
  relax/algorithms/tgsopd/arguments.py \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py \
  relax/algorithms/tgsopd/zmq_draft_teacher_verify.py
bash -n examples/tgsopd/start_all.sh
bash -n examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
bash -n examples/tgsopd/smoke_preset.sh
git diff --check
```

Expected: all commands pass.

- [ ] **Step 3: Inspect git status**

Run:

```bash
git status --short
```

Expected: no uncommitted tracked changes. Untracked `.claude/worktrees/` may remain and must not be committed.

---

### Task 8: Run short benchmark and formal train validation

**Files:**
- Verify runtime behavior; no code changes expected unless systematic debugging finds a root cause.

**Interfaces:**
- Consumes all committed implementation tasks.
- Produces benchmark/formal train evidence for tail-aware scheduler safety and speed.

- [ ] **Step 1: Run ids-only disabled-tail baseline benchmark**

Run a short benchmark with ids-only enabled and tail-aware disabled:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
TGSOPD_RUN_PROFILE=benchmark \
TGSOPD_LOG_NAME_TAG=benchmark-resp2048-two_speed-ids-only-baseline \
NUM_GPUS=4 \
STUDENT_GPUS=2 \
ACTOR_GPUS=1 \
ROLLOUT_GPUS=2 \
TEACHER_GPU_ID=3 \
NUM_ROLLOUT=8 \
MAX_RESP_LENGTH=256 \
SKIP_ALL_EVAL=1 \
SKIP_EVAL_BEFORE_TRAIN=1 \
USE_SWANLAB=0 \
TGSOPD_STUDENT_SGLANG_ENABLE_METRICS=1 \
TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=0 \
TGSOPD_ZMQ_DRAFT_TAIL_AWARE=0 \
bash examples/tgsopd/start_all.sh
```

Expected:

- `generated > 0`.
- `teacher_ids_only_requested > 0`.
- `teacher_ids_only_field_present > 0`.
- `teacher_ids_only_missed = 0`.
- No `Traceback`, `Rollout failed`, `OPD teacher fetch failed`, `generated=0`, or real OOM.

- [ ] **Step 2: Run tail-aware benchmark**

Run the same short benchmark with tail-aware enabled:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
TGSOPD_RUN_PROFILE=benchmark \
TGSOPD_LOG_NAME_TAG=benchmark-resp2048-two_speed-tail-aware \
NUM_GPUS=4 \
STUDENT_GPUS=2 \
ACTOR_GPUS=1 \
ROLLOUT_GPUS=2 \
TEACHER_GPU_ID=3 \
NUM_ROLLOUT=8 \
MAX_RESP_LENGTH=256 \
SKIP_ALL_EVAL=1 \
SKIP_EVAL_BEFORE_TRAIN=1 \
USE_SWANLAB=0 \
TGSOPD_STUDENT_SGLANG_ENABLE_METRICS=1 \
TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=0 \
TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 \
TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS=48 \
TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS=64 \
TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS=80 \
TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH=12 \
TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH=32 \
TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT=64 \
bash examples/tgsopd/start_all.sh
```

Expected:

- `generated > 0`.
- Tail-aware summary fields appear: `tail_aware_enabled=1`, `tail_level=...`, `tail_*_chunks=...`.
- `teacher_ids_only_requested > 0` and `teacher_ids_only_missed = 0`.
- No fatal errors.

- [ ] **Step 3: Compare benchmark metrics**

Extract and compare:

- `chunks` average/p95/max if available.
- `critical_path_done_ms` average/p95/max.
- `critical_path_tail_le2_ms`.
- `recovery_chunks`.
- `teacher_response_bytes_sum`.
- `tail_prefetch_adopted_chunks`, `tail_prefetch_discarded_chunks`, `tail_prefetch_cancelled_chunks`.

Expected initial target:

- `chunks max` moves toward `< 90` on comparable long-response runs.
- `chunks avg` moves toward `45-48` from baseline `≈52`.
- `critical_path_done_ms` moves toward `< 470s` from baseline `≈526s` on formal `resp2048`.
- Recovery and discarded/cancelled prefetch do not increase enough to erase speed gains.

- [ ] **Step 4: Run formal train step8+ only after short benchmark passes**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
TGSOPD_RUN_PROFILE=train \
TGSOPD_LOG_NAME_TAG=train-resp2048-two_speed-tail-aware-step8 \
NUM_GPUS=4 \
STUDENT_GPUS=2 \
ACTOR_GPUS=1 \
ROLLOUT_GPUS=2 \
TEACHER_GPU_ID=3 \
TGSOPD_NO_COLOCATE=1 \
MAX_RESP_LENGTH=2048 \
NUM_ROLLOUT=200 \
MINI_BATCH_SIZE=64 \
N_SAMPLES_PER_PROMPT=4 \
SKIP_ALL_EVAL=1 \
SKIP_EVAL_BEFORE_TRAIN=1 \
USE_SWANLAB=0 \
TGSOPD_STUDENT_SGLANG_ENABLE_METRICS=1 \
TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=0 \
TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1 \
TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS=48 \
TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS=64 \
TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS=80 \
TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH=12 \
TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH=32 \
TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT=64 \
TGSOPD_ZMQ_DRAFT_VERIFIER_HEALTH_LOG_INTERVAL_S=30 \
TGSOPD_TQ_CONSUMER_LOG=slow \
TGSOPD_TQ_CONSUMER_SLOW_MS=1000 \
bash examples/tgsopd/start_all.sh
```

Expected acceptance:

- Reaches `train/step >= 8` or at least `Total yielded ... for step: 8`.
- No unhandled exceptions.
- Tail-aware metrics appear and are stable.
- Verifier health remains stable: no backlog buildup and no teacher HTTP errors.
- `teacher_ids_only_requested > 0`, `teacher_ids_only_field_present > 0`, and `teacher_ids_only_missed = 0`.

- [ ] **Step 5: Apply systematic debugging on runtime failures**

If benchmark/formal train fails:

1. Capture logs: main log, teacher log, verifier log, coordinator log, and `start_all` stdout.
2. Classify root cause before fixing:
   - verifier crash/backlog/RSS/error
   - teacher endpoint 5xx/timeout/SIGTERM
   - ids-only miss/fallback payload issue
   - tail-aware scheduler over-prefetch or excessive recovery
   - direct-worker route instability/fallback
   - TransferQueue/catch-up wait
   - Ray/Serve/sidecar lifecycle
3. Make one minimal fix and add or update a targeted test.
4. Re-run targeted verification from Task 7.
5. Re-run benchmark before formal train.
6. Stop after three consecutive formal rerun failures and report root-cause evidence, fixes applied, and remaining blocker.

---

## Self-Review

### Spec coverage

- Tail detector thresholds are covered in Task 2.
- Good-accept tail draft boosting is covered in Task 2 and integrated in Task 4.
- Red/yellow small prefetch is covered in Task 2 and integrated in Task 4.
- Disabled default and explicit env/CLI gating are covered in Task 1 and Task 4.
- Stable metrics/log formatting are covered in Task 3 and Task 5.
- Direct-worker route reuse audit metrics are covered in Task 5.
- ids-only compact experiment requirement is covered in Task 6 and runtime commands in Task 8.
- Targeted tests, syntax checks, benchmark, and formal train validation are covered in Tasks 7-8.
- GRPO constraints, no replacement, no partial groups, no `max_staleness` change, and teacher-only acceptance are global constraints and are not violated by any task.

### Placeholder scan

No task contains TBD/TODO/fill-in placeholders. Each task has exact files, test code, implementation snippets, commands, and expected outcomes. Where existing local variable names may differ inside a long function, the plan requires matching actual names and constrains the semantic placement by nearby existing logic.

### Type consistency

- CLI arg names map directly to argparse attribute names.
- `classify_tail_state(...)` and `resolve_tail_aware_scheduler_decision(...)` return dictionaries with keys consumed by `update_tail_aware_scheduler_stats(...)`.
- Metrics keys match between initialization, update helper, formatting test, and final log summary.
- Script env names match the approved spec and CLI flag names.
