# Strict Risk-Aware TGSOPD Scheduler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Strict Risk-Aware TGSOPD Scheduler Phase 0/1/2 in Relax/TGSOPD so confidence/risk signals can reduce wasted student decode while preserving exact teacher top-K verification semantics.

**Architecture:** Add focused risk helper functions around the existing ZMQ draft/verify loop instead of rewriting accept/recovery. Phase 0 records confidence/risk attribution without behavior changes; Phase 1 adds opt-in conservative risk caps on top of `cost_aware`; Phase 2 adds opt-in fast/normal/guarded scheduling outputs for prefetch and verify priority, while keeping teacher verify as the only accept authority.

**Tech Stack:** Python 3.10+, Relax TGSOPD code under `relax/algorithms/tgsopd/`, shell launch scripts under `examples/tgsopd/`, pytest targeted tests, SGLang HTTP metadata/logprob responses.

## Global Constraints

- Preserve strict TGSOPD semantics: every final generated token must be verified under the current true prefix and must satisfy teacher top-K membership.
- Risk/confidence signals must never decide token acceptance; teacher verify remains the only accept/reject authority.
- All new behavior that changes scheduling must be opt-in and must preserve the existing `cost_aware` baseline as a one-flag fallback.
- Phase 0 attribution must not change decode behavior.
- Phase 1 risk cap can only reduce or hold `cost_aware` output; it must never increase draft length beyond the existing `cost_aware` result.
- Do not default-enable student native session.
- Do not implement external HTTP-layer multi-branch draft trees or deeper-than-one-step prefetch.
- Do not modify SGLang scheduler internals in this implementation plan; keep SGLang native strict speculative work as an audit task.
- Do not claim `ruff` passed unless the environment provides a working `ruff` executable or module.
- Use `$CLAUDE_JOB_DIR/tmp` for temporary benchmark scripts and intermediate outputs, not `/tmp`.
- Do not submit `.claude/worktrees/`.

---

## File Structure

- Modify `relax/algorithms/tgsopd/arguments.py`
  - Add opt-in CLI flags for risk attribution, risk-aware scheduling, confidence thresholds, and optional two-speed scheduler.

- Modify `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Add pure helper functions for confidence extraction, risk estimation, risk cap, and two-speed scheduling.
  - Wire Phase 0 metrics into the existing stats/log line.
  - Wire Phase 1/2 scheduling into the existing adaptive draft length and prefetch decision points without changing accept/recovery semantics.

- Modify `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
  - Forward new risk-aware environment variables to Relax CLI args.

- Modify `examples/tgsopd/start_all.sh`
  - Show risk-aware settings in the startup summary.

- Modify `tests/algorithms/tgsopd/test_zmq_draft_channel.py`
  - Add unit tests for confidence extraction, risk estimation, risk cap, and two-speed scheduler decisions.
  - Add integration-style unit tests around existing generation helper behavior where feasible.

- Modify `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`
  - Add static tests for shell env passthrough and startup summary.

- Create `docs/superpowers/plans/2026-06-29-strict-risk-aware-tgsopd-scheduler.md`
  - This plan.

---

### Task 1: Add risk-aware CLI and script plumbing

**Files:**
- Modify: `relax/algorithms/tgsopd/arguments.py`
- Modify: `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
- Modify: `examples/tgsopd/start_all.sh`
- Test: `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`

**Interfaces:**
- Produces CLI attributes on `args`:
  - `tgsopd_zmq_draft_risk_attribution: bool`
  - `tgsopd_zmq_draft_risk_scheduler: str`, choices `("off", "cap", "two_speed")`
  - `tgsopd_zmq_draft_risk_low_conf_threshold: float`
  - `tgsopd_zmq_draft_risk_tail_tokens: int`
  - `tgsopd_zmq_draft_risk_red_cap: int`
  - `tgsopd_zmq_draft_risk_yellow_cap: int`
- Later tasks consume these attributes in `zmq_draft_verify_generate.py`.

- [ ] **Step 1: Add failing static script tests**

Append these tests to `tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py`:

```python
def test_zmq_draft_risk_scheduler_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert "risk_scheduler=${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-off}" in start_all
    assert '[ -n "${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-}" ]' in text
    assert (
        'TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-scheduler "${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER}")'
        in text
    )
    assert (
        'TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-low-conf-threshold "${TGSOPD_ZMQ_DRAFT_RISK_LOW_CONF_THRESHOLD}")'
        in text
    )
    assert (
        'TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-red-cap "${TGSOPD_ZMQ_DRAFT_RISK_RED_CAP}")'
        in text
    )


def test_zmq_draft_risk_attribution_env_is_forwarded_to_train_cli():
    text = RUN_SCRIPT.read_text()
    start_all = START_ALL.read_text()

    assert "risk_attribution=${TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION:-0}" in start_all
    assert 'if [ "${TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION:-0}" = "1" ]; then' in text
    assert "TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-attribution)" in text
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -k "risk_scheduler or risk_attribution"
```

Expected: FAIL because risk-aware env forwarding and summary strings are not present.

- [ ] **Step 3: Add CLI arguments**

In `relax/algorithms/tgsopd/arguments.py`, add these arguments in the existing TGSOPD ZMQ draft argument group near other `--tgsopd-zmq-draft-*` options:

```python
    group.add_argument(
        "--tgsopd-zmq-draft-risk-attribution",
        action="store_true",
        help="Opt-in: log student confidence/risk attribution metrics for ZMQ draft/verify chunks.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-scheduler",
        type=str,
        choices=("off", "cap", "two_speed"),
        default="off",
        help="Opt-in risk-aware scheduler mode for ZMQ draft/verify chunks.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-low-conf-threshold",
        type=float,
        default=-5.0,
        help="Logprob threshold used to count low-confidence student draft tokens for risk scheduling.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-tail-tokens",
        type=int,
        default=8,
        help="Number of trailing student draft tokens used for tail confidence risk metrics.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-red-cap",
        type=int,
        default=28,
        help="Maximum next draft length when risk scheduler classifies a chunk as red.",
    )
    group.add_argument(
        "--tgsopd-zmq-draft-risk-yellow-cap",
        type=int,
        default=40,
        help="Maximum next draft length when risk scheduler classifies a chunk as yellow.",
    )
```

- [ ] **Step 4: Forward env vars in run script**

In `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`, near the existing `TGSOPD_ZMQ_DRAFT_*` env-to-CLI passthrough, add:

```bash
if [ "${TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION:-0}" = "1" ]; then
    TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-attribution)
fi
[ -n "${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-scheduler "${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER}")
[ -n "${TGSOPD_ZMQ_DRAFT_RISK_LOW_CONF_THRESHOLD:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-low-conf-threshold "${TGSOPD_ZMQ_DRAFT_RISK_LOW_CONF_THRESHOLD}")
[ -n "${TGSOPD_ZMQ_DRAFT_RISK_TAIL_TOKENS:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-tail-tokens "${TGSOPD_ZMQ_DRAFT_RISK_TAIL_TOKENS}")
[ -n "${TGSOPD_ZMQ_DRAFT_RISK_RED_CAP:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-red-cap "${TGSOPD_ZMQ_DRAFT_RISK_RED_CAP}")
[ -n "${TGSOPD_ZMQ_DRAFT_RISK_YELLOW_CAP:-}" ] && TGSOPD_ARGS+=(--tgsopd-zmq-draft-risk-yellow-cap "${TGSOPD_ZMQ_DRAFT_RISK_YELLOW_CAP}")
```

- [ ] **Step 5: Show settings in start summary**

In `examples/tgsopd/start_all.sh`, extend the existing `ZMQ draft fast path` summary line by appending:

```bash
, risk_attribution=${TGSOPD_ZMQ_DRAFT_RISK_ATTRIBUTION:-0}, risk_scheduler=${TGSOPD_ZMQ_DRAFT_RISK_SCHEDULER:-off}
```

The final line should remain one `echo` statement and include both substrings exactly as the tests expect.

- [ ] **Step 6: Run targeted tests and syntax checks**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py -k "risk_scheduler or risk_attribution"
bash -n examples/tgsopd/start_all.sh
bash -n examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
```

Expected: tests PASS; shell syntax checks produce no output.

- [ ] **Step 7: Commit**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/arguments.py examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh examples/tgsopd/start_all.sh tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py
git commit -m "feat(tgsopd): add risk scheduler flags" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: Add confidence extraction and risk attribution helpers

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_channel.py`

**Interfaces:**
- Produces:
  - `extract_student_token_logprobs(meta_info: object, candidate_token_ids: list[int]) -> list[float]`
  - `summarize_student_confidence(token_logprobs: list[float], *, low_conf_threshold: float = -5.0, tail_tokens: int = 8) -> dict[str, object]`
- Later tasks consume summary keys:
  - `confidence_min`
  - `confidence_avg`
  - `confidence_tail_min`
  - `confidence_tail_avg`
  - `low_conf_count`
  - `tail_low_conf_count`
  - `first_low_conf_pos`
  - `has_confidence`

- [ ] **Step 1: Add failing helper tests**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_channel.py` near other pure helper tests:

```python
def test_summarize_student_confidence_tracks_tail_and_low_confidence():
    summary = summarize_student_confidence(
        [-0.2, -0.5, -6.0, -1.0, -7.0],
        low_conf_threshold=-5.0,
        tail_tokens=3,
    )

    assert summary["has_confidence"] is True
    assert summary["confidence_min"] == pytest.approx(-7.0)
    assert summary["confidence_avg"] == pytest.approx((-0.2 - 0.5 - 6.0 - 1.0 - 7.0) / 5)
    assert summary["confidence_tail_min"] == pytest.approx(-7.0)
    assert summary["confidence_tail_avg"] == pytest.approx((-6.0 - 1.0 - 7.0) / 3)
    assert summary["low_conf_count"] == 2
    assert summary["tail_low_conf_count"] == 2
    assert summary["first_low_conf_pos"] == 2


def test_summarize_student_confidence_handles_missing_logprobs_neutrally():
    summary = summarize_student_confidence([], low_conf_threshold=-5.0, tail_tokens=8)

    assert summary == {
        "has_confidence": False,
        "confidence_min": 0.0,
        "confidence_avg": 0.0,
        "confidence_tail_min": 0.0,
        "confidence_tail_avg": 0.0,
        "low_conf_count": 0,
        "tail_low_conf_count": 0,
        "first_low_conf_pos": -1,
    }


def test_extract_student_token_logprobs_reads_flat_meta_list():
    meta_info = {"output_token_logprobs": [-0.1, -0.2, -0.3]}

    assert extract_student_token_logprobs(meta_info, [10, 11, 12]) == pytest.approx([-0.1, -0.2, -0.3])


def test_extract_student_token_logprobs_reads_pair_rows():
    meta_info = {"output_token_logprobs": [[-0.1, 10], [-0.2, 11], [-0.3, 12]]}

    assert extract_student_token_logprobs(meta_info, [10, 11, 12]) == pytest.approx([-0.1, -0.2, -0.3])
```

Ensure the test file imports the new helpers from `relax.algorithms.tgsopd.zmq_draft_verify_generate`.

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "confidence or token_logprobs"
```

Expected: FAIL because helper functions are not defined/imported.

- [ ] **Step 3: Implement helper functions**

In `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`, add these helpers near existing pure helper functions:

```python
def _coerce_float_or_none(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def extract_student_token_logprobs(meta_info: object, candidate_token_ids: list[int]) -> list[float]:
    if not isinstance(meta_info, dict):
        return []
    raw = meta_info.get("output_token_logprobs") or meta_info.get("token_logprobs")
    if not isinstance(raw, list):
        return []

    values: list[float] = []
    for row in raw[: len(candidate_token_ids)]:
        value: float | None
        if isinstance(row, (list, tuple)) and row:
            value = _coerce_float_or_none(row[0])
        elif isinstance(row, dict):
            value = _coerce_float_or_none(row.get("logprob") or row.get("log_prob"))
        else:
            value = _coerce_float_or_none(row)
        if value is None:
            return []
        values.append(value)
    if len(values) != len(candidate_token_ids):
        return []
    return values


def summarize_student_confidence(
    token_logprobs: list[float],
    *,
    low_conf_threshold: float = -5.0,
    tail_tokens: int = 8,
) -> dict[str, object]:
    if not token_logprobs:
        return {
            "has_confidence": False,
            "confidence_min": 0.0,
            "confidence_avg": 0.0,
            "confidence_tail_min": 0.0,
            "confidence_tail_avg": 0.0,
            "low_conf_count": 0,
            "tail_low_conf_count": 0,
            "first_low_conf_pos": -1,
        }

    threshold = float(low_conf_threshold)
    tail_len = max(1, int(tail_tokens))
    tail = token_logprobs[-tail_len:]
    low_positions = [idx for idx, value in enumerate(token_logprobs) if value <= threshold]
    tail_low_count = sum(1 for value in tail if value <= threshold)
    return {
        "has_confidence": True,
        "confidence_min": min(token_logprobs),
        "confidence_avg": sum(token_logprobs) / float(len(token_logprobs)),
        "confidence_tail_min": min(tail),
        "confidence_tail_avg": sum(tail) / float(len(tail)),
        "low_conf_count": len(low_positions),
        "tail_low_conf_count": tail_low_count,
        "first_low_conf_pos": low_positions[0] if low_positions else -1,
    }
```

- [ ] **Step 4: Run helper tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "confidence or token_logprobs"
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_channel.py
git commit -m "feat(tgsopd): add draft confidence helpers" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Add risk estimation and cap scheduling helpers

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_channel.py`

**Interfaces:**
- Consumes `summarize_student_confidence(...)` summary keys from Task 2.
- Produces:
  - `estimate_draft_risk(confidence_summary: dict[str, object], *, recovered: bool, accept_ratio: float, full_accept_streak: int, student_http_ms: float, latency_backoff_ms: float, red_cap: int = 28, yellow_cap: int = 40) -> dict[str, object]`
  - `apply_risk_cap_to_draft_len(cost_aware_len: int, risk: dict[str, object], *, min_len: int, max_len: int) -> int`
- Later tasks consume risk keys:
  - `risk_level`
  - `risk_score`
  - `risk_reason`
  - `risk_cap`

- [ ] **Step 1: Add failing risk helper tests**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_channel.py`:

```python
def test_estimate_draft_risk_classifies_recovery_as_red():
    confidence = summarize_student_confidence([-0.2, -0.3, -0.4], low_conf_threshold=-5.0, tail_tokens=3)

    risk = estimate_draft_risk(
        confidence,
        recovered=True,
        accept_ratio=0.9,
        full_accept_streak=0,
        student_http_ms=100.0,
        latency_backoff_ms=800.0,
        red_cap=28,
        yellow_cap=40,
    )

    assert risk["risk_level"] == "red"
    assert risk["risk_cap"] == 28
    assert "recovery" in risk["risk_reason"]


def test_estimate_draft_risk_classifies_low_conf_tail_as_red():
    confidence = summarize_student_confidence([-0.2, -0.3, -6.0, -7.0], low_conf_threshold=-5.0, tail_tokens=2)

    risk = estimate_draft_risk(
        confidence,
        recovered=False,
        accept_ratio=0.95,
        full_accept_streak=2,
        student_http_ms=100.0,
        latency_backoff_ms=800.0,
        red_cap=28,
        yellow_cap=40,
    )

    assert risk["risk_level"] == "red"
    assert risk["risk_cap"] == 28
    assert "low_conf_tail" in risk["risk_reason"]


def test_estimate_draft_risk_classifies_stable_full_accept_as_green():
    confidence = summarize_student_confidence([-0.2, -0.3, -0.4, -0.5], low_conf_threshold=-5.0, tail_tokens=2)

    risk = estimate_draft_risk(
        confidence,
        recovered=False,
        accept_ratio=1.0,
        full_accept_streak=3,
        student_http_ms=100.0,
        latency_backoff_ms=800.0,
        red_cap=28,
        yellow_cap=40,
    )

    assert risk["risk_level"] == "green"
    assert risk["risk_cap"] is None
    assert risk["risk_reason"] == "stable_full_accept"


def test_apply_risk_cap_never_increases_cost_aware_len():
    red = {"risk_level": "red", "risk_cap": 28}
    green = {"risk_level": "green", "risk_cap": None}

    assert apply_risk_cap_to_draft_len(44, red, min_len=24, max_len=48) == 28
    assert apply_risk_cap_to_draft_len(32, red, min_len=24, max_len=48) == 28
    assert apply_risk_cap_to_draft_len(24, red, min_len=24, max_len=48) == 24
    assert apply_risk_cap_to_draft_len(40, green, min_len=24, max_len=48) == 40
```

Ensure imports include `estimate_draft_risk` and `apply_risk_cap_to_draft_len`.

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk"
```

Expected: FAIL because risk helper functions are not defined/imported.

- [ ] **Step 3: Implement risk helpers**

In `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`, add:

```python
def estimate_draft_risk(
    confidence_summary: dict[str, object],
    *,
    recovered: bool,
    accept_ratio: float,
    full_accept_streak: int,
    student_http_ms: float,
    latency_backoff_ms: float,
    red_cap: int = 28,
    yellow_cap: int = 40,
) -> dict[str, object]:
    reasons: list[str] = []
    score = 0.0
    has_confidence = bool(confidence_summary.get("has_confidence", False))
    tail_low_count = int(confidence_summary.get("tail_low_conf_count", 0) or 0)
    low_count = int(confidence_summary.get("low_conf_count", 0) or 0)
    latency_too_high = float(latency_backoff_ms) > 0.0 and float(student_http_ms) > float(latency_backoff_ms)

    if recovered:
        score += 3.0
        reasons.append("recovery")
    if has_confidence and tail_low_count > 0:
        score += 2.0
        reasons.append("low_conf_tail")
    elif has_confidence and low_count > 0:
        score += 1.0
        reasons.append("low_conf")
    if float(accept_ratio) < 0.75:
        score += 1.5
        reasons.append("low_accept")
    if latency_too_high:
        score += 1.0
        reasons.append("latency")

    if score >= 2.0:
        return {
            "risk_level": "red",
            "risk_score": score,
            "risk_reason": "+".join(reasons) if reasons else "red",
            "risk_cap": max(1, int(red_cap)),
        }
    if has_confidence and int(full_accept_streak) >= 2 and float(accept_ratio) >= 0.95 and not latency_too_high:
        return {
            "risk_level": "green",
            "risk_score": score,
            "risk_reason": "stable_full_accept",
            "risk_cap": None,
        }
    return {
        "risk_level": "yellow",
        "risk_score": score,
        "risk_reason": "+".join(reasons) if reasons else "neutral",
        "risk_cap": max(1, int(yellow_cap)),
    }


def apply_risk_cap_to_draft_len(
    cost_aware_len: int,
    risk: dict[str, object],
    *,
    min_len: int,
    max_len: int,
) -> int:
    base = max(int(min_len), min(int(max_len), int(cost_aware_len)))
    cap = risk.get("risk_cap")
    if cap is None:
        return base
    try:
        cap_value = int(cap)
    except (TypeError, ValueError):
        return base
    capped = min(base, cap_value)
    return max(int(min_len), min(int(max_len), capped))
```

- [ ] **Step 4: Run risk helper tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk"
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_channel.py
git commit -m "feat(tgsopd): add risk draft scheduling helpers" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Wire Phase 0 attribution metrics into the draft/verify loop

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_channel.py`

**Interfaces:**
- Consumes CLI attrs from Task 1 and confidence helpers from Task 2.
- Produces stats/log fields:
  - `risk_attribution_enabled`
  - `risk_confidence_chunks`
  - `risk_confidence_min_last`
  - `risk_confidence_tail_min_last`
  - `risk_low_conf_count_last`
  - `risk_tail_low_conf_count_last`
  - `risk_first_low_conf_pos_last`

- [ ] **Step 1: Add failing test for risk stats defaults and updates**

Add this pure helper test to `tests/algorithms/tgsopd/test_zmq_draft_channel.py`. If no existing stats initialization helper exists, implement one in Step 3 named `init_risk_scheduler_stats` and one update helper named `update_risk_attribution_stats`.

```python
def test_update_risk_attribution_stats_records_last_confidence_values():
    stats = init_risk_scheduler_stats(attribution_enabled=True, scheduler_mode="off")
    summary = summarize_student_confidence([-0.2, -6.0, -0.5], low_conf_threshold=-5.0, tail_tokens=2)

    update_risk_attribution_stats(stats, summary)

    assert stats["risk_attribution_enabled"] is True
    assert stats["risk_scheduler_mode"] == "off"
    assert stats["risk_confidence_chunks"] == 1
    assert stats["risk_confidence_min_last"] == pytest.approx(-6.0)
    assert stats["risk_confidence_tail_min_last"] == pytest.approx(-6.0)
    assert stats["risk_low_conf_count_last"] == 1
    assert stats["risk_tail_low_conf_count_last"] == 1
    assert stats["risk_first_low_conf_pos_last"] == 1
```

Ensure imports include `init_risk_scheduler_stats` and `update_risk_attribution_stats`.

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk_attribution_stats"
```

Expected: FAIL because stats helpers are not defined/imported.

- [ ] **Step 3: Implement stats helpers**

Add these helpers to `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`:

```python
def init_risk_scheduler_stats(*, attribution_enabled: bool, scheduler_mode: str) -> dict[str, object]:
    return {
        "risk_attribution_enabled": bool(attribution_enabled),
        "risk_scheduler_mode": str(scheduler_mode or "off"),
        "risk_confidence_chunks": 0,
        "risk_confidence_min_last": 0.0,
        "risk_confidence_avg_last": 0.0,
        "risk_confidence_tail_min_last": 0.0,
        "risk_confidence_tail_avg_last": 0.0,
        "risk_low_conf_count_last": 0,
        "risk_tail_low_conf_count_last": 0,
        "risk_first_low_conf_pos_last": -1,
        "risk_level_last": "off",
        "risk_reason_last": "off",
        "risk_score_last": 0.0,
        "risk_cap_last": 0,
        "risk_cap_applied": 0,
        "risk_green_chunks": 0,
        "risk_yellow_chunks": 0,
        "risk_red_chunks": 0,
    }


def update_risk_attribution_stats(stats: dict[str, object], confidence_summary: dict[str, object]) -> None:
    if not bool(confidence_summary.get("has_confidence", False)):
        return
    stats["risk_confidence_chunks"] = int(stats.get("risk_confidence_chunks", 0) or 0) + 1
    stats["risk_confidence_min_last"] = float(confidence_summary.get("confidence_min", 0.0) or 0.0)
    stats["risk_confidence_avg_last"] = float(confidence_summary.get("confidence_avg", 0.0) or 0.0)
    stats["risk_confidence_tail_min_last"] = float(confidence_summary.get("confidence_tail_min", 0.0) or 0.0)
    stats["risk_confidence_tail_avg_last"] = float(confidence_summary.get("confidence_tail_avg", 0.0) or 0.0)
    stats["risk_low_conf_count_last"] = int(confidence_summary.get("low_conf_count", 0) or 0)
    stats["risk_tail_low_conf_count_last"] = int(confidence_summary.get("tail_low_conf_count", 0) or 0)
    stats["risk_first_low_conf_pos_last"] = int(confidence_summary.get("first_low_conf_pos", -1))
```

- [ ] **Step 4: Wire helpers into runtime stats initialization**

In the main ZMQ draft/verify generation function, after the existing `stats = {...}` dictionary is created, update it with:

```python
risk_attribution_enabled = bool(getattr(args, "tgsopd_zmq_draft_risk_attribution", False))
risk_scheduler_mode = str(getattr(args, "tgsopd_zmq_draft_risk_scheduler", "off") or "off")
stats.update(
    init_risk_scheduler_stats(
        attribution_enabled=risk_attribution_enabled,
        scheduler_mode=risk_scheduler_mode,
    )
)
```

At the point after `candidate_token_ids` and student response metadata are available, add:

```python
risk_confidence_summary = summarize_student_confidence(
    extract_student_token_logprobs(student_meta_info, candidate_token_ids),
    low_conf_threshold=float(getattr(args, "tgsopd_zmq_draft_risk_low_conf_threshold", -5.0)),
    tail_tokens=int(getattr(args, "tgsopd_zmq_draft_risk_tail_tokens", 8)),
)
if risk_attribution_enabled or risk_scheduler_mode != "off":
    update_risk_attribution_stats(stats, risk_confidence_summary)
```

Use the existing local name for the student response metadata. If the loop currently stores metadata under a different name, assign it once before this block:

```python
student_meta_info = draft_request.get("meta_info", {}) if isinstance(draft_request, dict) else {}
```

- [ ] **Step 5: Add risk fields to log line**

In the existing `[TGSOPD][zmq-draft]` metrics formatting block, add fields:

```python
risk_attr=stats.get("risk_attribution_enabled")
risk_mode=stats.get("risk_scheduler_mode")
risk_conf_chunks=stats.get("risk_confidence_chunks")
risk_tail_min=stats.get("risk_confidence_tail_min_last")
risk_low=stats.get("risk_low_conf_count_last")
risk_tail_low=stats.get("risk_tail_low_conf_count_last")
risk_first_low=stats.get("risk_first_low_conf_pos_last")
```

Preserve existing log field style: key-value pairs with no spaces inside values.

- [ ] **Step 6: Run targeted tests and py_compile**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "confidence or token_logprobs or risk_attribution_stats"
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
```

Expected: PASS and `py_compile` produces no output.

- [ ] **Step 7: Commit**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_channel.py
git commit -m "feat(tgsopd): log draft risk attribution" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Wire Phase 1 risk cap into adaptive draft length

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_channel.py`

**Interfaces:**
- Consumes `estimate_draft_risk(...)` and `apply_risk_cap_to_draft_len(...)` from Task 3.
- Updates stats fields:
  - `risk_level_last`
  - `risk_reason_last`
  - `risk_score_last`
  - `risk_cap_last`
  - `risk_cap_applied`
  - `risk_green_chunks`
  - `risk_yellow_chunks`
  - `risk_red_chunks`

- [ ] **Step 1: Add failing test for risk stats update**

Append to `tests/algorithms/tgsopd/test_zmq_draft_channel.py`:

```python
def test_update_risk_scheduler_stats_counts_levels_and_caps():
    stats = init_risk_scheduler_stats(attribution_enabled=True, scheduler_mode="cap")
    risk = {"risk_level": "red", "risk_score": 3.0, "risk_reason": "recovery", "risk_cap": 28}

    update_risk_scheduler_stats(stats, risk, cap_applied=True)

    assert stats["risk_level_last"] == "red"
    assert stats["risk_reason_last"] == "recovery"
    assert stats["risk_score_last"] == pytest.approx(3.0)
    assert stats["risk_cap_last"] == 28
    assert stats["risk_cap_applied"] == 1
    assert stats["risk_red_chunks"] == 1
    assert stats["risk_yellow_chunks"] == 0
    assert stats["risk_green_chunks"] == 0
```

Ensure imports include `update_risk_scheduler_stats`.

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk_scheduler_stats"
```

Expected: FAIL because `update_risk_scheduler_stats` is missing.

- [ ] **Step 3: Implement risk scheduler stats helper**

Add to `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`:

```python
def update_risk_scheduler_stats(stats: dict[str, object], risk: dict[str, object], *, cap_applied: bool) -> None:
    level = str(risk.get("risk_level", "yellow") or "yellow")
    stats["risk_level_last"] = level
    stats["risk_reason_last"] = str(risk.get("risk_reason", "neutral") or "neutral")
    stats["risk_score_last"] = float(risk.get("risk_score", 0.0) or 0.0)
    cap = risk.get("risk_cap")
    stats["risk_cap_last"] = int(cap) if cap is not None else 0
    if bool(cap_applied):
        stats["risk_cap_applied"] = int(stats.get("risk_cap_applied", 0) or 0) + 1
    if level == "green":
        stats["risk_green_chunks"] = int(stats.get("risk_green_chunks", 0) or 0) + 1
    elif level == "red":
        stats["risk_red_chunks"] = int(stats.get("risk_red_chunks", 0) or 0) + 1
    else:
        stats["risk_yellow_chunks"] = int(stats.get("risk_yellow_chunks", 0) or 0) + 1
```

- [ ] **Step 4: Wire risk cap after cost-aware adaptive update**

In the main loop, after computing `next_adaptive_draft_len = update_adaptive_draft_len_with_state(...)` and before assigning it back to `adaptive_draft_len`, add:

```python
if risk_scheduler_mode in ("cap", "two_speed"):
    risk = estimate_draft_risk(
        risk_confidence_summary,
        recovered=recovered,
        accept_ratio=(float(accept_len) / float(len(candidate_token_ids)) if candidate_token_ids else 0.0),
        full_accept_streak=int(stats.get("pipeline_prefetch_full_accept_streak", 0) or 0),
        student_http_ms=student_http_ms,
        latency_backoff_ms=latency_backoff_ms,
        red_cap=int(getattr(args, "tgsopd_zmq_draft_risk_red_cap", 28)),
        yellow_cap=int(getattr(args, "tgsopd_zmq_draft_risk_yellow_cap", 40)),
    )
    capped_draft_len = apply_risk_cap_to_draft_len(
        next_adaptive_draft_len,
        risk,
        min_len=adaptive_min_len,
        max_len=adaptive_max_len,
    )
    update_risk_scheduler_stats(stats, risk, cap_applied=capped_draft_len < next_adaptive_draft_len)
    next_adaptive_draft_len = capped_draft_len
```

Then keep the existing assignment to `adaptive_draft_len` unchanged so the risk cap composes with the current policy.

- [ ] **Step 5: Add risk fields to log line**

In the existing metrics log line, add:

```python
risk_level=stats.get("risk_level_last")
risk_reason=stats.get("risk_reason_last")
risk_score=f"{float(stats.get('risk_score_last', 0.0) or 0.0):.2f}"
risk_cap=stats.get("risk_cap_last")
risk_cap_applied=stats.get("risk_cap_applied")
risk_green=stats.get("risk_green_chunks")
risk_yellow=stats.get("risk_yellow_chunks")
risk_red=stats.get("risk_red_chunks")
```

Preserve the current log formatting style.

- [ ] **Step 6: Run targeted tests and py_compile**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk"
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
```

Expected: PASS and `py_compile` produces no output.

- [ ] **Step 7: Commit**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_channel.py
git commit -m "feat(tgsopd): apply risk cap to draft length" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: Add Phase 2 two-speed scheduler decisions

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_channel.py`

**Interfaces:**
- Consumes risk dict from Task 3.
- Produces:
  - `resolve_two_speed_scheduler_decision(risk: dict[str, object], *, base_prefetch_enabled: bool) -> dict[str, object]`
- Decision keys:
  - `risk_mode`
  - `prefetch_allowed`
  - `verify_priority`
  - `verify_batch_deadline_ms`
- Updates stats:
  - `risk_mode_last`
  - `risk_prefetch_blocked`
  - `risk_guarded_chunks`
  - `risk_fast_chunks`

- [ ] **Step 1: Add failing two-speed scheduler tests**

Append to `tests/algorithms/tgsopd/test_zmq_draft_channel.py`:

```python
def test_resolve_two_speed_scheduler_decision_blocks_prefetch_for_red():
    decision = resolve_two_speed_scheduler_decision(
        {"risk_level": "red", "risk_reason": "low_conf_tail"},
        base_prefetch_enabled=True,
    )

    assert decision == {
        "risk_mode": "guarded",
        "prefetch_allowed": False,
        "verify_priority": "high",
        "verify_batch_deadline_ms": 0.0,
    }


def test_resolve_two_speed_scheduler_decision_allows_prefetch_for_green_when_base_enabled():
    decision = resolve_two_speed_scheduler_decision(
        {"risk_level": "green", "risk_reason": "stable_full_accept"},
        base_prefetch_enabled=True,
    )

    assert decision == {
        "risk_mode": "fast",
        "prefetch_allowed": True,
        "verify_priority": "normal",
        "verify_batch_deadline_ms": 1.0,
    }


def test_resolve_two_speed_scheduler_decision_keeps_prefetch_disabled_when_base_disabled():
    decision = resolve_two_speed_scheduler_decision(
        {"risk_level": "green", "risk_reason": "stable_full_accept"},
        base_prefetch_enabled=False,
    )

    assert decision["risk_mode"] == "fast"
    assert decision["prefetch_allowed"] is False
```

Ensure imports include `resolve_two_speed_scheduler_decision`.

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "two_speed or scheduler_decision"
```

Expected: FAIL because the helper is missing.

- [ ] **Step 3: Implement two-speed helper**

Add to `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`:

```python
def resolve_two_speed_scheduler_decision(
    risk: dict[str, object],
    *,
    base_prefetch_enabled: bool,
) -> dict[str, object]:
    level = str(risk.get("risk_level", "yellow") or "yellow")
    if level == "red":
        return {
            "risk_mode": "guarded",
            "prefetch_allowed": False,
            "verify_priority": "high",
            "verify_batch_deadline_ms": 0.0,
        }
    if level == "green":
        return {
            "risk_mode": "fast",
            "prefetch_allowed": bool(base_prefetch_enabled),
            "verify_priority": "normal",
            "verify_batch_deadline_ms": 1.0,
        }
    return {
        "risk_mode": "normal",
        "prefetch_allowed": bool(base_prefetch_enabled),
        "verify_priority": "normal",
        "verify_batch_deadline_ms": 0.0,
    }
```

- [ ] **Step 4: Wire decision into prefetch gate**

In the main loop, initialize before risk scheduling:

```python
risk_scheduler_decision = {
    "risk_mode": "off",
    "prefetch_allowed": bool(one_step_prefetch_enabled),
    "verify_priority": "normal",
    "verify_batch_deadline_ms": 0.0,
}
```

After `risk = estimate_draft_risk(...)` in the `risk_scheduler_mode in ("cap", "two_speed")` block, add:

```python
if risk_scheduler_mode == "two_speed":
    risk_scheduler_decision = resolve_two_speed_scheduler_decision(
        risk,
        base_prefetch_enabled=bool(one_step_prefetch_enabled),
    )
    stats["risk_mode_last"] = str(risk_scheduler_decision["risk_mode"])
    if risk_scheduler_decision["risk_mode"] == "guarded":
        stats["risk_guarded_chunks"] = int(stats.get("risk_guarded_chunks", 0) or 0) + 1
    elif risk_scheduler_decision["risk_mode"] == "fast":
        stats["risk_fast_chunks"] = int(stats.get("risk_fast_chunks", 0) or 0) + 1
```

In `init_risk_scheduler_stats`, add defaults:

```python
        "risk_mode_last": "off",
        "risk_prefetch_blocked": 0,
        "risk_guarded_chunks": 0,
        "risk_fast_chunks": 0,
```

Where prefetch submission calls `should_submit_gated_one_step_prefetch(...)`, pass `enabled=bool(risk_scheduler_decision.get("prefetch_allowed", one_step_prefetch_enabled))` instead of directly passing `one_step_prefetch_enabled`. Immediately before the call, if `one_step_prefetch_enabled` is true but decision `prefetch_allowed` is false, increment:

```python
stats["risk_prefetch_blocked"] = int(stats.get("risk_prefetch_blocked", 0) or 0) + 1
```

- [ ] **Step 5: Add two-speed fields to log line**

Add to the existing metrics log line:

```python
risk_mode_last=stats.get("risk_mode_last")
risk_prefetch_blocked=stats.get("risk_prefetch_blocked")
risk_guarded=stats.get("risk_guarded_chunks")
risk_fast=stats.get("risk_fast_chunks")
```

- [ ] **Step 6: Run targeted tests and py_compile**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk or two_speed or scheduler_decision"
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
```

Expected: PASS and `py_compile` produces no output.

- [ ] **Step 7: Commit**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_channel.py
git commit -m "feat(tgsopd): add two-speed risk scheduler" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: Add SGLang native strict speculative audit document

**Files:**
- Create: `docs/superpowers/specs/2026-06-29-sglang-native-strict-speculative-tgsopd-audit.md`

**Interfaces:**
- Produces a research checklist and decision template.
- Does not modify runtime code.

- [ ] **Step 1: Create audit document**

Create `docs/superpowers/specs/2026-06-29-sglang-native-strict-speculative-tgsopd-audit.md` with this content:

```markdown
# SGLang Native Strict Speculative TGSOPD Audit

## Purpose

Determine whether TGSOPD can become a scheduler-native strict speculative decoding backend in SGLang without violating teacher top-K semantics.

## Strict semantic invariant

Every final token must be verified under the current true prefix and must satisfy teacher top-K membership. Confidence, speculative prediction, or branch preference may affect scheduling only; they may not replace teacher verification.

## Questions to answer

1. How does SGLang native speculative decoding represent draft tokens, target verification, accepted prefix, rejected suffix, and commit?
2. Is there request-level KV checkpoint support?
3. Is request-level rollback available?
4. Is request-level branch/fork available?
5. Is branch commit/cancel available?
6. Can a verifier return top-K membership rows instead of normal speculative acceptance probabilities?
7. Can student and teacher models participate in one scheduler-native state machine without excessive cross-engine overhead?
8. Can recovery token insertion be represented after partial reject?
9. How are EOS, abort, timeout, and session close handled with rollback or branch state?
10. What tests would prove no KV contamination after reject?

## Decision outcomes

### Outcome A: Feasible

SGLang supports or can safely expose checkpoint, rollback, branch, commit, and cancel. Next step: write a scheduler-native strict TGSOPD prototype plan.

### Outcome B: Partially feasible

SGLang supports only part of the needed state management. Next step: identify a smaller migration, such as native verifier task scheduling or safer session commit/reset.

### Outcome C: Not currently feasible

SGLang lacks safe request-level KV state control. Next step: continue outer-loop Risk-Aware Scheduler optimization and avoid scheduler internals.

## Audit output template

- Files inspected:
- Existing speculative decode entry points:
- KV state APIs found:
- Missing APIs:
- Correctness risks:
- Recommended outcome: A / B / C
- Recommended next plan:
```

- [ ] **Step 2: Commit audit document**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git add docs/superpowers/specs/2026-06-29-sglang-native-strict-speculative-tgsopd-audit.md
git commit -m "docs(tgsopd): add native strict speculative audit" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 8: Run final targeted verification

**Files:**
- Verify only; no intended source modifications.

**Interfaces:**
- Consumes all prior tasks.
- Produces final verification evidence.

- [ ] **Step 1: Run targeted pytest for TGSOPD draft helpers**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py
```

Expected: PASS.

- [ ] **Step 2: Run script mode tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m pytest -q tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py
```

Expected: PASS.

- [ ] **Step 3: Run Python compile check**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
python -m py_compile relax/algorithms/tgsopd/arguments.py relax/algorithms/tgsopd/zmq_draft_verify_generate.py
```

Expected: no output and exit code 0.

- [ ] **Step 4: Run shell syntax checks**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
bash -n examples/tgsopd/start_all.sh
bash -n examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
```

Expected: no output and exit code 0.

- [ ] **Step 5: Run whitespace diff check**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git diff --check
```

Expected: no output and exit code 0.

- [ ] **Step 6: Confirm git status**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax
git status --short
```

Expected: only known untracked `.claude/worktrees/` may remain. Do not add or commit `.claude/worktrees/`.

- [ ] **Step 7: Commit any final verification-only documentation if created**

If no files changed during verification, skip this step. If a verification note file was intentionally created under docs, commit it with:

```bash
git add <verification-note-file>
git commit -m "docs(tgsopd): record risk scheduler verification" -m "Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Self-review

Spec coverage:

- Phase 0 attribution is covered by Tasks 2 and 4.
- Phase 1 risk cap is covered by Tasks 3 and 5.
- Phase 2 two-speed scheduler is covered by Task 6.
- CLI/env opt-in and startup summary are covered by Task 1.
- SGLang native strict speculative audit is covered by Task 7.
- Verification is covered by Task 8.
- VerifierBridge is not implemented in this plan because the user requested Phase 0/1/2; it remains in the design for a later Phase 3 plan.

Placeholder scan:

- No TBD/TODO placeholders remain.
- Every code-changing step includes exact code snippets or exact edit locations.
- Every test step includes exact commands and expected outcomes.

Type consistency:

- Risk helper names are consistent across tasks.
- Stats key names are consistent across initialization, update, and logging tasks.
- CLI argument names match shell env passthrough names.
