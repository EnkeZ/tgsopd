# TGSOPD SGLang-native Attribution and Session Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add SGLang-native runtime attribution for TGSOPD outer-http draft/verify and add a stateful-session microbench path so the next optimization is chosen from measured student/teacher/cache/routing/straggler breakdowns.

**Architecture:** Keep the current legacy-zmq outer-http/direct-worker behavior unchanged by default. Add focused helper functions inside existing TGSOPD modules to record compact scalar attribution, aggregate per-sample straggler summaries, and run a standalone stateful-vs-stateless session microbench. Do not rewrite SGLang scheduler, Relax rollout batch semantics, or teacher native verify in this plan.

**Tech Stack:** Python 3.10+, pytest, Relax TGSOPD modules, SGLang HTTP/direct-worker endpoints, existing ZMQ draft/verify stats dictionaries.

---

## File Structure

- Modify `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Add student request/response attribution helpers.
  - Record payload/response bytes, route/worker hash, parse time, and per-sample straggler scalar summaries.
  - Keep existing stats keys stable.

- Modify `relax/algorithms/tgsopd/zmq_draft_teacher_verify.py`
  - Add teacher payload/response byte and parse-time attribution around forced replay.
  - Preserve existing `forced_replay_topk()` return shape.

- Modify `relax/algorithms/tgsopd/stateful_session.py`
  - Add reusable microbench helper primitives that call current session endpoints through an injected async `post_fn`.
  - Keep production session generate behavior unchanged.

- Create `examples/tgsopd/bench_stateful_session.py`
  - Standalone microbench comparing stateless `/generate` with `/tgsopd_session_*` on a provided worker URL.
  - Intended for manual/benchmark use, not imported by training.

- Modify tests:
  - `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`
  - `tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py`
  - `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`

## User Constraint

The user explicitly requested not to commit right now. Do not run `git commit` in this plan. Verification commands are still required.

---

### Task 1: Add student attribution helper functions

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

- [ ] **Step 1: Write failing tests for student attribution helpers**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`:

```python
def test_compute_json_payload_size_handles_basic_payload():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]

    assert module.compute_json_payload_size({"input_ids": [1, 2, 3]}) > 0
    assert module.compute_json_payload_size(None) == 0


def test_record_student_runtime_attribution_updates_compact_stats():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(4)
    route = module.StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
        fallback_reason=None,
    )

    module.record_student_runtime_attribution(
        stats,
        route=route,
        payload={"input_ids": [1, 2, 3], "sampling_params": {"max_new_tokens": 4}},
        response={"output_ids": [4, 5], "meta_info": {"cached_tokens": 3, "prompt_tokens": 3}},
        response_parse_ms=1.5,
        input_ids_len=3,
        draft_len=4,
        returned_tokens=2,
        return_logprob=True,
    )

    assert stats["student_payload_bytes_sum"] > 0
    assert stats["student_response_bytes_sum"] > 0
    assert stats["student_response_parse_ms_sum"] == 1.5
    assert stats["student_input_ids_len_sum"] == 3
    assert stats["student_returned_tokens_sum"] == 2
    assert stats["student_return_logprob_chunks"] == 1
    assert stats["student_worker_hash"]
    assert stats["student_cached_tokens"] == 3
    assert stats["student_prompt_tokens"] == 3
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_compute_json_payload_size_handles_basic_payload tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_record_student_runtime_attribution_updates_compact_stats -q
```

Expected: FAIL with `AttributeError` because `compute_json_payload_size` and `record_student_runtime_attribution` do not exist yet.

- [ ] **Step 3: Implement minimal student attribution helpers**

In `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`, add `import json` near the other imports:

```python
import json
```

Extend `init_zmq_draft_stats()` return dict after existing student route/stateful/coalescer fields with these keys:

```python
        "student_payload_bytes_sum": 0,
        "student_payload_bytes_max": 0,
        "student_response_bytes_sum": 0,
        "student_response_bytes_max": 0,
        "student_response_parse_ms_sum": 0.0,
        "student_response_parse_ms_max": 0.0,
        "student_input_ids_len_sum": 0,
        "student_input_ids_len_max": 0,
        "student_returned_tokens_sum": 0,
        "student_returned_tokens_max": 0,
        "student_return_logprob_chunks": 0,
        "student_worker_hash": "",
        "student_cached_tokens": 0,
        "student_prompt_tokens": 0,
        "student_cache_metric_chunks": 0,
```

Add these helpers near `record_student_route()` or before `build_and_submit_student_draft()`:

```python
def compute_json_payload_size(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


def _stable_url_hash(value: str | None) -> str:
    if not value:
        return ""
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:8]


def _extract_sglang_token_metrics(response: dict[str, Any]) -> dict[str, int]:
    meta = response.get("meta_info", {}) or {}
    return {
        "cached_tokens": int(meta.get("cached_tokens", meta.get("cached_token_num", 0)) or 0),
        "prompt_tokens": int(meta.get("prompt_tokens", meta.get("prompt_token_num", 0)) or 0),
    }


def record_student_runtime_attribution(
    stats: dict[str, Any],
    *,
    route: StudentDraftGenerateRoute,
    payload: dict[str, Any],
    response: dict[str, Any],
    response_parse_ms: float,
    input_ids_len: int,
    draft_len: int,
    returned_tokens: int,
    return_logprob: bool,
) -> None:
    payload_bytes = compute_json_payload_size(payload)
    response_bytes = compute_json_payload_size(response)
    stats["student_payload_bytes_sum"] += payload_bytes
    stats["student_payload_bytes_max"] = max(int(stats.get("student_payload_bytes_max", 0) or 0), payload_bytes)
    stats["student_response_bytes_sum"] += response_bytes
    stats["student_response_bytes_max"] = max(int(stats.get("student_response_bytes_max", 0) or 0), response_bytes)
    stats["student_response_parse_ms_sum"] += float(response_parse_ms)
    stats["student_response_parse_ms_max"] = max(
        float(stats.get("student_response_parse_ms_max", 0.0) or 0.0), float(response_parse_ms)
    )
    stats["student_input_ids_len_sum"] += int(input_ids_len)
    stats["student_input_ids_len_max"] = max(int(stats.get("student_input_ids_len_max", 0) or 0), int(input_ids_len))
    stats["student_returned_tokens_sum"] += int(returned_tokens)
    stats["student_returned_tokens_max"] = max(
        int(stats.get("student_returned_tokens_max", 0) or 0), int(returned_tokens)
    )
    if return_logprob:
        stats["student_return_logprob_chunks"] += 1
    if route.worker_url:
        stats["student_worker_hash"] = _stable_url_hash(route.worker_url)
    token_metrics = _extract_sglang_token_metrics(response)
    if token_metrics["cached_tokens"] or token_metrics["prompt_tokens"]:
        stats["student_cached_tokens"] += token_metrics["cached_tokens"]
        stats["student_prompt_tokens"] += token_metrics["prompt_tokens"]
        stats["student_cache_metric_chunks"] += 1
```

- [ ] **Step 4: Run tests and verify GREEN**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_compute_json_payload_size_handles_basic_payload tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_record_student_runtime_attribution_updates_compact_stats -q
```

Expected: PASS.

---

### Task 2: Wire student attribution into draft submission

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

- [ ] **Step 1: Write failing integration-style unit test**

Append this test to `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`:

```python
@pytest.mark.asyncio
async def test_build_and_submit_student_draft_records_runtime_attribution():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(2)

    async def post_fn(url, payload, headers=None):
        return {
            "output_ids": [7, 8],
            "meta_info": {
                "cached_tokens": 4,
                "prompt_tokens": 6,
                "output_token_logprobs": [(-0.1, 7), (-0.2, 8)],
            },
        }

    draft_request = await module.build_and_submit_student_draft(
        args=Namespace(tgsopd_step_timeout_ms=30000),
        post_fn=post_fn,
        ch=object(),
        stats=stats,
        student_url="http://worker-a:30000/generate",
        router_student_url="http://router:30000/generate",
        student_route=module.StudentDraftGenerateRoute(
            url="http://worker-a:30000/generate",
            mode="direct_worker",
            worker_url="http://worker-a:30000",
        ),
        student_headers={"X-SMG-Routing-Key": "req-attr"},
        req_id="req-attr",
        start_step=0,
        prefix_ids=[1, 2, 3, 4],
        current_draft_len=2,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
        submit_to_teacher=False,
    )

    assert draft_request["candidate_token_ids"] == [7, 8]
    assert stats["student_payload_bytes_sum"] > 0
    assert stats["student_response_bytes_sum"] > 0
    assert stats["student_input_ids_len_sum"] == 4
    assert stats["student_returned_tokens_sum"] == 2
    assert stats["student_return_logprob_chunks"] == 1
    assert stats["student_cached_tokens"] == 4
    assert stats["student_prompt_tokens"] == 6
```

- [ ] **Step 2: Run test and verify RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_build_and_submit_student_draft_records_runtime_attribution -q
```

Expected: FAIL because `build_and_submit_student_draft()` does not call `record_student_runtime_attribution()` yet.

- [ ] **Step 3: Wire helper into `build_and_submit_student_draft()`**

In `build_and_submit_student_draft()` after `student_logprob_parse_ms` is computed, add:

```python
    record_student_runtime_attribution(
        stats,
        route=student_route,
        payload=draft_payload,
        response=student_response,
        response_parse_ms=student_parse_ms + student_logprob_parse_ms,
        input_ids_len=len(prefix_ids),
        draft_len=current_draft_len,
        returned_tokens=len(candidate_token_ids),
        return_logprob=bool(draft_payload.get("return_logprob", False)),
    )
```

- [ ] **Step 4: Run test and verify GREEN**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_build_and_submit_student_draft_records_runtime_attribution -q
```

Expected: PASS.

---

### Task 3: Add teacher verify payload/parse attribution

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_teacher_verify.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py`

- [ ] **Step 1: Write failing tests for teacher attribution**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py`:

```python
def test_compute_teacher_json_payload_size_handles_basic_payload():
    from relax.algorithms.tgsopd.zmq_draft_teacher_verify import compute_teacher_json_payload_size

    assert compute_teacher_json_payload_size({"input_ids": [1, 2, 3]}) > 0
    assert compute_teacher_json_payload_size(None) == 0


@pytest.mark.asyncio
async def test_forced_replay_topk_reports_payload_response_and_parse_ms(monkeypatch):
    import relax.algorithms.tgsopd.zmq_draft_teacher_verify as module

    class ResponseStub:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "meta_info": {
                    "input_top_logprobs_token_ids": [[[1, 2], [3, 4]][0], [5, 6]],
                    "cached_tokens": 3,
                    "prompt_tokens": 5,
                }
            }

    class ClientStub:
        async def post(self, url, json):
            return ResponseStub()

    topk_rows, _, metrics = await module.forced_replay_topk(
        ClientStub(),
        "http://teacher:30000",
        prefix_ids=[1, 2, 3],
        draft_token_ids=[4, 5],
        top_k=2,
        ids_only=True,
    )

    assert topk_rows == [[1, 2], [5, 6]]
    assert metrics["teacher_payload_bytes"] > 0
    assert metrics["teacher_response_bytes"] > 0
    assert metrics["teacher_response_parse_ms"] >= 0.0
    assert metrics["teacher_forced_replay_input_len"] == 5
    assert metrics["teacher_topk_rows"] == 2
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py::test_compute_teacher_json_payload_size_handles_basic_payload tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py::test_forced_replay_topk_reports_payload_response_and_parse_ms -q
```

Expected: FAIL because `compute_teacher_json_payload_size` and new metrics do not exist.

- [ ] **Step 3: Implement teacher attribution**

In `relax/algorithms/tgsopd/zmq_draft_teacher_verify.py`, add import:

```python
import json
```

Add helper near `build_teacher_replay_payload()`:

```python
def compute_teacher_json_payload_size(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return 0
```

Update `forced_replay_topk()` so JSON parse time and payload/response size are measured explicitly:

```python
    payload = build_teacher_replay_payload(prefix_ids, draft_token_ids, top_k, ids_only=ids_only)
    teacher_start = time.perf_counter()
    response = await client.post(teacher_url.rstrip("/") + "/generate", json=payload)
    response.raise_for_status()
    parse_start = time.perf_counter()
    response_json = response.json()
    teacher_response_parse_ms = (time.perf_counter() - parse_start) * 1000.0
    teacher_http_ms = (time.perf_counter() - teacher_start) * 1000.0
    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(
        response_json, draft_len=len(draft_token_ids), top_k=top_k
    )
    metrics: dict[str, Any] = extract_teacher_cache_metrics(response_json)
    metrics.update(extract_teacher_ids_only_metrics(payload, response_json))
    metrics["teacher_http_ms"] = teacher_http_ms
    metrics["teacher_payload_bytes"] = compute_teacher_json_payload_size(payload)
    metrics["teacher_response_bytes"] = compute_teacher_json_payload_size(response_json)
    metrics["teacher_response_parse_ms"] = teacher_response_parse_ms
    metrics["teacher_forced_replay_input_len"] = len(prefix_ids) + len(draft_token_ids)
    metrics["teacher_topk_rows"] = len(topk_rows)
    return topk_rows, logprob_rows, metrics
```

Remove the now-unused call to `post_teacher_generate()` from this function, but keep `post_teacher_generate()` defined for existing callers/tests.

- [ ] **Step 4: Run tests and verify GREEN**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py::test_compute_teacher_json_payload_size_handles_basic_payload tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py::test_forced_replay_topk_reports_payload_response_and_parse_ms -q
```

Expected: PASS.

---

### Task 4: Propagate teacher attribution into existing ZMQ draft stats

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

- [ ] **Step 1: Write failing test for teacher attribution aggregation**

Append this test to `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`:

```python
def test_record_zmq_draft_latency_aggregates_teacher_attribution_metrics():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(4)

    module.record_zmq_draft_latency(
        stats,
        teacher_replay_ms=12.0,
        teacher_metrics={
            "teacher_payload_bytes": 100,
            "teacher_response_bytes": 200,
            "teacher_response_parse_ms": 3.5,
            "teacher_forced_replay_input_len": 9,
            "teacher_topk_rows": 4,
        },
    )

    assert stats["teacher_payload_bytes_sum"] == 100
    assert stats["teacher_response_bytes_sum"] == 200
    assert stats["teacher_response_parse_ms_sum"] == 3.5
    assert stats["teacher_forced_replay_input_len_sum"] == 9
    assert stats["teacher_topk_rows_sum"] == 4
```

- [ ] **Step 2: Run test and verify RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_record_zmq_draft_latency_aggregates_teacher_attribution_metrics -q
```

Expected: FAIL because `record_zmq_draft_latency()` has no `teacher_metrics` argument and stats keys do not exist.

- [ ] **Step 3: Extend stats and aggregation**

In `init_zmq_draft_stats()`, add:

```python
        "teacher_payload_bytes_sum": 0,
        "teacher_payload_bytes_max": 0,
        "teacher_response_bytes_sum": 0,
        "teacher_response_bytes_max": 0,
        "teacher_response_parse_ms_sum": 0.0,
        "teacher_response_parse_ms_max": 0.0,
        "teacher_forced_replay_input_len_sum": 0,
        "teacher_forced_replay_input_len_max": 0,
        "teacher_topk_rows_sum": 0,
        "teacher_topk_rows_max": 0,
```

Change `record_zmq_draft_latency()` signature to include:

```python
    teacher_metrics: dict[str, Any] | None = None,
```

Inside `record_zmq_draft_latency()`, after existing teacher/cache metric aggregation, add:

```python
    if teacher_metrics:
        payload_bytes = int(teacher_metrics.get("teacher_payload_bytes", 0) or 0)
        response_bytes = int(teacher_metrics.get("teacher_response_bytes", 0) or 0)
        response_parse_ms = float(teacher_metrics.get("teacher_response_parse_ms", 0.0) or 0.0)
        forced_input_len = int(teacher_metrics.get("teacher_forced_replay_input_len", 0) or 0)
        topk_rows = int(teacher_metrics.get("teacher_topk_rows", 0) or 0)
        stats["teacher_payload_bytes_sum"] += payload_bytes
        stats["teacher_payload_bytes_max"] = max(int(stats.get("teacher_payload_bytes_max", 0) or 0), payload_bytes)
        stats["teacher_response_bytes_sum"] += response_bytes
        stats["teacher_response_bytes_max"] = max(int(stats.get("teacher_response_bytes_max", 0) or 0), response_bytes)
        stats["teacher_response_parse_ms_sum"] += response_parse_ms
        stats["teacher_response_parse_ms_max"] = max(
            float(stats.get("teacher_response_parse_ms_max", 0.0) or 0.0), response_parse_ms
        )
        stats["teacher_forced_replay_input_len_sum"] += forced_input_len
        stats["teacher_forced_replay_input_len_max"] = max(
            int(stats.get("teacher_forced_replay_input_len_max", 0) or 0), forced_input_len
        )
        stats["teacher_topk_rows_sum"] += topk_rows
        stats["teacher_topk_rows_max"] = max(int(stats.get("teacher_topk_rows_max", 0) or 0), topk_rows)
```

Find the existing call site where teacher draft metrics are passed to `record_zmq_draft_latency()` in `generate_zmq_draft_verify_tgsopd()`. Pass the full teacher metrics dict as `teacher_metrics=...` in addition to existing `cache_metrics=...`.

- [ ] **Step 4: Run test and targeted existing tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_record_zmq_draft_latency_aggregates_teacher_attribution_metrics -q
```

Expected: PASS.

Then run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py -q
```

Expected: PASS.

---

### Task 5: Add per-sample straggler summary helper

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

- [ ] **Step 1: Write failing test for straggler summary**

Append this test:

```python
def test_build_tgsopd_straggler_summary_reports_cost_and_slowest_chunk():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(4)
    stats.update(
        {
            "accepted_tokens": 5,
            "recovery_tokens": 1,
            "student_http_ms_sum": 120.0,
            "teacher_replay_ms_sum": 60.0,
            "student_response_parse_ms_sum": 4.0,
            "teacher_response_parse_ms_sum": 6.0,
            "recovery_ms_sum": 10.0,
            "chunks": 2,
            "recovery_chunks": 1,
        }
    )
    chunk_traces = [
        {"chunk_id": 0, "chunk_elapsed_ms": 20.0, "worker_url": "http://worker-a:30000", "route_mode": "direct_worker", "draft_len": 4, "recovered": False},
        {"chunk_id": 1, "chunk_elapsed_ms": 90.0, "worker_url": "http://worker-b:30000", "route_mode": "direct_worker", "draft_len": 2, "recovered": True},
    ]

    summary = module.build_tgsopd_straggler_summary(stats, chunk_traces)

    assert summary["cost_per_progress_token"] == pytest.approx((120.0 + 60.0 + 4.0 + 6.0 + 10.0) / 6.0)
    assert summary["slowest_chunk_id"] == 1
    assert summary["slowest_chunk_route_mode"] == "direct_worker"
    assert summary["slowest_chunk_draft_len"] == 2
    assert summary["slowest_chunk_recovered"] is True
    assert summary["slowest_chunk_worker_hash"]
```

- [ ] **Step 2: Run test and verify RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_build_tgsopd_straggler_summary_reports_cost_and_slowest_chunk -q
```

Expected: FAIL because `build_tgsopd_straggler_summary` does not exist.

- [ ] **Step 3: Implement straggler summary helper**

Add to `zmq_draft_verify_generate.py` near finalize helpers:

```python
def build_tgsopd_straggler_summary(stats: dict[str, Any], chunk_traces: list[dict[str, Any]]) -> dict[str, Any]:
    progressed_tokens = int(stats.get("accepted_tokens", 0) or 0) + int(stats.get("recovery_tokens", 0) or 0)
    total_cost_ms = (
        float(stats.get("student_http_ms_sum", 0.0) or 0.0)
        + float(stats.get("teacher_replay_ms_sum", 0.0) or 0.0)
        + float(stats.get("student_response_parse_ms_sum", 0.0) or 0.0)
        + float(stats.get("teacher_response_parse_ms_sum", 0.0) or 0.0)
        + float(stats.get("recovery_ms_sum", 0.0) or 0.0)
    )
    slowest_chunk = max(chunk_traces, key=lambda item: float(item.get("chunk_elapsed_ms", 0.0) or 0.0), default={})
    return {
        "cost_per_progress_token": total_cost_ms / max(1, progressed_tokens),
        "slowest_chunk_id": int(slowest_chunk.get("chunk_id", -1)),
        "slowest_chunk_worker_hash": _stable_url_hash(str(slowest_chunk.get("worker_url", "") or "")),
        "slowest_chunk_route_mode": str(slowest_chunk.get("route_mode", "") or ""),
        "slowest_chunk_draft_len": int(slowest_chunk.get("draft_len", 0) or 0),
        "slowest_chunk_recovered": bool(slowest_chunk.get("recovered", False)),
    }
```

- [ ] **Step 4: Run test and verify GREEN**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_build_tgsopd_straggler_summary_reports_cost_and_slowest_chunk -q
```

Expected: PASS.

---

### Task 6: Attach straggler summary to final stats and sample metadata

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`

- [ ] **Step 1: Write failing test for final metadata**

Append this test:

```python
def test_finalize_tgsopd_critical_path_trace_attaches_straggler_summary():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    sample = type("SampleStub", (), {"metadata": {}})()
    stats = module.init_zmq_draft_stats(2)
    stats.update({"accepted_tokens": 2, "student_http_ms_sum": 20.0, "teacher_replay_ms_sum": 10.0})
    trace = new_sample_trace(req_id="req-straggler", sample_index=0, started_at_ms=0.0)
    record_chunk_trace(
        trace,
        chunk_id=0,
        start_step=0,
        worker_url="http://worker-a:30000",
        route_mode="direct_worker",
        draft_len=2,
        drafted_tokens=2,
        accepted_tokens=2,
        recovered=False,
        chunk_start_ms=0.0,
        student_http_start_ms=0.0,
        student_http_end_ms=20.0,
        teacher_wait_start_ms=20.0,
        teacher_wait_end_ms=30.0,
        recovery_start_ms=None,
        recovery_end_ms=None,
        chunk_end_ms=35.0,
        active_samples_at_start=6,
        active_samples_at_end=5,
    )

    module.finalize_tgsopd_critical_path_trace(sample, stats, trace, completed_at_ms=35.0)

    summary = sample.metadata["tgsopd_straggler_summary"]
    assert summary["cost_per_progress_token"] == pytest.approx(15.0)
    assert stats["straggler_cost_per_progress_token"] == pytest.approx(15.0)
    assert stats["straggler_slowest_chunk_id"] == 0
```

- [ ] **Step 2: Run test and verify RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_finalize_tgsopd_critical_path_trace_attaches_straggler_summary -q
```

Expected: FAIL because finalize does not attach `tgsopd_straggler_summary`.

- [ ] **Step 3: Update finalization**

In `finalize_tgsopd_critical_path_trace()`, after `summary = finalize_sample_trace(...)` and after metadata is ensured, add:

```python
    straggler_summary = build_tgsopd_straggler_summary(stats, summary.get("chunk_traces", []))
    metadata["tgsopd_straggler_summary"] = straggler_summary
    for key, value in straggler_summary.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            stats[f"straggler_{key}"] = value
```

Make sure this does not remove the existing `metadata["tgsopd_critical_path"]` write or existing `critical_path_*` stats.

- [ ] **Step 4: Run test and verify GREEN**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py::test_finalize_tgsopd_critical_path_trace_attaches_straggler_summary -q
```

Expected: PASS.

---

### Task 7: Add reusable stateful session microbench helpers

**Files:**
- Modify: `relax/algorithms/tgsopd/stateful_session.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`

- [ ] **Step 1: Write failing tests for microbench helpers**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`:

```python
@pytest.mark.asyncio
async def test_measure_stateless_generate_once_returns_latency_and_sizes():
    from relax.algorithms.tgsopd.stateful_session import measure_stateless_generate_once

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"output_ids": [1, 2], "meta_info": {"completion_tokens": 2}}

    result = await measure_stateless_generate_once(
        worker_url="http://worker-a:30000",
        post_fn=fake_post,
        prefix_ids=[10, 11],
        current_draft_len=2,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )

    assert result["ok"] is True
    assert result["mode"] == "stateless_generate"
    assert result["latency_ms"] >= 0.0
    assert result["payload_bytes"] > 0
    assert result["response_bytes"] > 0
    assert result["returned_tokens"] == 2
    assert calls[0][0] == "http://worker-a:30000/generate"


@pytest.mark.asyncio
async def test_measure_stateful_session_once_reports_unsupported_create_failure():
    from relax.algorithms.tgsopd.stateful_session import measure_stateful_session_once

    async def fake_post(url, payload, headers=None):
        if url.endswith("/tgsopd_session_create"):
            return {"success": False, "message": "unavailable", "reasons": ["missing endpoint"]}
        raise AssertionError(f"unexpected url {url}")

    result = await measure_stateful_session_once(
        worker_url="http://worker-a:30000",
        post_fn=fake_post,
        session_id="sess-missing",
        prefix_ids=[10, 11],
        current_draft_len=2,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )

    assert result["ok"] is False
    assert result["mode"] == "stateful_session"
    assert "missing endpoint" in result["error"]
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py::test_measure_stateless_generate_once_returns_latency_and_sizes tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py::test_measure_stateful_session_once_reports_unsupported_create_failure -q
```

Expected: FAIL because helpers do not exist.

- [ ] **Step 3: Implement helpers**

In `stateful_session.py`, add imports:

```python
import json
import time
```

Add helper functions after `unwrap_tgsopd_session_generate_response()`:

```python
def _json_payload_size(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


def build_stateless_generate_payload(
    *,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
) -> dict[str, Any]:
    return {
        "input_ids": [int(x) for x in prefix_ids],
        "sampling_params": {
            "max_new_tokens": int(current_draft_len),
            "temperature": float(sampling_params.get("temperature", 1.0)),
            "top_p": float(sampling_params.get("top_p", 1.0)),
            "top_k": int(sampling_params.get("top_k", -1)),
        },
        "return_logprob": True,
    }


async def measure_stateless_generate_once(
    *,
    worker_url: str,
    post_fn: Any,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
) -> dict[str, Any]:
    payload = build_stateless_generate_payload(
        prefix_ids=prefix_ids,
        current_draft_len=current_draft_len,
        sampling_params=sampling_params,
    )
    start = time.perf_counter()
    response = await post_fn(f"{worker_url.rstrip('/')}/generate", payload, headers=None)
    latency_ms = (time.perf_counter() - start) * 1000.0
    output_ids = response.get("output_ids", []) if isinstance(response, dict) else []
    return {
        "ok": True,
        "mode": "stateless_generate",
        "latency_ms": latency_ms,
        "payload_bytes": _json_payload_size(payload),
        "response_bytes": _json_payload_size(response),
        "returned_tokens": len(output_ids or []),
    }


async def measure_stateful_session_once(
    *,
    worker_url: str,
    post_fn: Any,
    session_id: str,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        client = await create_tgsopd_stateful_session(worker_url, post_fn, session_id=session_id)
        output = await generate_tgsopd_stateful_session(
            client,
            post_fn,
            prefix_ids=prefix_ids,
            current_draft_len=current_draft_len,
            sampling_params=sampling_params,
        )
        await close_tgsopd_stateful_session(client, post_fn)
    except Exception as exc:
        return {
            "ok": False,
            "mode": "stateful_session",
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "error": str(exc),
        }
    latency_ms = (time.perf_counter() - start) * 1000.0
    output_ids = output.get("output_ids", []) if isinstance(output, dict) else []
    return {
        "ok": True,
        "mode": "stateful_session",
        "latency_ms": latency_ms,
        "payload_bytes": 0,
        "response_bytes": _json_payload_size(output),
        "returned_tokens": len(output_ids or []),
    }
```

- [ ] **Step 4: Run tests and verify GREEN**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py::test_measure_stateless_generate_once_returns_latency_and_sizes tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py::test_measure_stateful_session_once_reports_unsupported_create_failure -q
```

Expected: PASS.

---

### Task 8: Add standalone SGLang stateful session microbench script

**Files:**
- Create: `examples/tgsopd/bench_stateful_session.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`

- [ ] **Step 1: Write failing import/smoke test for script parser**

Append this test to `tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py`:

```python
def test_bench_stateful_session_parse_args_defaults():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[3] / "examples" / "tgsopd" / "bench_stateful_session.py"
    spec = importlib.util.spec_from_file_location("bench_stateful_session", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    args = module.parse_args(["--worker-url", "http://worker-a:30000", "--input-ids", "1,2,3"])

    assert args.worker_url == "http://worker-a:30000"
    assert args.input_ids == "1,2,3"
    assert args.draft_len == 32
    assert args.repeat == 3
```

- [ ] **Step 2: Run test and verify RED**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py::test_bench_stateful_session_parse_args_defaults -q
```

Expected: FAIL because `examples/tgsopd/bench_stateful_session.py` does not exist.

- [ ] **Step 3: Create script**

Create `examples/tgsopd/bench_stateful_session.py`:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Microbench stateless direct-worker generate vs TGSOPD stateful session generate."""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

import httpx

from relax.algorithms.tgsopd.stateful_session import (
    measure_stateful_session_once,
    measure_stateless_generate_once,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-url", required=True, help="SGLang worker base URL, e.g. http://127.0.0.1:30000")
    parser.add_argument("--input-ids", required=True, help="Comma-separated token ids, e.g. 1,2,3")
    parser.add_argument("--draft-len", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    return parser.parse_args(argv)


def parse_input_ids(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def summarize(results: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    selected = [item for item in results if item.get("mode") == mode]
    ok_items = [item for item in selected if item.get("ok")]
    latencies = [float(item.get("latency_ms", 0.0) or 0.0) for item in ok_items]
    return {
        "mode": mode,
        "count": len(selected),
        "ok_count": len(ok_items),
        "latency_ms_mean": sum(latencies) / len(latencies) if latencies else 0.0,
        "latency_ms_max": max(latencies) if latencies else 0.0,
        "errors": [str(item.get("error")) for item in selected if not item.get("ok")],
    }


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    timeout = httpx.Timeout(timeout=max(float(args.timeout_ms) / 1000.0, 0.001))
    sampling_params = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k}
    prefix_ids = parse_input_ids(args.input_ids)
    results: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        async def post_fn(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()

        for index in range(max(1, int(args.repeat))):
            results.append(
                await measure_stateless_generate_once(
                    worker_url=args.worker_url,
                    post_fn=post_fn,
                    prefix_ids=prefix_ids,
                    current_draft_len=args.draft_len,
                    sampling_params=sampling_params,
                )
            )
            results.append(
                await measure_stateful_session_once(
                    worker_url=args.worker_url,
                    post_fn=post_fn,
                    session_id=f"tgsopd-bench-{index}",
                    prefix_ids=prefix_ids,
                    current_draft_len=args.draft_len,
                    sampling_params=sampling_params,
                )
            )

    return {
        "worker_url": args.worker_url,
        "draft_len": args.draft_len,
        "repeat": args.repeat,
        "stateless": summarize(results, "stateless_generate"),
        "stateful": summarize(results, "stateful_session"),
        "results": results,
    }


def main() -> None:
    args = parse_args()
    print(json.dumps(asyncio.run(async_main(args)), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run parser test and compile script**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py::test_bench_stateful_session_parse_args_defaults -q
python -m py_compile examples/tgsopd/bench_stateful_session.py
```

Expected: PASS and compile exit code 0.

---

### Task 9: Run focused regression suite

**Files:**
- No new edits unless tests fail.

- [ ] **Step 1: Run focused TGSOPD tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py \
  tests/algorithms/tgsopd/test_zmq_draft_teacher_verify.py \
  tests/algorithms/tgsopd/test_zmq_draft_stateful_session.py \
  tests/engine/rollout/test_tgsopd_tail_async.py \
  -q
```

Expected: all selected tests PASS.

- [ ] **Step 2: Run syntax and whitespace checks**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m py_compile \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py \
  relax/algorithms/tgsopd/zmq_draft_teacher_verify.py \
  relax/algorithms/tgsopd/stateful_session.py \
  examples/tgsopd/bench_stateful_session.py && \
  git diff --check
```

Expected: exit code 0 and no output from `git diff --check`.

- [ ] **Step 3: Do not commit**

Because the user explicitly requested temporary no-commit workflow, stop after verification and report changed files and test evidence. Do not run `git commit`.

---

## Self-Review Checklist

- Spec coverage:
  - Phase 0 student attribution: Tasks 1–2.
  - Phase 0 teacher attribution: Tasks 3–4.
  - Phase 0 straggler summary: Tasks 5–6.
  - Phase 1B stateful session microbench: Tasks 7–8.
  - Verification: Task 9.
  - Phase 1A optimization slot is intentionally not implemented before attribution data, matching the spec's decision rule.

- Placeholder scan:
  - No unresolved placeholder markers or unspecified test steps.

- Type consistency:
  - Student helper names are consistent: `compute_json_payload_size`, `record_student_runtime_attribution`, `build_tgsopd_straggler_summary`.
  - Teacher helper name is consistent: `compute_teacher_json_payload_size`.
  - Session helper names are consistent: `measure_stateless_generate_once`, `measure_stateful_session_once`.

- User constraint:
  - The plan omits commit commands because the user asked not to commit right now.
