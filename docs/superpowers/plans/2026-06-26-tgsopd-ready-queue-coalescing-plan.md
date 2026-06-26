# TGSOPD Ready-Queue Coalescing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在保留 direct-worker sticky/cache 的前提下，让 TGSOPD student draft ready chunks 按 worker URL 低延迟 micro-batch，从而验证能否降低 `student_http_ms_per_chunk`、`train_wait_time` 和 warm `step_time`。

**Architecture:** 复用现有 `StudentDraftCoalescer`，新增 lane key 策略配置。默认保持 `(url, routing_key)` 隔离；实验模式 `url` 使用 `(url, None)` 作为 lane key，让同一个 direct worker URL 下不同 routing key、不同 sample stage 的 ready chunks 可以合批。现有 `batch` mode、fallback-to-single、rid-based response split 继续复用。

**Tech Stack:** Python 3.10+、asyncio、pytest、Ray/SGLang logs、Relax TGSOPD legacy-zmq outer-http path。

## Global Constraints

- 只修改 `Relax/` 子仓库内 TGSOPD direct-worker/coalescing 相关文件。
- 遵循最小改动原则；不重构 rollout/controller/service 逻辑。
- 不新增第三方依赖。
- Relax Python 文件必须保留 copyright header：`# Copyright (c) 2026 Relax Authors. All Rights Reserved.`
- 使用现有 logging/metrics 风格，不新增 print。
- 默认行为必须保持兼容：未设置新参数时 coalescer 仍按 routing key 隔离。
- benchmark 结论必须以 `step_time` / `train_wait_time` 为主，不以 token throughput 单独判断。

---

## File Structure

- Modify: `relax/algorithms/tgsopd/zmq_draft_student_coalescer.py`
  - Add lane-key mode parsing and lane-key computation.
  - Extend `StudentDraftCoalescer.__init__` with `lane_key_mode: str = "routing"`.
  - Keep default behavior unchanged.

- Modify: `relax/algorithms/tgsopd/arguments.py`
  - Add CLI flag `--tgsopd-zmq-draft-coalesce-lane-key` with choices `routing`, `url`.

- Test: `tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py`
  - Add tests for URL lane batching across different routing keys.
  - Add tests for URL lane isolation across different worker URLs.
  - Add tests that default routing mode still separates routing keys.

- Create: `examples/tgsopd/analyze_sglang_batching.py`
  - Parse SGLang `Prefill batch` / `Decode batch` lines, including `[repeated Nx across cluster]`.
  - Print histograms for `#new-seq`, `#running-req`, and `#queue-req`.

- Modify: `docs/superpowers/specs/2026-06-26-tgsopd-ready-queue-coalescing-design.md`
  - If implementation finds one concrete behavior that differs from the design, update this spec in the final task. Do not update it during code tasks unless needed.

---

### Task 1: Add lane-key mode to StudentDraftCoalescer

**Files:**
- Modify: `relax/algorithms/tgsopd/zmq_draft_student_coalescer.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py`

**Interfaces:**
- Consumes: existing `StudentDraftCoalescer.submit(url, payload, headers, req_id, start_step, routing_key=None, timeout_ms=None)`.
- Produces: `StudentDraftCoalescer(..., lane_key_mode="routing" | "url")`.
- Produces: `get_student_draft_coalescer(args, post_fn)` reads `args.tgsopd_zmq_draft_coalesce_lane_key` or env `TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY`.

- [ ] **Step 1: Add failing tests for URL lane mode**

Append these tests to `tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py`:

```python
@pytest.mark.asyncio
async def test_student_draft_coalescer_url_lane_batches_different_routing_keys():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"url": url, "payload": payload, "headers": headers})
        return [
            {"rid": "req-1:draft:0", "text": "a"},
            {"rid": "req-2:draft:0", "text": "b"},
        ]

    coalescer = StudentDraftCoalescer(
        post_fn=fake_post,
        window_ms=20,
        max_batch_size=8,
        max_inflight=4,
        mode="batch",
        lane_key_mode="url",
    )

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [1, 2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [3, 4],
                "sampling_params": {"max_new_tokens": 8},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 1
    assert calls[0]["url"] == "http://worker-0/generate"
    assert calls[0]["payload"]["rid"] == ["req-1:draft:0", "req-2:draft:0"]
    assert [result.response["text"] for result in results] == ["a", "b"]
    assert {result.flush_size for result in results} == {2}
    assert {result.mode for result in results} == {"batch"}


@pytest.mark.asyncio
async def test_student_draft_coalescer_url_lane_keeps_worker_urls_separate():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"url": url, "payload": payload})
        return [{"rid": payload["rid"][0], "url": url}]

    coalescer = StudentDraftCoalescer(
        post_fn=fake_post,
        window_ms=20,
        max_batch_size=8,
        max_inflight=4,
        mode="batch",
        lane_key_mode="url",
    )

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker-1/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 2
    assert {call["url"] for call in calls} == {"http://worker-0/generate", "http://worker-1/generate"}
    assert [result.flush_size for result in results] == [1, 1]
    assert [result.response["url"] for result in results] == [
        "http://worker-0/generate",
        "http://worker-1/generate",
    ]


@pytest.mark.asyncio
async def test_student_draft_coalescer_default_routing_lane_still_separates_routing_keys():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"payload": payload, "headers": headers})
        return [{"rid": payload["rid"][0], "routing": headers["X-SMG-Routing-Key"]}]

    coalescer = StudentDraftCoalescer(
        post_fn=fake_post,
        window_ms=20,
        max_batch_size=8,
        max_inflight=4,
        mode="batch",
    )

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 2
    assert [result.flush_size for result in results] == [1, 1]
    assert [result.response["routing"] for result in results] == ["session-a", "session-b"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run from `/workspace/Relax`:

```bash
pytest tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py -q
```

Expected: failures with `TypeError: StudentDraftCoalescer.__init__() got an unexpected keyword argument 'lane_key_mode'` for the new URL-lane tests.

- [ ] **Step 3: Implement lane-key mode**

Modify `relax/algorithms/tgsopd/zmq_draft_student_coalescer.py`.

Add helper near `_get_int_config`:

```python
def _get_str_config(args: Namespace, attr: str, env_name: str, default: str) -> str:
    value = getattr(args, attr, None)
    if value is None:
        value = os.environ.get(env_name, default)
    return str(value or default)
```

Update `get_student_draft_coalescer` after `mode` parsing:

```python
    lane_key_mode = _get_str_config(
        args,
        "tgsopd_zmq_draft_coalesce_lane_key",
        "TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY",
        "routing",
    )
    if lane_key_mode not in {"routing", "url"}:
        raise ValueError(f"Unsupported TGSOPD student draft coalescer lane key mode: {lane_key_mode}")
```

Update the cache key:

```python
    key = (id(post_fn), max(0, window_ms), max(1, max_batch_size), max(1, max_inflight), mode, lane_key_mode)
```

Pass it into constructor:

```python
        coalescer = StudentDraftCoalescer(
            post_fn=post_fn,
            window_ms=window_ms,
            max_batch_size=max_batch_size,
            max_inflight=max_inflight,
            mode=mode,
            lane_key_mode=lane_key_mode,
        )
```

Update `StudentDraftCoalescer.__init__` signature and validation:

```python
    def __init__(
        self,
        post_fn: Callable[..., Awaitable[Any]],
        window_ms: int,
        max_batch_size: int,
        max_inflight: int,
        mode: str = "single",
        lane_key_mode: str = "routing",
    ) -> None:
        self._post_fn = post_fn
        self._window_s = max(0, window_ms) / 1000.0
        self._max_batch_size = max(1, max_batch_size)
        self._mode = str(mode or "single")
        if self._mode not in {"single", "batch"}:
            raise ValueError(f"Unsupported TGSOPD student draft coalescer mode: {self._mode}")
        self._lane_key_mode = str(lane_key_mode or "routing")
        if self._lane_key_mode not in {"routing", "url"}:
            raise ValueError(f"Unsupported TGSOPD student draft coalescer lane key mode: {self._lane_key_mode}")
        self._lanes: dict[tuple[str, str | None], _Lane] = {}
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(max(1, max_inflight))
```

Add method inside class before `submit`:

```python
    def _lane_key(self, request: StudentDraftRequest) -> tuple[str, str | None]:
        if self._lane_key_mode == "url":
            return (request.url, None)
        return (request.url, request.routing_key)
```

Replace in `submit`:

```python
        lane_key = (url, routing_key)
```

with:

```python
        lane_key = self._lane_key(request)
```

- [ ] **Step 4: Run coalescer tests**

Run:

```bash
pytest tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit Task 1**

Only if the user explicitly wants commits during implementation. Otherwise skip commit and report changed files.

Suggested commit command if authorized:

```bash
git add relax/algorithms/tgsopd/zmq_draft_student_coalescer.py tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py
git commit -m "feat(tgsopd): add URL-lane student draft coalescing"
```

---

### Task 2: Add CLI flag for lane-key mode

**Files:**
- Modify: `relax/algorithms/tgsopd/arguments.py`
- Test: `tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py`

**Interfaces:**
- Consumes: Task 1 `get_student_draft_coalescer(args, post_fn)` reads `args.tgsopd_zmq_draft_coalesce_lane_key`.
- Produces: argparse field `args.tgsopd_zmq_draft_coalesce_lane_key` with choices `routing`, `url` and default `routing`.

- [ ] **Step 1: Locate insertion point**

Use `relax/algorithms/tgsopd/arguments.py` around the existing draft flags. Insert the new argument after `--tgsopd-zmq-draft-stateful-session` or near other draft/coalescing-related flags. The file currently has `--tgsopd-zmq-draft-direct-worker` and `--tgsopd-zmq-draft-stateful-session` around lines 189-204.

- [ ] **Step 2: Add CLI argument**

Add this block in `add_tgsopd_arguments` after `--tgsopd-zmq-draft-stateful-session`:

```python
    group.add_argument(
        "--tgsopd-zmq-draft-coalesce-lane-key",
        type=str,
        choices=("routing", "url"),
        default="routing",
        help=(
            "Lane key used by the optional student draft coalescer. "
            "'routing' keeps the existing per routing-key isolation; 'url' batches ready chunks by "
            "student /generate URL, which enables per-direct-worker ready-queue micro-batching."
        ),
    )
```

- [ ] **Step 3: Add a focused config test**

Append this test to `tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py`:

```python
@pytest.mark.asyncio
async def test_get_student_draft_coalescer_uses_url_lane_from_args():
    from argparse import Namespace

    from relax.algorithms.tgsopd.zmq_draft_student_coalescer import get_student_draft_coalescer

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(payload)
        return [{"rid": rid} for rid in payload["rid"]]

    args = Namespace(
        tgsopd_zmq_draft_coalesce_mode="batch",
        tgsopd_zmq_draft_coalesce_window_ms=20,
        tgsopd_zmq_draft_coalesce_max_batch_size=8,
        tgsopd_zmq_draft_coalesce_max_inflight=4,
        tgsopd_zmq_draft_coalesce_lane_key="url",
    )
    coalescer = get_student_draft_coalescer(args, fake_post)

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 1
    assert calls[0]["rid"] == ["req-1:draft:0", "req-2:draft:0"]
    assert [result.response["rid"] for result in results] == ["req-1:draft:0", "req-2:draft:0"]
```

- [ ] **Step 4: Run tests**

Run:

```bash
pytest tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Check formatting for touched files**

Run:

```bash
ruff check relax/algorithms/tgsopd/zmq_draft_student_coalescer.py relax/algorithms/tgsopd/arguments.py tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py
ruff format --check relax/algorithms/tgsopd/zmq_draft_student_coalescer.py relax/algorithms/tgsopd/arguments.py tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py
```

Expected: both commands pass. If format check fails, run `ruff format` on exactly these three files and rerun checks.

- [ ] **Step 6: Commit Task 2**

Only if the user explicitly wants commits during implementation. Otherwise skip commit and report changed files.

Suggested commit command if authorized:

```bash
git add relax/algorithms/tgsopd/arguments.py tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py
git commit -m "feat(tgsopd): expose coalescer lane key option"
```

---

### Task 3: Add SGLang batching log analyzer

**Files:**
- Create: `examples/tgsopd/analyze_sglang_batching.py`

**Interfaces:**
- Consumes: one or more log file paths passed as positional args.
- Produces: text summary with prefill/decode effective counts and histograms, counting `[repeated Nx across cluster]` as `N + 1` occurrences.

- [ ] **Step 1: Create analyzer script**

Create `examples/tgsopd/analyze_sglang_batching.py` with this content:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path

_PREFILL_RE = re.compile(
    r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*?"
    r"#running-req: (\d+), #queue-req: (\d+)"
)
_DECODE_RE = re.compile(r"Decode batch, #running-req: (\d+), #token: (\d+).*?#queue-req: (\d+)")
_REPEATED_RE = re.compile(r"\[repeated (\d+)x across cluster\]")


def _line_multiplier(line: str) -> int:
    match = _REPEATED_RE.search(line)
    if match is None:
        return 1
    return int(match.group(1)) + 1


def analyze_files(paths: list[Path]) -> dict[str, collections.Counter[int]]:
    counters: dict[str, collections.Counter[int]] = {
        "prefill_new_seq": collections.Counter(),
        "prefill_running_req": collections.Counter(),
        "prefill_queue_req": collections.Counter(),
        "decode_running_req": collections.Counter(),
        "decode_queue_req": collections.Counter(),
    }
    for path in paths:
        with path.open(errors="ignore") as handle:
            for line in handle:
                multiplier = _line_multiplier(line)
                prefill = _PREFILL_RE.search(line)
                if prefill is not None:
                    new_seq, _new_token, _cached_token, running_req, queue_req = map(int, prefill.groups())
                    counters["prefill_new_seq"][new_seq] += multiplier
                    counters["prefill_running_req"][running_req] += multiplier
                    counters["prefill_queue_req"][queue_req] += multiplier
                    continue
                decode = _DECODE_RE.search(line)
                if decode is not None:
                    running_req, _token, queue_req = map(int, decode.groups())
                    counters["decode_running_req"][running_req] += multiplier
                    counters["decode_queue_req"][queue_req] += multiplier
    return counters


def _format_counter(counter: collections.Counter[int]) -> str:
    if not counter:
        return "none"
    return ", ".join(f"{key}:{counter[key]}" for key in sorted(counter))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize SGLang prefill/decode batching from Relax logs.")
    parser.add_argument("logs", nargs="+", type=Path, help="Log files to parse")
    args = parser.parse_args()

    counters = analyze_files(args.logs)
    prefill_total = sum(counters["prefill_new_seq"].values())
    decode_total = sum(counters["decode_running_req"].values())
    print(f"prefill_total={prefill_total}")
    print(f"prefill_new_seq={_format_counter(counters['prefill_new_seq'])}")
    print(f"prefill_running_req={_format_counter(counters['prefill_running_req'])}")
    print(f"prefill_queue_req={_format_counter(counters['prefill_queue_req'])}")
    print(f"decode_total={decode_total}")
    print(f"decode_running_req={_format_counter(counters['decode_running_req'])}")
    print(f"decode_queue_req={_format_counter(counters['decode_queue_req'])}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run analyzer on baseline log**

Run from `/workspace/Relax`:

```bash
python examples/tgsopd/analyze_sglang_batching.py ../logs/tgsopd/qwen3-1p7B-tgsopd-2026-06-26-09:41:26.log
```

Expected output includes:

```text
prefill_total=171
prefill_new_seq=1:170, 3:1
decode_total=60
decode_running_req=1:43, 2:2, 4:15
```

- [ ] **Step 3: Lint analyzer**

Run:

```bash
ruff check examples/tgsopd/analyze_sglang_batching.py
ruff format --check examples/tgsopd/analyze_sglang_batching.py
```

Expected: both pass.

- [ ] **Step 4: Commit Task 3**

Only if the user explicitly wants commits during implementation. Otherwise skip commit and report changed files.

Suggested commit command if authorized:

```bash
git add examples/tgsopd/analyze_sglang_batching.py
git commit -m "chore(tgsopd): add SGLang batching log analyzer"
```

---

### Task 4: Run local validation suite

**Files:**
- No code changes expected.

**Interfaces:**
- Consumes: Tasks 1-3 implementation.
- Produces: local evidence that coalescer unit tests and lint checks pass.

- [ ] **Step 1: Run targeted tests**

Run from `/workspace/Relax`:

```bash
pytest tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py -q
```

Expected: all tests pass.

- [ ] **Step 2: Run targeted ruff checks**

Run:

```bash
ruff check relax/algorithms/tgsopd/zmq_draft_student_coalescer.py relax/algorithms/tgsopd/arguments.py tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py examples/tgsopd/analyze_sglang_batching.py
ruff format --check relax/algorithms/tgsopd/zmq_draft_student_coalescer.py relax/algorithms/tgsopd/arguments.py tests/algorithms/tgsopd/test_zmq_draft_student_coalescer.py examples/tgsopd/analyze_sglang_batching.py
```

Expected: both commands pass.

- [ ] **Step 3: Run analyzer baseline sanity check**

Run:

```bash
python examples/tgsopd/analyze_sglang_batching.py ../logs/tgsopd/qwen3-1p7B-tgsopd-2026-06-26-09:41:26.log
```

Expected: output includes `prefill_new_seq=1:170, 3:1` and `decode_running_req=1:43, 2:2, 4:15`.

- [ ] **Step 4: Report local validation result**

Report exact command outputs. If any command fails, keep the task open and fix before running benchmark.

---

### Task 5: Benchmark primary experiment B

**Files:**
- No required code changes.
- Optional local shell invocation under `examples/tgsopd/start_all.sh` or existing benchmark wrapper.

**Interfaces:**
- Consumes: Tasks 1-4 completed.
- Produces: one benchmark log for `direct_worker=on + coalesce_lane_key=url + batch mode`.

- [ ] **Step 1: Confirm preflight topology**

Before launch, verify the run uses:

```text
direct_worker=on
coalescing=on
coalesce_mode=batch
coalesce_lane_key=url
max_batch_size=2
window_ms=2
max_inflight=4
```

The environment block for launch should include:

```bash
export TGSOPD_ZMQ_DRAFT_COALESCE_STUDENT=1
export TGSOPD_ZMQ_DRAFT_COALESCE_MODE=batch
export TGSOPD_ZMQ_DRAFT_COALESCE_LANE_KEY=url
export TGSOPD_ZMQ_DRAFT_COALESCE_MAX_BATCH_SIZE=2
export TGSOPD_ZMQ_DRAFT_COALESCE_WINDOW_MS=2
export TGSOPD_ZMQ_DRAFT_COALESCE_MAX_INFLIGHT=4
```

- [ ] **Step 2: Clean stale Ray Serve applications**

Run only in the intended Ray environment:

```bash
ray serve shutdown -y
```

Expected: command completes without leaving stale Serve deployments.

- [ ] **Step 3: Launch the same non-colocate TGSOPD profile**

Use the same script/profile that produced `raysubmit_Whem5KiQPhqKyXXp`, adding only the coalescer envs from Step 1. Keep these baseline knobs unchanged:

```text
colocate=False
fully_async=False
rollout-max-response-len=256
rollout-batch-size=6
global-batch-size=6
num-rollout=4
tgsopd-zmq-draft-direct-worker=True
```

Expected: job reaches at least warm step 3 and exits or is stopped after enough metrics are logged.

- [ ] **Step 4: Parse step metrics**

From the new training log, extract warm steps 1-3 for:

```text
perf/step_time
perf/train_wait_time
perf/train_get_data_time
perf/train_time
perf/update_weights_time
perf/wait_time_ratio
```

Expected: produce a small table comparing baseline vs experiment.

- [ ] **Step 5: Parse TGSOPD sample metrics**

From `[TGSOPD][zmq-draft]` lines, extract:

```text
coalesce_enabled
coalesce_mode
coalesce_q_ms
coalesce_batch_avg
coalesce_batch_max
physical_http_calls
coalesce_errors
student_http_ms_per_chunk
critical_path_student_http_ms
critical_path_teacher_wait_ms
critical_path_done_ms
verifier_queue_ms
coord_overhead_ms
critical_path_tail_le2_ms
```

Expected: `coalesce_enabled=True`, `coalesce_mode=batch`, and `coalesce_batch_avg > 1.0` for at least part of the run. If `coalesce_errors > 0`, include the exact count and fallback behavior.

- [ ] **Step 6: Parse SGLang batching histogram**

Run:

```bash
python examples/tgsopd/analyze_sglang_batching.py <NEW_LOG_PATH>
```

Expected success signal:

```text
prefill_new_seq contains values greater than 1 more often than baseline
```

Baseline is:

```text
prefill_new_seq=1:170, 3:1
decode_running_req=1:43, 2:2, 4:15
```

- [ ] **Step 7: Decide whether to continue to max_batch_size=3**

Continue only if all are true:

```text
student_http_ms_per_chunk decreases or stays flat
perf/step_time decreases or train_wait decreases
verifier_queue_ms and coord_overhead_ms do not grow enough to cancel student gains
coalesce_errors is zero or rare and fallback does not dominate
```

If these are false, stop and report that URL-lane batch mode is not yet a step-time win.

---

### Task 6: Optional benchmark variant C with max_batch_size=3

**Files:**
- No required code changes.

**Interfaces:**
- Consumes: Task 5 showed a positive or neutral result.
- Produces: second experiment log for `max_batch_size=3`.

- [ ] **Step 1: Launch variant C**

Use the same envs as Task 5 except:

```bash
export TGSOPD_ZMQ_DRAFT_COALESCE_MAX_BATCH_SIZE=3
export TGSOPD_ZMQ_DRAFT_COALESCE_WINDOW_MS=2
```

Expected: job reaches at least warm step 3.

- [ ] **Step 2: Parse metrics with the same commands as Task 5**

Use:

```bash
python examples/tgsopd/analyze_sglang_batching.py <NEW_LOG_PATH>
```

Extract the same step and TGSOPD metrics as Task 5.

- [ ] **Step 3: Compare B vs C**

Choose C only if it improves warm `step_time` over B without increasing teacher/control tail enough to hide student gains.

Report table columns:

```text
config
step_time_avg_1_3
train_wait_avg_1_3
student_http_ms_per_chunk_avg
coalesce_batch_avg
prefill_new_seq_hist
verifier_queue_ms_avg
coord_overhead_ms_avg
```

---

### Task 7: Direct-off contrast experiment D

**Files:**
- No required code changes.

**Interfaces:**
- Consumes: baseline and Task 5/6 results.
- Produces: direct-worker-off comparison log.

- [ ] **Step 1: Launch direct-off baseline**

Use the same non-colocate profile, but remove/disable:

```text
--tgsopd-zmq-draft-direct-worker
TGSOPD_ZMQ_DRAFT_DIRECT_WORKER
```

Also disable coalescing:

```bash
export TGSOPD_ZMQ_DRAFT_COALESCE_STUDENT=0
```

Expected: job reaches at least warm step 3.

- [ ] **Step 2: Parse the same metrics**

Run:

```bash
python examples/tgsopd/analyze_sglang_batching.py <DIRECT_OFF_LOG_PATH>
```

Extract step and TGSOPD metrics.

- [ ] **Step 3: Decide whether direct-off deserves further work**

Only consider direct-off further if:

```text
step_time improves over direct-on baseline
or prefill_new_seq improves strongly without student_http_ms_per_chunk regression
```

If direct-off has larger SGLang batches but worse `student_http_ms_per_chunk` or `step_time`, keep direct-worker as main path.

---

### Task 8: Final report and spec update

**Files:**
- Modify if needed: `docs/superpowers/specs/2026-06-26-tgsopd-ready-queue-coalescing-design.md`
- Create if desired: `docs/superpowers/specs/2026-06-26-tgsopd-ready-queue-coalescing-results.md`

**Interfaces:**
- Consumes: benchmark results from Tasks 5-7.
- Produces: final recommendation for mainline experiment direction.

- [ ] **Step 1: Create results summary**

Create `docs/superpowers/specs/2026-06-26-tgsopd-ready-queue-coalescing-results.md` with this structure and fill it with measured values:

```markdown
# TGSOPD Ready-Queue Coalescing Results

## Runs

| Config | Job | Log | Status |
|---|---|---|---|
| baseline direct-on coalescing-off | raysubmit_Whem5KiQPhqKyXXp | logs/tgsopd/qwen3-1p7B-tgsopd-2026-06-26-09:41:26.log | succeeded |
| direct-on url-lane batch2 | <job id> | <log path> | <status> |
| direct-on url-lane batch3 | <job id or skipped> | <log path or skipped> | <status> |
| direct-off coalescing-off | <job id or skipped> | <log path or skipped> | <status> |

## Warm Step Metrics

| Config | step_time avg | train_wait avg | train_time avg | update_weights avg | wait ratio avg |
|---|---:|---:|---:|---:|---:|
| baseline | 9.30 | 7.65 | 1.47 | 0.18 | 0.82 |
| direct-on url-lane batch2 | <value> | <value> | <value> | <value> | <value> |

## Student and Coalescer Metrics

| Config | student_http_ms_per_chunk | critical_path_student_http_ms | coalesce_batch_avg | coalesce_batch_max | physical_http_calls | coalesce_errors |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 165-200 | 1200-1500 | 0 | 0 | 0 | 0 |
| direct-on url-lane batch2 | <value> | <value> | <value> | <value> | <value> | <value> |

## SGLang Batch Histograms

```text
baseline:
prefill_new_seq=1:170, 3:1
decode_running_req=1:43, 2:2, 4:15

direct-on url-lane batch2:
<paste analyzer output>
```

## Recommendation

<state whether to keep direct-on url-lane coalescing, tune batch size/window, test direct-off further, or stop this line of work>
```

- [ ] **Step 2: Update design spec only if implementation differed**

If the implementation introduced behavior not in the design, update `docs/superpowers/specs/2026-06-26-tgsopd-ready-queue-coalescing-design.md` with the exact final behavior. If implementation followed the design, do not edit the spec.

- [ ] **Step 3: Run markdown formatting check if available**

Run:

```bash
ruff check docs/superpowers/specs/2026-06-26-tgsopd-ready-queue-coalescing-results.md
```

Expected: if `ruff` does not apply to Markdown, this command may report no Python files. In that case, visually inspect the Markdown table alignment.

- [ ] **Step 4: Report final recommendation**

Report:

```text
1. Whether coalescing reduced step_time.
2. Whether reduction came from student_http_ms_per_chunk, SGLang batch hist, or another metric.
3. Whether teacher/control path became the new bottleneck.
4. Whether to continue with batch_size/window tuning, direct-off, or stop.
```

---

## Self-Review

- Spec coverage: The plan implements the approved first target: direct-worker on + per-worker URL-lane ready-queue coalescing, then benchmark comparison. It includes direct-off only as contrast.
- Placeholder scan: No implementation step contains TBD/TODO/fill-in placeholders. Benchmark result values are intentionally collected during execution and represented as explicit `<value>` fields only inside the results document template to be filled by Task 8.
- Type consistency: `lane_key_mode` is consistently named in constructor, env/arg parsing, tests, and config. Accepted values are `routing` and `url`.
- Compatibility: Default remains `routing`, preserving existing routing-key isolation.
