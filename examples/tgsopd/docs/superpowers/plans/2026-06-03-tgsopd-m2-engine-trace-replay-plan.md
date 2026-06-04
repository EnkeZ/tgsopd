# TGSOPD M2.2 Engine Trace Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend M2 with an Engine-response-shaped teacher top-K trace adapter and offline constrained student replay, bridging pure fake-engine POC toward real SGLang `Engine.generate(return_logprob=True, top_logprobs_num=K)` output.

**Architecture:** Keep the existing pure `run_paired_decode` loop unchanged. Add a focused `engine_trace.py` module that parses SGLang `meta_info["output_top_logprobs"]` into teacher top-K token ids and replays student logits under that per-step trace using the existing `apply_teacher_topk_mask` helper.

**Tech Stack:** Python 3.12, dataclasses, PyTorch tensors, SGLang response `meta_info`, pytest.

---

## File Structure

- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_trace.py`
  - Responsibility: parse SGLang generate output top-logprob structures and run offline constrained student replay against a teacher top-K trace.
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`
  - Responsibility: export engine-trace APIs.
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_trace.py`
  - Responsibility: unit-test SGLang response parsing and trace-based constrained replay.

## Task 1: Add engine trace parsing tests

**Files:**
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_trace.py`

- [ ] **Step 1: Write failing tests**

Create tests that import `extract_output_topk_token_ids` and verify:

1. SGLang tuple-style top logprobs parse to token-id rows.
2. Missing `output_top_logprobs` raises a clear error.
3. `None` rows raise a clear error.

- [ ] **Step 2: Run tests and verify RED**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_trace.py -v
```

Expected: import failure because `engine_trace.py` does not exist.

## Task 2: Implement engine trace parser

**Files:**
- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_trace.py`
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`

- [ ] **Step 1: Implement `extract_output_topk_token_ids`**

Implement parser for this SGLang meta shape:

```python
{
    "output_top_logprobs": [
        [(0.0, 1, None), (-1.0, 2, None)],
        [(0.0, 3, None), (-1.0, 4, None)],
    ]
}
```

Return:

```python
[[1, 2], [3, 4]]
```

- [ ] **Step 2: Export parser in `__init__.py`**

Add `extract_output_topk_token_ids` to exports.

- [ ] **Step 3: Run tests and verify GREEN**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_trace.py -v
```

Expected: parser tests pass.

## Task 3: Add trace replay tests

**Files:**
- Modify: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_trace.py`

- [ ] **Step 1: Write failing replay tests**

Add fake student engine tests for `run_student_replay_with_teacher_topk_trace`:

1. student globally prefers forbidden token but replay samples best allowed token;
2. prefix passed to student advances with sampled tokens;
3. trace shorter than required decode raises a clear error.

- [ ] **Step 2: Run tests and verify RED**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_trace.py -v
```

Expected: import failure for `run_student_replay_with_teacher_topk_trace`.

## Task 4: Implement trace replay

**Files:**
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_trace.py`
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`

- [ ] **Step 1: Implement replay result dataclasses and function**

Implement:

```python
@dataclass(frozen=True)
class TGSOPDTraceReplayStep:
    step: int
    prefix_ids: list[int]
    teacher_topk_token_ids: list[int]
    sampled_token_id: int
    student_forward_ms: float
    mask_sample_ms: float

@dataclass(frozen=True)
class TGSOPDTraceReplayResult:
    prompt_ids: list[int]
    generated_ids: list[int]
    traces: list[TGSOPDTraceReplayStep]
```

Function:

```python
run_student_replay_with_teacher_topk_trace(student_engine, prompt_ids, teacher_topk_trace, config)
```

Use existing `TGSOPDDecodeConfig` and `apply_teacher_topk_mask`.

- [ ] **Step 2: Export replay APIs**

Add replay dataclasses and function to `__init__.py`.

- [ ] **Step 3: Run tests and verify GREEN**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_trace.py -v
```

Expected: all engine trace tests pass.

## Task 5: Full focused verification

**Files:**
- Verify only.

- [ ] **Step 1: Run all TGSOPD tests**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd -v
```

Expected: sampler, paired decode, and engine trace tests pass.

- [ ] **Step 2: Verify exports**

```bash
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH python - <<'PY'
from sglang.srt.tgsopd import extract_output_topk_token_ids, run_student_replay_with_teacher_topk_trace
print(extract_output_topk_token_ids.__name__)
print(run_student_replay_with_teacher_topk_trace.__name__)
PY
```

Expected:

```text
extract_output_topk_token_ids
run_student_replay_with_teacher_topk_trace
```

## Self-Review

Spec coverage:
- M2 real-SGLang bridge: covered by response-shaped top-logprob parsing.
- Same-prefix replay: covered by trace replay tests.
- Teacher top-K membership: covered by replay tests.
- Timing output: covered by replay dataclasses.

Deferred:
- Loading real models and invoking `sgl.Engine` remains deferred because it requires model paths/GPU resources and should be a manual or cluster validation step, not a unit-test dependency.
