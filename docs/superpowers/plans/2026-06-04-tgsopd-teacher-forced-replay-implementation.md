# TGSOPD Teacher Forced-Replay Chunk Verify Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the student act as the draft model: student generates multiple candidate tokens, teacher verifies the whole candidate continuation in one prefill/scoring request, accepts the longest teacher-top-K-valid prefix, and applies recovery strategy A at the first rejection.

**Architecture:** Use SGLang's existing input logprob/top-logprob scoring path instead of per-token teacher decode. The teacher receives `input_ids = prefix + draft_ids` with `return_logprob=True`, `top_logprobs_num=K`, and `logprob_start_len=len(prefix)`, then `meta_info.input_top_logprobs` provides top-K rows for the draft continuation tokens. If this path fails for a specific backend/model, fall back to the existing per-token verify runner while preserving the same result schema.

**Tech Stack:** Python 3.10+, SGLang Engine `generate(input_ids=..., return_logprob=True, logprob_start_len=..., top_logprobs_num=...)`, Relax native TGSOPD Ray actor, pytest FakeEngine tests, optional CUDA smoke with small models.

---

## Investigation Findings

### Existing SGLang support

SGLang already exposes the needed scoring arguments in the Engine API:

- `python/sglang/srt/entrypoints/EngineBase.py`: `generate(..., return_logprob, logprob_start_len, top_logprobs_num, token_ids_logprob, custom_logit_processor, ...)`
- `python/sglang/srt/entrypoints/engine.py`: `Engine.generate` forwards these fields into `GenerateReqInput`.
- `python/sglang/srt/managers/io_struct.py`: `GenerateReqInput` documents `logprob_start_len` as the prompt position from which input logprobs are returned.
- `python/sglang/test/test_utils.py:1845-1889`: existing test helper asserts `len(input_top_logprobs) + logprob_start_len == prompt_tokens` when `return_logprob=True` and `top_logprobs_num` is set.
- `python/sglang/srt/managers/scheduler_output_processor_mixin.py:565-625`: regular requests return input token/top logprobs for tokens from `req.logprob_start_len`, with a leading `None` and final sampling token removed for non-scoring requests.

### Key indexing implication

For teacher forced replay:

```text
input_ids = prefix + draft_ids
logprob_start_len = len(prefix)
```

SGLang should return:

```text
meta_info.input_top_logprobs[0] -> teacher top-K for draft_ids[0] under prefix
meta_info.input_top_logprobs[1] -> teacher top-K for draft_ids[1] under prefix + draft_ids[0]
...
```

This matches the needed TGSOPD verification rows, provided the returned rows line up with continuation token positions.

### Recommended path

Prioritize direct scoring/prefill first:

```python
teacher.generate(
    input_ids=prefix_ids + draft_ids,
    sampling_params={"max_new_tokens": 1, "temperature": 0.0, "top_p": 1.0},
    return_logprob=True,
    logprob_start_len=len(prefix_ids),
    top_logprobs_num=top_k,
)
```

Use `input_top_logprobs`, not `output_top_logprobs`, for verification. `output_top_logprobs` corresponds to the extra sampling token after the full input and is not part of the draft verification window.

---

## File Structure

### SGLang extension

- Create `python/sglang/srt/tgsopd/engine_forced_replay_verify.py`
  - Extracts teacher top-K rows for a forced continuation from `input_top_logprobs`.
  - Contains pure parsing helpers and a teacher Engine helper.

- Create `test/srt/tgsopd/test_engine_forced_replay_verify.py`
  - Uses FakeEngine first.
  - Tests logprob_start_len, top-K row parsing, continuation length mismatch, and accept-prefix calculation.

- Modify or create `python/sglang/srt/tgsopd/engine_student_draft_decode.py`
  - Student draft + teacher forced-replay verify + recovery strategy A.
  - This supersedes the earlier per-token teacher verify runner as the main implementation path.

### Relax integration

- Modify `relax/algorithms/tgsopd/arguments.py`
  - Add `--tgsopd-native-decode-mode strict|student-draft-replay`.
  - Keep SGLang native student speculative flags as optional acceleration for the student draft engine.

- Modify `relax/algorithms/tgsopd/native_engine_actor.py`
  - Add actor method `student_draft_replay_decode`.
  - Apply SGLang speculative kwargs only to the student engine when configured.

- Modify `relax/algorithms/tgsopd/native_engine_generate.py`
  - Dispatch new decode mode.
  - Store forced-replay metrics in sample metadata.

---

## Task 1: Test teacher forced-replay top-K extraction

**Files:**
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_forced_replay_verify.py`
- Create later: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_forced_replay_verify.py`

- [ ] **Step 1: Write the failing tests**

Create `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_forced_replay_verify.py`:

```python
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from sglang.srt.tgsopd.engine_forced_replay_verify import (
    compute_accept_prefix_len,
    extract_input_topk_token_ids,
    teacher_forced_replay_topk,
)


class FakeTeacherEngine:
    def __init__(self, response: dict[str, Any]):
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        input_ids: Sequence[int],
        sampling_params: dict[str, Any],
        return_logprob: bool = False,
        logprob_start_len: int | None = None,
        top_logprobs_num: int | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "input_ids": list(input_ids),
                "sampling_params": dict(sampling_params),
                "return_logprob": return_logprob,
                "logprob_start_len": logprob_start_len,
                "top_logprobs_num": top_logprobs_num,
            }
        )
        return self.response


def _response(rows: list[list[int]]) -> dict[str, Any]:
    return {
        "meta_info": {
            "input_top_logprobs": [
                [(float(-rank), int(token_id), None) for rank, token_id in enumerate(row)]
                for row in rows
            ]
        }
    }


def test_extract_input_topk_token_ids_reads_each_input_position_row():
    rows = extract_input_topk_token_ids(_response([[2, 8], [3, 9]]), expected_rows=2, top_k=2)

    assert rows == [[2, 8], [3, 9]]


def test_extract_input_topk_token_ids_rejects_missing_meta_info():
    with pytest.raises(ValueError, match="missing meta_info.input_top_logprobs"):
        extract_input_topk_token_ids({"meta_info": {}}, expected_rows=1, top_k=1)


def test_extract_input_topk_token_ids_rejects_wrong_row_count():
    with pytest.raises(ValueError, match="expected 2 input top-K rows, got 1"):
        extract_input_topk_token_ids(_response([[2, 8]]), expected_rows=2, top_k=2)


def test_extract_input_topk_token_ids_rejects_short_topk_row():
    with pytest.raises(ValueError, match="input top-K row 0 has 1 tokens, expected at least 2"):
        extract_input_topk_token_ids(_response([[2]]), expected_rows=1, top_k=2)


def test_teacher_forced_replay_topk_scores_prefix_plus_draft_once():
    teacher = FakeTeacherEngine(_response([[2, 8], [3, 9], [4, 10]]))

    rows = teacher_forced_replay_topk(
        teacher=teacher,
        prefix_ids=[10, 11],
        continuation_ids=[2, 3, 4],
        top_k=2,
    )

    assert rows == [[2, 8], [3, 9], [4, 10]]
    assert teacher.calls == [
        {
            "input_ids": [10, 11, 2, 3, 4],
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "top_p": 1.0},
            "return_logprob": True,
            "logprob_start_len": 2,
            "top_logprobs_num": 2,
        }
    ]


def test_teacher_forced_replay_topk_returns_empty_for_empty_continuation():
    teacher = FakeTeacherEngine(_response([]))

    rows = teacher_forced_replay_topk(
        teacher=teacher,
        prefix_ids=[10, 11],
        continuation_ids=[],
        top_k=2,
    )

    assert rows == []
    assert teacher.calls == []


def test_compute_accept_prefix_len_accepts_longest_teacher_topk_prefix():
    assert compute_accept_prefix_len([2, 3, 9], [[2, 8], [3, 8], [4, 8]]) == 2
    assert compute_accept_prefix_len([2, 3], [[2, 8], [3, 8]]) == 2
    assert compute_accept_prefix_len([9, 3], [[2, 8], [3, 8]]) == 0
```

- [ ] **Step 2: Run test to verify RED**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_forced_replay_verify.py -q
```

Expected: import failure for missing `engine_forced_replay_verify`.

---

## Task 2: Implement forced-replay top-K helper

**Files:**
- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_forced_replay_verify.py`
- Test: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_forced_replay_verify.py`

- [ ] **Step 1: Implement minimal helper**

Create `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_forced_replay_verify.py`:

```python
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def extract_input_topk_token_ids(response: dict[str, Any], expected_rows: int, top_k: int) -> list[list[int]]:
    meta_info = response.get("meta_info")
    if not isinstance(meta_info, dict) or "input_top_logprobs" not in meta_info:
        raise ValueError("teacher forced replay response is missing meta_info.input_top_logprobs")

    rows = meta_info.get("input_top_logprobs")
    if not isinstance(rows, list):
        raise ValueError(f"meta_info.input_top_logprobs must be a list, got {type(rows).__name__}")
    if len(rows) != expected_rows:
        raise ValueError(f"expected {expected_rows} input top-K rows, got {len(rows)}")

    parsed: list[list[int]] = []
    for row_idx, row in enumerate(rows):
        if not isinstance(row, list):
            raise ValueError(f"input top-K row {row_idx} must be a list")
        if len(row) < top_k:
            raise ValueError(f"input top-K row {row_idx} has {len(row)} tokens, expected at least {top_k}")
        parsed.append([int(item[1]) for item in row[:top_k]])
    return parsed


def teacher_forced_replay_topk(
    *,
    teacher: Any,
    prefix_ids: Sequence[int],
    continuation_ids: Sequence[int],
    top_k: int,
) -> list[list[int]]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    prefix = [int(x) for x in prefix_ids]
    continuation = [int(x) for x in continuation_ids]
    if not continuation:
        return []

    response = teacher.generate(
        input_ids=prefix + continuation,
        sampling_params={"max_new_tokens": 1, "temperature": 0.0, "top_p": 1.0},
        return_logprob=True,
        logprob_start_len=len(prefix),
        top_logprobs_num=top_k,
    )
    return extract_input_topk_token_ids(response, expected_rows=len(continuation), top_k=top_k)


def compute_accept_prefix_len(candidate_token_ids: Sequence[int], teacher_topk_rows: Sequence[Sequence[int]]) -> int:
    if len(candidate_token_ids) != len(teacher_topk_rows):
        raise ValueError(
            f"candidate/top-K length mismatch: {len(candidate_token_ids)} candidates vs {len(teacher_topk_rows)} rows"
        )
    accepted = 0
    for token_id, topk in zip(candidate_token_ids, teacher_topk_rows):
        if int(token_id) not in {int(x) for x in topk}:
            break
        accepted += 1
    return accepted
```

- [ ] **Step 2: Run GREEN**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_forced_replay_verify.py -q
```

Expected: all tests PASS.

---

## Task 3: Add student draft + teacher forced replay decode runner

**Files:**
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_student_draft_replay_decode.py`
- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_student_draft_replay_decode.py`

- [ ] **Step 1: Write failing runner tests**

Write tests equivalent to the previous student-spec runner plan, but assert teacher is called once per chunk with `input_ids=prefix+candidate` and `logprob_start_len=len(prefix)`. Include:

```python
assert teacher.calls[0]["input_ids"] == [10, 2, 3, 4]
assert teacher.calls[0]["logprob_start_len"] == 1
```

Test cases:

1. full chunk accepted;
2. middle token rejected and recovery strategy A used;
3. first token rejected and recovery used;
4. EOS in accepted prefix stops;
5. max_new_tokens limits chunk length.

- [ ] **Step 2: Implement runner**

Implement runner using:

```python
teacher_topk_rows = teacher_forced_replay_topk(
    teacher=teacher,
    prefix_ids=prefix_ids,
    continuation_ids=candidate_token_ids,
    top_k=config.top_k,
)
accept_len = compute_accept_prefix_len(candidate_token_ids, teacher_topk_rows)
```

Then apply recovery strategy A on rejection:

```python
recovery_topk = teacher_forced_replay_topk(
    teacher=teacher,
    prefix_ids=prefix_ids,
    continuation_ids=[teacher_topk_rows[accept_len][0]],
    top_k=config.top_k,
)[0]
```

For recovery, do not use that dummy continuation if an already computed rejected row exists. Use `teacher_topk_rows[accept_len]` directly as the recovery top-K for the rejection prefix.

Sample one recovery token with existing `build_student_step_sampling_params(recovery_topk)` and assert the token is inside `recovery_topk`.

- [ ] **Step 3: Run tests**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_forced_replay_verify.py test/srt/tgsopd/test_engine_student_draft_replay_decode.py -q
```

Expected: all tests PASS.

---

## Task 4: Probe real SGLang Engine scoring behavior with a small model

**Files:**
- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/forced_replay_probe.py`

- [ ] **Step 1: Add probe script**

Create a script that:

1. loads one small model with `sgl.Engine`;
2. tokenizes a prompt;
3. picks a short continuation;
4. calls `teacher_forced_replay_topk`;
5. prints row count and top-K ids.

Use:

```python
teacher.generate(
    input_ids=prefix + continuation,
    sampling_params={"max_new_tokens": 1, "temperature": 0.0, "top_p": 1.0},
    return_logprob=True,
    logprob_start_len=len(prefix),
    top_logprobs_num=5,
)
```

- [ ] **Step 2: Run probe when GPU is available**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH python -m sglang.srt.tgsopd.forced_replay_probe --model-path /workspace/Qwen3-1.7B-Base
```

Expected:

```text
expected_rows=<len continuation>
actual_rows=<len continuation>
```

If actual rows differ, adjust `logprob_start_len` indexing in tests and helper before integrating Relax.

---

## Task 5: Integrate Relax native actor decode mode

**Files:**
- Modify: `/workspace/Relax/relax/algorithms/tgsopd/arguments.py`
- Modify: `/workspace/Relax/relax/algorithms/tgsopd/native_engine_actor.py`
- Modify: `/workspace/Relax/relax/algorithms/tgsopd/native_engine_generate.py`
- Test: `/workspace/Relax/tests/algorithms/tgsopd/test_native_teacher_forced_replay.py`

- [ ] **Step 1: Add Relax CLI mode**

Add:

```python
--tgsopd-native-decode-mode strict|student-draft-replay
--tgsopd-native-student-draft-len
```

- [ ] **Step 2: Add actor method**

Add:

```python
def student_draft_replay_decode(...):
    from sglang.srt.tgsopd.engine_student_draft_replay_decode import (...)
```

Return JSON-safe metrics.

- [ ] **Step 3: Dispatch in generate adapter**

Route `student-draft-replay` to the new actor method and write result fields into `sample.metadata["tgsopd_native"]`.

---

## Task 6: Verification

- [ ] Run SGLang unit tests:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_forced_replay_verify.py test/srt/tgsopd/test_engine_student_draft_replay_decode.py -q
```

- [ ] Run Relax unit tests:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_teacher_forced_replay.py -q
```

- [ ] Run native smoke:

```bash
cd /workspace/Relax
SMOKE=1 TGSOPD_MODE=native-sglang TGSOPD_NATIVE_DECODE_MODE=student-draft-replay bash examples/tgsopd/start_all.sh
```

Expected metrics:

```text
teacher_replay_ms
student_draft_ms
acceptance_rate
recovery_tokens
forced_replay_rows
```

---

## Important Caveat

The investigation strongly suggests that SGLang input logprob scoring already supports the required teacher forced replay. The only uncertain point is exact row indexing for `input_top_logprobs` under `Engine.generate` with `input_ids=prefix+continuation`, `logprob_start_len=len(prefix)`, and `max_new_tokens=1`. The probe in Task 4 must be run before final Relax smoke. If indexing is off by one, fix the helper and tests before integrating.
