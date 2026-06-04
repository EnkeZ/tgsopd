# TGSOPD Student-Speculative Native SGLang Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `student-spec` native TGSOPD mode that reuses SGLang native EAGLE/EAGLE3/MTP speculative decoding for the student rollout engine, then verifies final rollout tokens against teacher top-K with recovery strategy A.

**Architecture:** Keep the existing strict native paired-decode path unchanged. Add a separate SGLang runner for student-spec decode, pass speculative kwargs only to the student `sgl.Engine`, and dispatch from the Relax native actor based on `--tgsopd-native-decode-mode`. Teacher verification remains per-token in v0; teacher forced replay is reserved for the next optimization stage.

**Tech Stack:** Python 3.10+, Ray actor, Relax TGSOPD native generation adapter, SGLang Engine API, pytest FakeEngine unit tests, SGLang native speculative kwargs (`speculative_algorithm`, `speculative_draft_model_path`, `speculative_num_steps`, `speculative_eagle_topk`, `speculative_num_draft_tokens`).

---

## File Structure

### SGLang extension files

- Create `python/sglang/srt/tgsopd/engine_student_spec_decode.py`
  - Owns the v0 student-spec TGSOPD algorithm.
  - Accepts existing teacher/student Engine objects.
  - Returns a JSON-serializable-ish dataclass result with generated tokens, logprobs, teacher top-K rows, acceptance metrics, and chunk traces.
  - Does not create engines; engine ownership stays in Relax `TGSOPDNativeEngineActor`.

- Create `test/srt/tgsopd/test_engine_student_spec_decode.py`
  - Uses FakeEngine only.
  - Tests all accepted, rejected with recovery, first-token rejection, EOS, max token truncation, malformed top-K, and final invariant behavior.

- Modify `python/sglang/srt/tgsopd/__init__.py` if it exists and already exports TGSOPD helpers.
  - Export student-spec config/result/runner only if this file has existing explicit exports.
  - If `__init__.py` is empty or absent, skip this change.

### Relax files

- Modify `relax/algorithms/tgsopd/arguments.py`
  - Add native decode mode and minimum student speculative CLI flags.

- Modify `relax/algorithms/tgsopd/native_engine_actor.py`
  - Add helper to build student-only speculative kwargs.
  - Add `decode_mode`, `student_spec_config`, and `student_speculative_kwargs` to actor construction.
  - Apply speculative kwargs only to the student engine.
  - Add `student_spec_decode()` actor method.
  - Keep existing `paired_decode()` strict method intact.

- Modify `relax/algorithms/tgsopd/native_engine_generate.py`
  - Include decode mode and student-spec config in actor cache key.
  - Pass decode mode / student-spec settings into actor creation.
  - Dispatch `strict` to `paired_decode` and `student-spec` to `student_spec_decode`.
  - Map student-spec result back into `Sample` metadata.

- Create or modify `tests/algorithms/tgsopd/test_native_student_spec.py`
  - Tests Relax-side arg helpers and result application without loading SGLang engines.

- Modify `examples/tgsopd/smoke_preset.sh`
  - Add optional environment variables for student-spec mode with conservative defaults only when enabled.

- Modify `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
  - Thread environment variables into CLI flags.

- Modify `examples/tgsopd/README.md`
  - Document `student-spec` as an experimental native mode extension and explain that compatible student draft models are required unless the student model has native MTP support.

---

## Task 1: Add SGLang student-spec FakeEngine tests

**Files:**
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_student_spec_decode.py`
- Will fail until Task 2 creates `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_student_spec_decode.py`

- [ ] **Step 1: Write the failing tests**

Create `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_student_spec_decode.py` with this complete content:

```python
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from sglang.srt.tgsopd.engine_student_spec_decode import (
    SGLangEngineStudentSpecTGSOPDConfig,
    extract_output_ids_and_logprobs,
    run_sglang_engine_student_spec_tgsopd_with_engines,
)


class FakeEngine:
    def __init__(self, responses_by_prefix: dict[tuple[int, ...], dict[str, Any]]):
        self.responses_by_prefix = responses_by_prefix
        self.calls: list[tuple[list[int], dict[str, Any], bool, int | None]] = []

    def generate(
        self,
        *,
        input_ids: Sequence[int],
        sampling_params: dict[str, Any],
        return_logprob: bool = False,
        top_logprobs_num: int | None = None,
    ) -> dict[str, Any]:
        prefix = tuple(int(x) for x in input_ids)
        self.calls.append((list(input_ids), dict(sampling_params), return_logprob, top_logprobs_num))
        if prefix not in self.responses_by_prefix:
            raise KeyError(f"missing fake response for prefix={prefix}")
        return self.responses_by_prefix[prefix]


def _student_response(token_ids: list[int], logprobs: list[float] | None = None) -> dict[str, Any]:
    if logprobs is None:
        logprobs = [-0.1 for _ in token_ids]
    return {
        "output_ids": token_ids,
        "meta_info": {
            "output_token_logprobs": [
                (float(logprob), int(token_id), None)
                for token_id, logprob in zip(token_ids, logprobs)
            ]
        },
    }


def _teacher_topk_response(rows: list[list[int]]) -> dict[str, Any]:
    return {
        "meta_info": {
            "output_top_logprobs": [
                [(float(-rank), int(token_id), None) for rank, token_id in enumerate(row)]
                for row in rows
            ]
        }
    }


def test_extract_output_ids_and_logprobs_reads_all_output_tokens():
    response = _student_response([2, 3, 4], [-0.2, -0.3, -0.4])

    token_ids, logprobs = extract_output_ids_and_logprobs(response)

    assert token_ids == [2, 3, 4]
    assert logprobs == [-0.2, -0.3, -0.4]


def test_student_spec_decode_accepts_full_chunk():
    teacher = FakeEngine(
        {
            (10,): _teacher_topk_response([[2, 9]]),
            (10, 2): _teacher_topk_response([[3, 9]]),
            (10, 2, 3): _teacher_topk_response([[4, 9]]),
        }
    )
    student = FakeEngine({(10,): _student_response([2, 3, 4], [-0.2, -0.3, -0.4])})

    result = run_sglang_engine_student_spec_tgsopd_with_engines(
        teacher=teacher,
        student=student,
        prompt_ids=[10],
        config=SGLangEngineStudentSpecTGSOPDConfig(top_k=2, max_new_tokens=3, student_spec_chunk_len=3),
    )

    assert result.prompt_ids == [10]
    assert result.generated_ids == [2, 3, 4]
    assert result.student_logprobs == [-0.2, -0.3, -0.4]
    assert result.teacher_topk_token_ids == [[2, 9], [3, 9], [4, 9]]
    assert result.drafted_tokens == 3
    assert result.accepted_tokens == 3
    assert result.recovery_tokens == 0
    assert result.rejected_chunks == 0
    assert result.acceptance_rate == 1.0
    assert [call[0] for call in teacher.calls] == [[10], [10, 2], [10, 2, 3]]
    assert student.calls[0][1]["max_new_tokens"] == 3


def test_student_spec_decode_rejects_middle_token_and_recovers_once():
    teacher = FakeEngine(
        {
            (10,): _teacher_topk_response([[2, 8]]),
            (10, 2): _teacher_topk_response([[5, 8]]),
            (10, 2, 5): _teacher_topk_response([[6, 8]]),
        }
    )
    student = FakeEngine(
        {
            (10,): _student_response([2, 9, 4], [-0.2, -0.9, -0.4]),
            (10, 2): _student_response([5], [-0.5]),
            (10, 2, 5): _student_response([6], [-0.6]),
        }
    )

    result = run_sglang_engine_student_spec_tgsopd_with_engines(
        teacher=teacher,
        student=student,
        prompt_ids=[10],
        config=SGLangEngineStudentSpecTGSOPDConfig(top_k=2, max_new_tokens=3, student_spec_chunk_len=3),
    )

    assert result.generated_ids == [2, 5, 6]
    assert result.student_logprobs == [-0.2, -0.5, -0.6]
    assert result.teacher_topk_token_ids == [[2, 8], [5, 8], [6, 8]]
    assert result.drafted_tokens == 4
    assert result.accepted_tokens == 2
    assert result.recovery_tokens == 1
    assert result.rejected_chunks == 1
    assert result.traces[0].candidate_token_ids == [2, 9, 4]
    assert result.traces[0].accepted_token_ids == [2]
    assert result.traces[0].rejected_token_id == 9
    assert result.traces[0].recovery_token_id == 5


def test_student_spec_decode_recovers_when_first_token_is_rejected():
    teacher = FakeEngine({(10,): _teacher_topk_response([[7, 8]])})
    student = FakeEngine(
        {
            (10,): _student_response([9, 4], [-0.9, -0.4]),
        }
    )

    result = run_sglang_engine_student_spec_tgsopd_with_engines(
        teacher=teacher,
        student=student,
        prompt_ids=[10],
        config=SGLangEngineStudentSpecTGSOPDConfig(top_k=2, max_new_tokens=1, student_spec_chunk_len=2),
    )

    assert result.generated_ids == [7]
    assert result.teacher_topk_token_ids == [[7, 8]]
    assert result.accepted_tokens == 0
    assert result.recovery_tokens == 1
    assert result.rejected_chunks == 1
    recovery_call = student.calls[1]
    assert recovery_call[0] == [10]
    assert recovery_call[1]["custom_params"] == {"tgsopd_teacher_topk_token_ids": [7, 8]}


def test_student_spec_decode_stops_on_eos_inside_accepted_chunk():
    eos = 99
    teacher = FakeEngine(
        {
            (10,): _teacher_topk_response([[2, 8]]),
            (10, 2): _teacher_topk_response([[eos, 8]]),
        }
    )
    student = FakeEngine({(10,): _student_response([2, eos, 4], [-0.2, -0.1, -0.4])})

    result = run_sglang_engine_student_spec_tgsopd_with_engines(
        teacher=teacher,
        student=student,
        prompt_ids=[10],
        config=SGLangEngineStudentSpecTGSOPDConfig(
            top_k=2,
            max_new_tokens=5,
            student_spec_chunk_len=3,
            eos_token_id=eos,
        ),
    )

    assert result.generated_ids == [2, eos]
    assert result.student_logprobs == [-0.2, -0.1]
    assert len(result.traces) == 1


def test_student_spec_decode_limits_chunk_to_remaining_tokens():
    teacher = FakeEngine({(10,): _teacher_topk_response([[2, 8]]), (10, 2): _teacher_topk_response([[3, 8]])})
    student = FakeEngine({(10,): _student_response([2, 3], [-0.2, -0.3])})

    result = run_sglang_engine_student_spec_tgsopd_with_engines(
        teacher=teacher,
        student=student,
        prompt_ids=[10],
        config=SGLangEngineStudentSpecTGSOPDConfig(top_k=2, max_new_tokens=2, student_spec_chunk_len=8),
    )

    assert result.generated_ids == [2, 3]
    assert student.calls[0][1]["max_new_tokens"] == 2


def test_student_spec_decode_rejects_empty_teacher_topk():
    teacher = FakeEngine({(10,): {"meta_info": {"output_top_logprobs": [[]]}}})
    student = FakeEngine({(10,): _student_response([2], [-0.2])})

    with pytest.raises(ValueError, match="teacher top-K row has 0 tokens"):
        run_sglang_engine_student_spec_tgsopd_with_engines(
            teacher=teacher,
            student=student,
            prompt_ids=[10],
            config=SGLangEngineStudentSpecTGSOPDConfig(top_k=1, max_new_tokens=1, student_spec_chunk_len=1),
        )


def test_student_spec_decode_requires_positive_chunk_len():
    teacher = FakeEngine({})
    student = FakeEngine({})

    with pytest.raises(ValueError, match="student_spec_chunk_len must be positive"):
        run_sglang_engine_student_spec_tgsopd_with_engines(
            teacher=teacher,
            student=student,
            prompt_ids=[10],
            config=SGLangEngineStudentSpecTGSOPDConfig(top_k=2, max_new_tokens=1, student_spec_chunk_len=0),
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_student_spec_decode.py -q
```

Expected: FAIL during import with `ModuleNotFoundError: No module named 'sglang.srt.tgsopd.engine_student_spec_decode'`.

- [ ] **Step 3: Commit tests if working in small commits**

```bash
cd /workspace/sglang-tgsopd
git add test/srt/tgsopd/test_engine_student_spec_decode.py
git commit -m "test: cover TGSOPD student speculative decode" -m $'Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>'
```

If existing unrelated SGLang changes are present, only stage this test file.

---

## Task 2: Implement SGLang student-spec runner

**Files:**
- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_student_spec_decode.py`
- Test: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_student_spec_decode.py`

- [ ] **Step 1: Create the runner implementation**

Create `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_student_spec_decode.py` with this complete content:

```python
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from sglang.srt.tgsopd.engine_paired_decode import (
    build_student_step_sampling_params,
    extract_teacher_step_topk,
)


@dataclass(frozen=True)
class SGLangEngineStudentSpecTGSOPDConfig:
    top_k: int
    max_new_tokens: int
    student_spec_chunk_len: int = 4
    eos_token_id: int | None = None
    draft_temperature: float = 1.0
    draft_top_p: float = 1.0
    draft_top_k: int = -1


@dataclass(frozen=True)
class SGLangEngineStudentSpecTGSOPDChunkTrace:
    chunk_index: int
    prefix_ids: list[int]
    candidate_token_ids: list[int]
    accepted_token_ids: list[int]
    rejected_token_id: int | None
    recovery_token_id: int | None
    teacher_topk_token_ids: list[list[int]]
    student_draft_logprobs: list[float]
    accepted_logprobs: list[float]
    recovery_logprob: float | None
    student_generate_ms: float
    teacher_verify_ms: float
    recovery_ms: float


@dataclass(frozen=True)
class SGLangEngineStudentSpecTGSOPDResult:
    prompt_ids: list[int]
    generated_ids: list[int]
    traces: list[SGLangEngineStudentSpecTGSOPDChunkTrace]
    student_logprobs: list[float]
    teacher_topk_token_ids: list[list[int]]
    total_tokens_per_second: float
    acceptance_rate: float
    drafted_tokens: int
    accepted_tokens: int
    recovery_tokens: int
    rejected_chunks: int


def extract_output_ids_and_logprobs(response: dict[str, Any]) -> tuple[list[int], list[float]]:
    output_ids = response.get("output_ids")
    if not isinstance(output_ids, list):
        raise ValueError(f"SGLang response must contain list output_ids, got {output_ids!r}")
    token_ids = [int(x) for x in output_ids]

    meta_info = response.get("meta_info", {})
    raw_logprobs = meta_info.get("output_token_logprobs", []) if isinstance(meta_info, dict) else []
    logprobs: list[float] = []
    for i, _token_id in enumerate(token_ids):
        logprob = 0.0
        if isinstance(raw_logprobs, list) and i < len(raw_logprobs):
            entry = raw_logprobs[i]
            if isinstance(entry, (list, tuple)) and len(entry) >= 1:
                logprob = float(entry[0])
            elif isinstance(entry, dict):
                logprob = float(entry.get("logprob", 0.0))
        logprobs.append(logprob)
    return token_ids, logprobs


def _build_student_draft_sampling_params(config: SGLangEngineStudentSpecTGSOPDConfig, chunk_len: int) -> dict[str, Any]:
    return {
        "max_new_tokens": int(chunk_len),
        "temperature": float(config.draft_temperature),
        "top_p": float(config.draft_top_p),
        "top_k": int(config.draft_top_k),
    }


def _teacher_topk_for_prefix(teacher: Any, prefix_ids: list[int], top_k: int) -> tuple[list[int], float]:
    start = perf_counter()
    response = teacher.generate(
        input_ids=prefix_ids,
        sampling_params={"max_new_tokens": 1, "temperature": 0.0, "top_p": 1.0},
        return_logprob=True,
        top_logprobs_num=top_k,
    )
    elapsed_ms = (perf_counter() - start) * 1000.0
    return extract_teacher_step_topk(response, top_k), elapsed_ms


def _strict_recovery_step(
    *,
    student: Any,
    prefix_ids: list[int],
    teacher_topk: list[int],
) -> tuple[int, float, float]:
    start = perf_counter()
    response = student.generate(
        input_ids=prefix_ids,
        sampling_params=build_student_step_sampling_params(teacher_topk),
        return_logprob=True,
    )
    elapsed_ms = (perf_counter() - start) * 1000.0
    token_ids, logprobs = extract_output_ids_and_logprobs(response)
    if len(token_ids) != 1:
        raise ValueError(f"strict recovery must produce exactly one token, got {token_ids!r}")
    token_id = int(token_ids[0])
    if token_id not in teacher_topk:
        raise AssertionError(f"recovery token {token_id} is not in teacher top-K {teacher_topk}")
    return token_id, float(logprobs[0] if logprobs else 0.0), elapsed_ms


def run_sglang_engine_student_spec_tgsopd_with_engines(
    *,
    teacher: Any,
    student: Any,
    prompt_ids: Sequence[int],
    config: SGLangEngineStudentSpecTGSOPDConfig,
) -> SGLangEngineStudentSpecTGSOPDResult:
    if config.top_k <= 0:
        raise ValueError("TGSOPD top_k must be positive")
    if config.max_new_tokens < 0:
        raise ValueError("TGSOPD max_new_tokens must be non-negative")
    if config.student_spec_chunk_len <= 0:
        raise ValueError("student_spec_chunk_len must be positive")

    prefix_ids = [int(x) for x in prompt_ids]
    generated_ids: list[int] = []
    student_logprobs: list[float] = []
    teacher_topk_token_ids: list[list[int]] = []
    traces: list[SGLangEngineStudentSpecTGSOPDChunkTrace] = []

    drafted_tokens = 0
    accepted_tokens = 0
    recovery_tokens = 0
    rejected_chunks = 0
    chunk_index = 0
    total_start = perf_counter()

    while len(generated_ids) < config.max_new_tokens:
        remaining = config.max_new_tokens - len(generated_ids)
        chunk_len = min(int(config.student_spec_chunk_len), remaining)
        chunk_prefix = list(prefix_ids)

        student_start = perf_counter()
        student_response = student.generate(
            input_ids=chunk_prefix,
            sampling_params=_build_student_draft_sampling_params(config, chunk_len),
            return_logprob=True,
        )
        student_generate_ms = (perf_counter() - student_start) * 1000.0
        candidate_token_ids, candidate_logprobs = extract_output_ids_and_logprobs(student_response)
        if len(candidate_token_ids) > chunk_len:
            candidate_token_ids = candidate_token_ids[:chunk_len]
            candidate_logprobs = candidate_logprobs[:chunk_len]
        if not candidate_token_ids:
            break

        drafted_tokens += len(candidate_token_ids)
        accepted_in_chunk: list[int] = []
        accepted_logprobs: list[float] = []
        topk_rows_in_chunk: list[list[int]] = []
        rejected_token_id: int | None = None
        teacher_verify_ms = 0.0
        stop_after_accept = False

        for token_id, logprob in zip(candidate_token_ids, candidate_logprobs):
            teacher_topk, teacher_ms = _teacher_topk_for_prefix(
                teacher, prefix_ids + accepted_in_chunk, config.top_k
            )
            teacher_verify_ms += teacher_ms
            topk_rows_in_chunk.append(teacher_topk)
            if token_id not in teacher_topk:
                rejected_token_id = token_id
                break
            accepted_in_chunk.append(token_id)
            accepted_logprobs.append(logprob)
            if config.eos_token_id is not None and token_id == config.eos_token_id:
                stop_after_accept = True
                break

        generated_ids.extend(accepted_in_chunk)
        student_logprobs.extend(accepted_logprobs)
        teacher_topk_token_ids.extend(topk_rows_in_chunk[: len(accepted_in_chunk)])
        prefix_ids.extend(accepted_in_chunk)
        accepted_tokens += len(accepted_in_chunk)

        recovery_token_id: int | None = None
        recovery_logprob: float | None = None
        recovery_ms = 0.0

        if stop_after_accept:
            traces.append(
                SGLangEngineStudentSpecTGSOPDChunkTrace(
                    chunk_index=chunk_index,
                    prefix_ids=chunk_prefix,
                    candidate_token_ids=candidate_token_ids,
                    accepted_token_ids=accepted_in_chunk,
                    rejected_token_id=rejected_token_id,
                    recovery_token_id=recovery_token_id,
                    teacher_topk_token_ids=topk_rows_in_chunk,
                    student_draft_logprobs=candidate_logprobs,
                    accepted_logprobs=accepted_logprobs,
                    recovery_logprob=recovery_logprob,
                    student_generate_ms=student_generate_ms,
                    teacher_verify_ms=teacher_verify_ms,
                    recovery_ms=recovery_ms,
                )
            )
            break

        if rejected_token_id is not None and len(generated_ids) < config.max_new_tokens:
            rejected_chunks += 1
            if not topk_rows_in_chunk:
                teacher_topk, teacher_ms = _teacher_topk_for_prefix(teacher, prefix_ids, config.top_k)
                teacher_verify_ms += teacher_ms
                topk_rows_in_chunk.append(teacher_topk)
            else:
                teacher_topk = topk_rows_in_chunk[-1]
            recovery_token_id, recovery_logprob, recovery_ms = _strict_recovery_step(
                student=student,
                prefix_ids=prefix_ids,
                teacher_topk=teacher_topk,
            )
            generated_ids.append(recovery_token_id)
            student_logprobs.append(recovery_logprob)
            teacher_topk_token_ids.append(teacher_topk)
            prefix_ids.append(recovery_token_id)
            recovery_tokens += 1
            if config.eos_token_id is not None and recovery_token_id == config.eos_token_id:
                stop_after_accept = True

        traces.append(
            SGLangEngineStudentSpecTGSOPDChunkTrace(
                chunk_index=chunk_index,
                prefix_ids=chunk_prefix,
                candidate_token_ids=candidate_token_ids,
                accepted_token_ids=accepted_in_chunk,
                rejected_token_id=rejected_token_id,
                recovery_token_id=recovery_token_id,
                teacher_topk_token_ids=topk_rows_in_chunk,
                student_draft_logprobs=candidate_logprobs,
                accepted_logprobs=accepted_logprobs,
                recovery_logprob=recovery_logprob,
                student_generate_ms=student_generate_ms,
                teacher_verify_ms=teacher_verify_ms,
                recovery_ms=recovery_ms,
            )
        )
        chunk_index += 1

        if stop_after_accept:
            break

    elapsed_s = perf_counter() - total_start
    return SGLangEngineStudentSpecTGSOPDResult(
        prompt_ids=[int(x) for x in prompt_ids],
        generated_ids=generated_ids,
        traces=traces,
        student_logprobs=student_logprobs,
        teacher_topk_token_ids=teacher_topk_token_ids,
        total_tokens_per_second=len(generated_ids) / elapsed_s if elapsed_s > 0 else 0.0,
        acceptance_rate=accepted_tokens / drafted_tokens if drafted_tokens > 0 else 0.0,
        drafted_tokens=drafted_tokens,
        accepted_tokens=accepted_tokens,
        recovery_tokens=recovery_tokens,
        rejected_chunks=rejected_chunks,
    )
```

- [ ] **Step 2: Run the student-spec tests**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_student_spec_decode.py -q
```

Expected: all tests in `test_engine_student_spec_decode.py` PASS.

- [ ] **Step 3: Run existing strict TGSOPD tests**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd -q
```

Expected: existing strict paired-decode tests and new student-spec tests PASS.

- [ ] **Step 4: Commit runner**

```bash
cd /workspace/sglang-tgsopd
git add python/sglang/srt/tgsopd/engine_student_spec_decode.py test/srt/tgsopd/test_engine_student_spec_decode.py
git commit -m "feat: add TGSOPD student speculative runner" -m $'Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>'
```

If existing unrelated SGLang changes are present, only stage the two files above.

---

## Task 3: Add Relax CLI flags and speculative kwargs helper tests

**Files:**
- Modify: `/workspace/Relax/relax/algorithms/tgsopd/arguments.py`
- Modify: `/workspace/Relax/relax/algorithms/tgsopd/native_engine_actor.py`
- Create: `/workspace/Relax/tests/algorithms/tgsopd/test_native_student_spec.py`

- [ ] **Step 1: Write failing Relax tests**

Create `/workspace/Relax/tests/algorithms/tgsopd/test_native_student_spec.py` with this content:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import argparse
from argparse import Namespace

import pytest

from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments
from relax.algorithms.tgsopd.native_engine_actor import (
    _make_engine_config_dict,
    _make_student_speculative_kwargs,
)


def test_tgsopd_native_student_spec_cli_defaults():
    parser = argparse.ArgumentParser()
    add_tgsopd_arguments(parser)

    args = parser.parse_args([])

    assert args.tgsopd_native_decode_mode == "strict"
    assert args.tgsopd_native_student_speculative_algorithm is None
    assert args.tgsopd_native_student_speculative_draft_model_path is None
    assert args.tgsopd_native_student_speculative_num_steps is None
    assert args.tgsopd_native_student_speculative_eagle_topk is None
    assert args.tgsopd_native_student_speculative_num_draft_tokens is None
    assert args.tgsopd_native_student_spec_chunk_len == 4
    assert args.tgsopd_native_student_enable_spec_v2 is False


def test_tgsopd_native_student_spec_cli_parses_eagle_flags():
    parser = argparse.ArgumentParser()
    add_tgsopd_arguments(parser)

    args = parser.parse_args(
        [
            "--tgsopd-native-decode-mode",
            "student-spec",
            "--tgsopd-native-student-speculative-algorithm",
            "EAGLE",
            "--tgsopd-native-student-speculative-draft-model-path",
            "Qwen/Qwen3-Coder-30B-A3B-EAGLE3",
            "--tgsopd-native-student-speculative-num-steps",
            "5",
            "--tgsopd-native-student-speculative-eagle-topk",
            "8",
            "--tgsopd-native-student-speculative-num-draft-tokens",
            "32",
            "--tgsopd-native-student-spec-chunk-len",
            "6",
        ]
    )

    assert args.tgsopd_native_decode_mode == "student-spec"
    assert args.tgsopd_native_student_speculative_algorithm == "EAGLE"
    assert args.tgsopd_native_student_speculative_draft_model_path == "Qwen/Qwen3-Coder-30B-A3B-EAGLE3"
    assert args.tgsopd_native_student_speculative_num_steps == 5
    assert args.tgsopd_native_student_speculative_eagle_topk == 8
    assert args.tgsopd_native_student_speculative_num_draft_tokens == 32
    assert args.tgsopd_native_student_spec_chunk_len == 6


def test_make_student_speculative_kwargs_empty_when_algorithm_unset():
    args = Namespace(
        tgsopd_native_student_speculative_algorithm=None,
        tgsopd_native_student_speculative_draft_model_path=None,
        tgsopd_native_student_speculative_num_steps=None,
        tgsopd_native_student_speculative_eagle_topk=None,
        tgsopd_native_student_speculative_num_draft_tokens=None,
        tgsopd_native_student_speculative_accept_threshold_single=1.0,
        tgsopd_native_student_speculative_accept_threshold_acc=1.0,
        tgsopd_native_student_speculative_token_map=None,
        tgsopd_native_student_speculative_draft_attention_backend=None,
        tgsopd_native_student_speculative_draft_model_quantization=None,
        tgsopd_native_student_enable_spec_v2=False,
    )

    assert _make_student_speculative_kwargs(args) == {}


def test_make_student_speculative_kwargs_maps_relax_args_to_sglang_kwargs():
    args = Namespace(
        tgsopd_native_student_speculative_algorithm="EAGLE",
        tgsopd_native_student_speculative_draft_model_path="draft-model",
        tgsopd_native_student_speculative_num_steps=5,
        tgsopd_native_student_speculative_eagle_topk=8,
        tgsopd_native_student_speculative_num_draft_tokens=32,
        tgsopd_native_student_speculative_accept_threshold_single=0.9,
        tgsopd_native_student_speculative_accept_threshold_acc=0.8,
        tgsopd_native_student_speculative_token_map="freq.pt",
        tgsopd_native_student_speculative_draft_attention_backend="triton",
        tgsopd_native_student_speculative_draft_model_quantization="fp8",
        tgsopd_native_student_enable_spec_v2=False,
    )

    assert _make_student_speculative_kwargs(args) == {
        "speculative_algorithm": "EAGLE",
        "speculative_draft_model_path": "draft-model",
        "speculative_num_steps": 5,
        "speculative_eagle_topk": 8,
        "speculative_num_draft_tokens": 32,
        "speculative_accept_threshold_single": 0.9,
        "speculative_accept_threshold_acc": 0.8,
        "speculative_token_map": "freq.pt",
        "speculative_draft_attention_backend": "triton",
        "speculative_draft_model_quantization": "fp8",
    }


def test_make_student_speculative_kwargs_allows_mtp_without_draft_path():
    args = Namespace(
        tgsopd_native_student_speculative_algorithm="EAGLE",
        tgsopd_native_student_speculative_draft_model_path=None,
        tgsopd_native_student_speculative_num_steps=1,
        tgsopd_native_student_speculative_eagle_topk=1,
        tgsopd_native_student_speculative_num_draft_tokens=2,
        tgsopd_native_student_speculative_accept_threshold_single=1.0,
        tgsopd_native_student_speculative_accept_threshold_acc=1.0,
        tgsopd_native_student_speculative_token_map=None,
        tgsopd_native_student_speculative_draft_attention_backend=None,
        tgsopd_native_student_speculative_draft_model_quantization=None,
        tgsopd_native_student_enable_spec_v2=False,
    )

    assert _make_student_speculative_kwargs(args) == {
        "speculative_algorithm": "EAGLE",
        "speculative_num_steps": 1,
        "speculative_eagle_topk": 1,
        "speculative_num_draft_tokens": 2,
    }


def test_make_student_speculative_kwargs_rejects_spec_v2_with_topk_not_one():
    args = Namespace(
        tgsopd_native_student_speculative_algorithm="EAGLE",
        tgsopd_native_student_speculative_draft_model_path="draft-model",
        tgsopd_native_student_speculative_num_steps=4,
        tgsopd_native_student_speculative_eagle_topk=2,
        tgsopd_native_student_speculative_num_draft_tokens=8,
        tgsopd_native_student_speculative_accept_threshold_single=1.0,
        tgsopd_native_student_speculative_accept_threshold_acc=1.0,
        tgsopd_native_student_speculative_token_map=None,
        tgsopd_native_student_speculative_draft_attention_backend=None,
        tgsopd_native_student_speculative_draft_model_quantization=None,
        tgsopd_native_student_enable_spec_v2=True,
    )

    with pytest.raises(ValueError, match="SpecV2 requires speculative_eagle_topk=1"):
        _make_student_speculative_kwargs(args)


def test_make_engine_config_dict_keeps_student_speculative_kwargs_out_of_shared_config():
    args = Namespace(
        tgsopd_native_mem_fraction_static=0.2,
        tgsopd_native_attention_backend="triton",
        tgsopd_native_sampling_backend="pytorch",
        tgsopd_native_moe_runner_backend="triton",
        tgsopd_native_fp8_gemm_runner_backend="triton",
        tgsopd_native_max_total_tokens=2048,
        tgsopd_native_student_speculative_algorithm="EAGLE",
    )

    config = _make_engine_config_dict(args, sampling_params={"temperature": 1.0})

    assert "speculative_algorithm" not in config
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_student_spec.py -q
```

Expected: FAIL with missing CLI attributes and/or missing `_make_student_speculative_kwargs`.

- [ ] **Step 3: Add CLI flags in `arguments.py`**

In `/workspace/Relax/relax/algorithms/tgsopd/arguments.py`, after the existing native GPU id flags, add:

```python
    group.add_argument(
        "--tgsopd-native-decode-mode",
        type=str,
        choices=("strict", "student-spec"),
        default="strict",
        help=(
            "native-sglang decode mode. 'strict' keeps per-token paired decode. "
            "'student-spec' enables SGLang native speculative decoding on the student engine "
            "and verifies final tokens against teacher top-K."
        ),
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-algorithm",
        type=str,
        default=None,
        help="SGLang speculative_algorithm for the native student engine, e.g. EAGLE, EAGLE3, STANDALONE, NGRAM.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-draft-model-path",
        type=str,
        default=None,
        help="SGLang speculative_draft_model_path for the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-num-steps",
        type=int,
        default=None,
        help="SGLang speculative_num_steps for the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-eagle-topk",
        type=int,
        default=None,
        help="SGLang speculative_eagle_topk for the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-num-draft-tokens",
        type=int,
        default=None,
        help="SGLang speculative_num_draft_tokens for the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-accept-threshold-single",
        type=float,
        default=1.0,
        help="SGLang speculative_accept_threshold_single for the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-accept-threshold-acc",
        type=float,
        default=1.0,
        help="SGLang speculative_accept_threshold_acc for the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-token-map",
        type=str,
        default=None,
        help="SGLang speculative_token_map for FR-Spec on the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-draft-attention-backend",
        type=str,
        default=None,
        help="SGLang speculative_draft_attention_backend for the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-speculative-draft-model-quantization",
        type=str,
        default=None,
        help="SGLang speculative_draft_model_quantization for the native student engine.",
    )
    group.add_argument(
        "--tgsopd-native-student-enable-spec-v2",
        action="store_true",
        help="Enable SGLANG_ENABLE_SPEC_V2=True for the native student speculative engine. Requires eagle_topk=1.",
    )
    group.add_argument(
        "--tgsopd-native-student-spec-chunk-len",
        type=int,
        default=4,
        help="Candidate chunk length requested from the student engine in native student-spec mode.",
    )
```

- [ ] **Step 4: Add `_make_student_speculative_kwargs` helper in `native_engine_actor.py`**

In `/workspace/Relax/relax/algorithms/tgsopd/native_engine_actor.py`, add this function after `_make_engine_config_dict`:

```python
def _make_student_speculative_kwargs(args: Any) -> dict[str, Any]:
    """Build SGLang Engine kwargs for student-only speculative decoding."""
    algorithm = getattr(args, "tgsopd_native_student_speculative_algorithm", None)
    if not algorithm:
        return {}

    eagle_topk = getattr(args, "tgsopd_native_student_speculative_eagle_topk", None)
    if getattr(args, "tgsopd_native_student_enable_spec_v2", False) and eagle_topk != 1:
        raise ValueError("SpecV2 requires speculative_eagle_topk=1")

    mapping = {
        "speculative_algorithm": algorithm,
        "speculative_draft_model_path": getattr(args, "tgsopd_native_student_speculative_draft_model_path", None),
        "speculative_num_steps": getattr(args, "tgsopd_native_student_speculative_num_steps", None),
        "speculative_eagle_topk": eagle_topk,
        "speculative_num_draft_tokens": getattr(args, "tgsopd_native_student_speculative_num_draft_tokens", None),
        "speculative_accept_threshold_single": getattr(
            args, "tgsopd_native_student_speculative_accept_threshold_single", 1.0
        ),
        "speculative_accept_threshold_acc": getattr(
            args, "tgsopd_native_student_speculative_accept_threshold_acc", 1.0
        ),
        "speculative_token_map": getattr(args, "tgsopd_native_student_speculative_token_map", None),
        "speculative_draft_attention_backend": getattr(
            args, "tgsopd_native_student_speculative_draft_attention_backend", None
        ),
        "speculative_draft_model_quantization": getattr(
            args, "tgsopd_native_student_speculative_draft_model_quantization", None
        ),
    }
    return {key: value for key, value in mapping.items() if value is not None}
```

- [ ] **Step 5: Run Relax helper tests**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_student_spec.py -q
```

Expected: all tests in `test_native_student_spec.py` PASS.

- [ ] **Step 6: Commit CLI/helper changes**

```bash
cd /workspace/Relax
git add relax/algorithms/tgsopd/arguments.py relax/algorithms/tgsopd/native_engine_actor.py tests/algorithms/tgsopd/test_native_student_spec.py
git commit -m "feat(tgsopd): add native student speculative flags" -m $'Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>'
```

If existing unrelated Relax changes are present, only stage the files above.

---

## Task 4: Extend native actor with student-spec dispatch

**Files:**
- Modify: `/workspace/Relax/relax/algorithms/tgsopd/native_engine_actor.py`
- Modify: `/workspace/Relax/tests/algorithms/tgsopd/test_native_student_spec.py`

- [ ] **Step 1: Add failing actor serialization tests**

Append these tests to `/workspace/Relax/tests/algorithms/tgsopd/test_native_student_spec.py`:

```python

def test_student_spec_result_dict_shape_from_fake_result():
    from relax.algorithms.tgsopd.native_engine_actor import _student_spec_result_to_dict

    trace = Namespace(
        chunk_index=0,
        prefix_ids=[10],
        candidate_token_ids=[2, 3],
        accepted_token_ids=[2, 3],
        rejected_token_id=None,
        recovery_token_id=None,
        teacher_topk_token_ids=[[2, 8], [3, 8]],
        student_draft_logprobs=[-0.2, -0.3],
        accepted_logprobs=[-0.2, -0.3],
        recovery_logprob=None,
        student_generate_ms=12.0,
        teacher_verify_ms=20.0,
        recovery_ms=0.0,
    )
    result = Namespace(
        prompt_ids=[10],
        generated_ids=[2, 3],
        student_logprobs=[-0.2, -0.3],
        teacher_topk_token_ids=[[2, 8], [3, 8]],
        total_tokens_per_second=10.0,
        acceptance_rate=1.0,
        drafted_tokens=2,
        accepted_tokens=2,
        recovery_tokens=0,
        rejected_chunks=0,
        traces=[trace],
    )

    as_dict = _student_spec_result_to_dict(result)

    assert as_dict["generated_ids"] == [2, 3]
    assert as_dict["teacher_topk_token_ids"] == [[2, 8], [3, 8]]
    assert as_dict["acceptance_rate"] == 1.0
    assert as_dict["traces"][0]["candidate_token_ids"] == [2, 3]
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_student_spec.py::test_student_spec_result_dict_shape_from_fake_result -q
```

Expected: FAIL with missing `_student_spec_result_to_dict`.

- [ ] **Step 3: Modify actor constructor and student engine kwargs**

In `/workspace/Relax/relax/algorithms/tgsopd/native_engine_actor.py`, change `TGSOPDNativeEngineActor.__init__` signature from:

```python
    def __init__(
        self,
        teacher_model_path: str,
        student_model_path: str,
        engine_config: dict[str, Any],
        teacher_gpu_id: int = 0,
        student_gpu_id: int = 0,
    ):
```

to:

```python
    def __init__(
        self,
        teacher_model_path: str,
        student_model_path: str,
        engine_config: dict[str, Any],
        teacher_gpu_id: int = 0,
        student_gpu_id: int = 0,
        decode_mode: str = "strict",
        student_speculative_kwargs: dict[str, Any] | None = None,
        student_spec_chunk_len: int = 4,
    ):
```

Inside `__init__`, before creating engines, add:

```python
        self._decode_mode = decode_mode
        self._student_speculative_kwargs = dict(student_speculative_kwargs or {})
        self._student_spec_chunk_len = int(student_spec_chunk_len)
```

Replace student engine kwargs construction:

```python
        student_kwargs: dict[str, Any] = dict(engine_config)
        student_kwargs["base_gpu_id"] = student_gpu_id
        self._student = sgl.Engine(model_path=student_model_path, **student_kwargs)
```

with:

```python
        student_kwargs: dict[str, Any] = dict(engine_config)
        student_kwargs["base_gpu_id"] = student_gpu_id
        student_kwargs.update(self._student_speculative_kwargs)
        self._student = sgl.Engine(model_path=student_model_path, **student_kwargs)
```

- [ ] **Step 4: Add result serialization helper**

Add this helper above the Ray actor class in `native_engine_actor.py`:

```python
def _student_spec_result_to_dict(result: Any) -> dict[str, Any]:
    return {
        "prompt_ids": list(result.prompt_ids),
        "generated_ids": list(result.generated_ids),
        "student_logprobs": list(result.student_logprobs),
        "teacher_topk_token_ids": [list(row) for row in result.teacher_topk_token_ids],
        "total_tokens_per_second": float(result.total_tokens_per_second),
        "acceptance_rate": float(result.acceptance_rate),
        "drafted_tokens": int(result.drafted_tokens),
        "accepted_tokens": int(result.accepted_tokens),
        "recovery_tokens": int(result.recovery_tokens),
        "rejected_chunks": int(result.rejected_chunks),
        "traces": [
            {
                "chunk_index": int(t.chunk_index),
                "prefix_ids": list(t.prefix_ids),
                "candidate_token_ids": list(t.candidate_token_ids),
                "accepted_token_ids": list(t.accepted_token_ids),
                "rejected_token_id": None if t.rejected_token_id is None else int(t.rejected_token_id),
                "recovery_token_id": None if t.recovery_token_id is None else int(t.recovery_token_id),
                "teacher_topk_token_ids": [list(row) for row in t.teacher_topk_token_ids],
                "student_draft_logprobs": list(t.student_draft_logprobs),
                "accepted_logprobs": list(t.accepted_logprobs),
                "recovery_logprob": None if t.recovery_logprob is None else float(t.recovery_logprob),
                "student_generate_ms": float(t.student_generate_ms),
                "teacher_verify_ms": float(t.teacher_verify_ms),
                "recovery_ms": float(t.recovery_ms),
            }
            for t in result.traces
        ],
    }
```

- [ ] **Step 5: Add `student_spec_decode` actor method**

Add this method to `TGSOPDNativeEngineActor` below `paired_decode`:

```python
    def student_spec_decode(
        self,
        prompt: str,
        prompt_ids: list[int],
        top_k: int,
        max_new_tokens: int,
        eos_token_id: int | None,
        draft_temperature: float = 1.0,
        draft_top_p: float = 1.0,
        draft_top_k: int = -1,
    ) -> dict[str, Any]:
        """Run native student speculative TGSOPD decode and return a JSON-safe result dict."""
        from sglang.srt.tgsopd.engine_student_spec_decode import (
            SGLangEngineStudentSpecTGSOPDConfig,
            run_sglang_engine_student_spec_tgsopd_with_engines,
        )

        _ = prompt
        config = SGLangEngineStudentSpecTGSOPDConfig(
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            student_spec_chunk_len=self._student_spec_chunk_len,
            eos_token_id=eos_token_id,
            draft_temperature=draft_temperature,
            draft_top_p=draft_top_p,
            draft_top_k=draft_top_k,
        )
        result = run_sglang_engine_student_spec_tgsopd_with_engines(
            teacher=self._teacher,
            student=self._student,
            prompt_ids=prompt_ids,
            config=config,
        )
        return _student_spec_result_to_dict(result)
```

- [ ] **Step 6: Run Relax tests**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_student_spec.py -q
```

Expected: all tests PASS.

- [ ] **Step 7: Commit actor dispatch changes**

```bash
cd /workspace/Relax
git add relax/algorithms/tgsopd/native_engine_actor.py tests/algorithms/tgsopd/test_native_student_spec.py
git commit -m "feat(tgsopd): add native student speculative actor path" -m $'Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>'
```

If existing unrelated Relax changes are present, only stage these files.

---

## Task 5: Wire Relax generate adapter to strict vs student-spec modes

**Files:**
- Modify: `/workspace/Relax/relax/algorithms/tgsopd/native_engine_generate.py`
- Modify: `/workspace/Relax/tests/algorithms/tgsopd/test_native_student_spec.py`

- [ ] **Step 1: Add failing tests for result application helpers**

Append to `/workspace/Relax/tests/algorithms/tgsopd/test_native_student_spec.py`:

```python

class FakeSample:
    def __init__(self):
        self.tokens = [10]
        self.rollout_tokens = [10]
        self.response_length = 0
        self.response = ""
        self.rollout_log_probs = None
        self.teacher_topk_token_ids = []
        self.metadata = {}


class FakeTokenizer:
    def decode(self, token_ids, skip_special_tokens=True):
        return "|".join(str(x) for x in token_ids)


def test_apply_student_spec_result_to_sample_records_metrics():
    from relax.algorithms.tgsopd.native_engine_generate import apply_student_spec_result_to_sample

    sample = FakeSample()
    result = Namespace(
        prompt_ids=[10],
        generated_ids=[2, 3],
        student_logprobs=[-0.2, -0.3],
        teacher_topk_token_ids=[[2, 8], [3, 8]],
        total_tokens_per_second=12.5,
        acceptance_rate=1.0,
        drafted_tokens=2,
        accepted_tokens=2,
        recovery_tokens=0,
        rejected_chunks=0,
        traces=[],
    )

    updated = apply_student_spec_result_to_sample(sample, result, FakeTokenizer())

    assert updated.tokens == [10, 2, 3]
    assert updated.rollout_tokens == [10, 2, 3]
    assert updated.response_length == 2
    assert updated.response == "2|3"
    assert updated.rollout_log_probs == [-0.2, -0.3]
    assert updated.teacher_topk_token_ids == [[2, 8], [3, 8]]
    assert updated.metadata["tgsopd_native"]["mode"] == "student-spec"
    assert updated.metadata["tgsopd_native"]["acceptance_rate"] == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_student_spec.py::test_apply_student_spec_result_to_sample_records_metrics -q
```

Expected: FAIL with missing `apply_student_spec_result_to_sample`.

- [ ] **Step 3: Update actor cache key and actor creation**

In `/workspace/Relax/relax/algorithms/tgsopd/native_engine_generate.py`, import helper:

```python
from relax.algorithms.tgsopd.native_engine_actor import (
    TGSOPDNativeEngineActor,
    _make_engine_config_dict,
    _make_student_speculative_kwargs,
)
```

Change `_actor_cache` type from:

```python
_actor_cache: dict[tuple[str, str], "ray.actor.ActorHandle"] = {}
```

to:

```python
_actor_cache: dict[tuple[Any, ...], "ray.actor.ActorHandle"] = {}
```

Change `_get_or_create_actor` signature to include:

```python
    decode_mode: str = "strict",
    student_speculative_kwargs: dict[str, Any] | None = None,
    student_spec_chunk_len: int = 4,
```

Change its key to:

```python
    key = (
        teacher_model_path,
        student_model_path,
        teacher_gpu_id,
        student_gpu_id,
        decode_mode,
        tuple(sorted((student_speculative_kwargs or {}).items())),
        int(student_spec_chunk_len),
    )
```

Change actor construction to pass:

```python
            decode_mode=decode_mode,
            student_speculative_kwargs=student_speculative_kwargs or {},
            student_spec_chunk_len=student_spec_chunk_len,
```

- [ ] **Step 4: Add `apply_student_spec_result_to_sample`**

Add below `apply_paired_decode_result_to_sample` in `native_engine_generate.py`:

```python
def apply_student_spec_result_to_sample(sample: Sample, result: Any, tokenizer: Any) -> Sample:
    """Write native student-spec TGSOPD output back into a Relax ``Sample``."""
    generated_ids = [int(x) for x in result.generated_ids]
    if not sample.tokens:
        sample.tokens = list(result.prompt_ids)
    if not sample.rollout_tokens:
        sample.rollout_tokens = list(result.prompt_ids)

    sample.tokens = list(sample.tokens) + generated_ids
    sample.rollout_tokens = list(sample.rollout_tokens) + generated_ids
    sample.response_length += len(generated_ids)
    sample.response += tokenizer.decode(generated_ids, skip_special_tokens=True)
    sample.rollout_log_probs = list(result.student_logprobs)
    sample.teacher_topk_token_ids = [list(row) for row in result.teacher_topk_token_ids]
    sample.metadata["tgsopd_native"] = {
        "mode": "student-spec",
        "generated_ids": generated_ids,
        "total_tokens_per_second": float(result.total_tokens_per_second),
        "acceptance_rate": float(result.acceptance_rate),
        "drafted_tokens": int(result.drafted_tokens),
        "accepted_tokens": int(result.accepted_tokens),
        "recovery_tokens": int(result.recovery_tokens),
        "rejected_chunks": int(result.rejected_chunks),
        "chunks": len(result.traces),
        "traces": [vars(trace) if hasattr(trace, "__dict__") else trace for trace in result.traces],
    }
    return sample
```

- [ ] **Step 5: Dispatch in `generate_native_engine_tgsopd`**

In `generate_native_engine_tgsopd`, after resolving GPU ids, add:

```python
    decode_mode = str(getattr(args, "tgsopd_native_decode_mode", "strict"))
    student_speculative_kwargs = _make_student_speculative_kwargs(args)
    student_spec_chunk_len = int(getattr(args, "tgsopd_native_student_spec_chunk_len", 4))
```

Pass these to `_get_or_create_actor`.

Replace the unconditional `actor.paired_decode.remote(...)` call with:

```python
    if decode_mode == "strict":
        result_dict = await actor.paired_decode.remote(
            prompt=str(sample.prompt),
            prompt_ids=prompt_ids,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )
    elif decode_mode == "student-spec":
        result_dict = await actor.student_spec_decode.remote(
            prompt=str(sample.prompt),
            prompt_ids=prompt_ids,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            draft_temperature=float(sampling_params.get("temperature", 1.0)),
            draft_top_p=float(sampling_params.get("top_p", 1.0)),
            draft_top_k=int(sampling_params.get("top_k", -1)),
        )
    else:
        raise ValueError(f"Unsupported native TGSOPD decode mode: {decode_mode}")
```

After building tokenizer, apply result based on mode:

```python
    if decode_mode == "student-spec":
        traces = [SimpleNamespace(**t) for t in result_dict.get("traces", [])]
        result = SimpleNamespace(
            prompt_ids=result_dict["prompt_ids"],
            generated_ids=result_dict["generated_ids"],
            student_logprobs=result_dict.get("student_logprobs", []),
            teacher_topk_token_ids=result_dict.get("teacher_topk_token_ids", []),
            total_tokens_per_second=result_dict["total_tokens_per_second"],
            acceptance_rate=result_dict.get("acceptance_rate", 0.0),
            drafted_tokens=result_dict.get("drafted_tokens", 0),
            accepted_tokens=result_dict.get("accepted_tokens", 0),
            recovery_tokens=result_dict.get("recovery_tokens", 0),
            rejected_chunks=result_dict.get("rejected_chunks", 0),
            traces=traces,
        )
        return apply_student_spec_result_to_sample(sample, result, tokenizer)
```

Keep the existing strict result wrapping and `apply_paired_decode_result_to_sample` for strict mode.

- [ ] **Step 6: Run Relax tests**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_student_spec.py -q
```

Expected: all tests PASS.

- [ ] **Step 7: Commit generate adapter changes**

```bash
cd /workspace/Relax
git add relax/algorithms/tgsopd/native_engine_generate.py tests/algorithms/tgsopd/test_native_student_spec.py
git commit -m "feat(tgsopd): route native student speculative generation" -m $'Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>'
```

If existing unrelated Relax changes are present, only stage these files.

---

## Task 6: Thread student-spec mode through example scripts and docs

**Files:**
- Modify: `/workspace/Relax/examples/tgsopd/smoke_preset.sh`
- Modify: `/workspace/Relax/examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
- Modify: `/workspace/Relax/examples/tgsopd/README.md`

- [ ] **Step 1: Inspect current script variable style**

Run:

```bash
cd /workspace/Relax
grep -n "TGSOPD_MODE\|tgsopd-native\|CUSTOM_GENERATE_FUNCTION_PATH" examples/tgsopd/smoke_preset.sh examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
```

Expected: shows existing native mode branching and CLI flag construction.

- [ ] **Step 2: Add conservative smoke defaults**

In `examples/tgsopd/smoke_preset.sh`, add these defaults near other native TGSOPD defaults:

```bash
export TGSOPD_NATIVE_DECODE_MODE="${TGSOPD_NATIVE_DECODE_MODE:-strict}"
export TGSOPD_NATIVE_STUDENT_SPEC_CHUNK_LEN="${TGSOPD_NATIVE_STUDENT_SPEC_CHUNK_LEN:-4}"
export TGSOPD_NATIVE_STUDENT_SPECULATIVE_ALGORITHM="${TGSOPD_NATIVE_STUDENT_SPECULATIVE_ALGORITHM:-}"
export TGSOPD_NATIVE_STUDENT_SPECULATIVE_DRAFT_MODEL_PATH="${TGSOPD_NATIVE_STUDENT_SPECULATIVE_DRAFT_MODEL_PATH:-}"
export TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_STEPS="${TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_STEPS:-}"
export TGSOPD_NATIVE_STUDENT_SPECULATIVE_EAGLE_TOPK="${TGSOPD_NATIVE_STUDENT_SPECULATIVE_EAGLE_TOPK:-}"
export TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_DRAFT_TOKENS="${TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_DRAFT_TOKENS:-}"
```

- [ ] **Step 3: Thread CLI flags in run script**

In `examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`, where native TGSOPD args are assembled, add conditional appends in the script's existing style:

```bash
if [[ "${TGSOPD_MODE:-legacy-zmq}" == "native-sglang" ]]; then
  TRAIN_ARGS+=(--tgsopd-native-decode-mode "${TGSOPD_NATIVE_DECODE_MODE:-strict}")
  TRAIN_ARGS+=(--tgsopd-native-student-spec-chunk-len "${TGSOPD_NATIVE_STUDENT_SPEC_CHUNK_LEN:-4}")

  if [[ -n "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_ALGORITHM:-}" ]]; then
    TRAIN_ARGS+=(--tgsopd-native-student-speculative-algorithm "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_ALGORITHM}")
  fi
  if [[ -n "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_DRAFT_MODEL_PATH:-}" ]]; then
    TRAIN_ARGS+=(--tgsopd-native-student-speculative-draft-model-path "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_DRAFT_MODEL_PATH}")
  fi
  if [[ -n "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_STEPS:-}" ]]; then
    TRAIN_ARGS+=(--tgsopd-native-student-speculative-num-steps "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_STEPS}")
  fi
  if [[ -n "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_EAGLE_TOPK:-}" ]]; then
    TRAIN_ARGS+=(--tgsopd-native-student-speculative-eagle-topk "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_EAGLE_TOPK}")
  fi
  if [[ -n "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_DRAFT_TOKENS:-}" ]]; then
    TRAIN_ARGS+=(--tgsopd-native-student-speculative-num-draft-tokens "${TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_DRAFT_TOKENS}")
  fi
fi
```

If the script does not use `TRAIN_ARGS`, adapt this exact conditional logic to its current argument array variable. Keep the same flag names.

- [ ] **Step 4: Document experimental mode in README**

In `examples/tgsopd/README.md`, extend the native SGLang section with:

```markdown
### Native student speculative mode (experimental)

`TGSOPD_MODE=native-sglang` can run with `--tgsopd-native-decode-mode student-spec`. This mode reuses SGLang's native speculative decoding support for the student engine, then verifies final rollout tokens against teacher top-K. Rejected candidate chunks use recovery strategy A: accept the longest valid prefix, discard the rejected suffix, run one strict TGSOPD recovery step, and continue.

Example environment variables:

```bash
SMOKE=1 \
TGSOPD_MODE=native-sglang \
TGSOPD_NATIVE_DECODE_MODE=student-spec \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_ALGORITHM=EAGLE \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_DRAFT_MODEL_PATH=/path/to/student-eagle-draft \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_STEPS=3 \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_EAGLE_TOPK=4 \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_DRAFT_TOKENS=16 \
bash examples/tgsopd/start_all.sh
```

For MTP-enabled student models, SGLang may not require `TGSOPD_NATIVE_STUDENT_SPECULATIVE_DRAFT_MODEL_PATH`. For EAGLE/EAGLE3/STANDALONE, provide a compatible draft model for the student model. The teacher engine is not speculative in this first version; if `teacher_verify_ms` dominates, the next optimization is teacher forced-replay chunk verification.
```

- [ ] **Step 5: Run shell syntax checks**

Run:

```bash
cd /workspace/Relax
bash -n examples/tgsopd/smoke_preset.sh
bash -n examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
```

Expected: no output and exit code 0 for both commands.

- [ ] **Step 6: Commit script/doc changes**

```bash
cd /workspace/Relax
git add examples/tgsopd/smoke_preset.sh examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh examples/tgsopd/README.md
git commit -m "docs(tgsopd): document native student speculative mode" -m $'Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>'
```

If existing unrelated Relax changes are present, only stage these files.

---

## Task 7: Run focused verification and benchmark smoke

**Files:**
- No source changes expected.
- May inspect generated logs under `/tmp` and current Relax run logs.

- [ ] **Step 1: Run SGLang TGSOPD tests**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd -q
```

Expected: all TGSOPD tests PASS.

- [ ] **Step 2: Run Relax TGSOPD student-spec tests**

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_student_spec.py -q
```

Expected: all tests PASS.

- [ ] **Step 3: Run existing native strict smoke**

```bash
cd /workspace/Relax
SMOKE=1 TGSOPD_MODE=native-sglang bash examples/tgsopd/start_all.sh
```

Expected:

- training starts successfully;
- native actor initializes teacher and student engines;
- no OPD teacher server connection attempt;
- run finishes the smoke iteration;
- `sample.metadata["tgsopd_native"]` contains strict mode fields.

- [ ] **Step 4: Run native student-spec smoke when a compatible draft model is available**

Use the draft model path selected for the student model. For EAGLE/EAGLE3/STANDALONE, this path must be compatible with the student model.

```bash
cd /workspace/Relax
SMOKE=1 \
TGSOPD_MODE=native-sglang \
TGSOPD_NATIVE_DECODE_MODE=student-spec \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_ALGORITHM=EAGLE \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_DRAFT_MODEL_PATH=/path/to/student-eagle-draft \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_STEPS=3 \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_EAGLE_TOPK=4 \
TGSOPD_NATIVE_STUDENT_SPECULATIVE_NUM_DRAFT_TOKENS=16 \
TGSOPD_NATIVE_STUDENT_SPEC_CHUNK_LEN=4 \
bash examples/tgsopd/start_all.sh
```

Expected:

- student `sgl.Engine` accepts speculative kwargs;
- generated samples finish;
- metadata contains `mode=student-spec`;
- metadata contains `acceptance_rate`, `drafted_tokens`, `accepted_tokens`, `recovery_tokens`, and `rejected_chunks`;
- every final token has a teacher top-K row.

If no compatible draft model is available, run this step with an MTP-enabled model only if SGLang supports omitting `speculative_draft_model_path` for that model. Otherwise record that smoke is blocked by missing draft checkpoint.

- [ ] **Step 5: Compare timing metrics**

From logs or metadata, collect:

```text
strict native total_tokens_per_second
student-spec total_tokens_per_second
student-spec acceptance_rate
student-spec teacher_verify_ms per token
student-spec student_generate_ms per token
student-spec recovery_tokens / generated tokens
```

Expected interpretation:

- If student generation dominates and acceptance is high, student-spec should improve throughput.
- If teacher verification dominates, student-spec may only improve modestly and MTP-v1 teacher forced replay should be prioritized.
- If acceptance is low, tune `tgsopd_top_k`, chunk length, and speculative parameters before deeper SGLang changes.

- [ ] **Step 6: Run formatting/lint checks for touched files**

Relax:

```bash
cd /workspace/Relax
ruff check relax/algorithms/tgsopd/arguments.py relax/algorithms/tgsopd/native_engine_actor.py relax/algorithms/tgsopd/native_engine_generate.py tests/algorithms/tgsopd/test_native_student_spec.py
ruff format --check relax/algorithms/tgsopd/arguments.py relax/algorithms/tgsopd/native_engine_actor.py relax/algorithms/tgsopd/native_engine_generate.py tests/algorithms/tgsopd/test_native_student_spec.py
```

SGLang:

```bash
cd /workspace/sglang-tgsopd
ruff check python/sglang/srt/tgsopd/engine_student_spec_decode.py test/srt/tgsopd/test_engine_student_spec_decode.py
ruff format --check python/sglang/srt/tgsopd/engine_student_spec_decode.py test/srt/tgsopd/test_engine_student_spec_decode.py
```

Expected: all commands PASS. If format check fails, run the repository's formatter on only the touched files, then rerun checks.

- [ ] **Step 7: Commit verification notes if a benchmark note file is created**

Only if you create a benchmark note file, commit it explicitly:

```bash
cd /workspace/Relax
git add examples/tgsopd/docs/<benchmark-note>.md
git commit -m "docs(tgsopd): record student speculative smoke results" -m $'Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>'
```

If no benchmark note file is created, skip this commit.

---

## Self-Review

### Spec coverage

- Native strict only modestly faster because forward dominates: covered in plan header and Task 7 timing comparison.
- Reuse SGLang native EAGLE/EAGLE3/MTP instead of hand-rolled draft workers: covered by Tasks 3-5.
- Final-token TGSOPD invariant with recovery strategy A: covered by Tasks 1-2 tests and runner implementation.
- Relax CLI / actor integration: covered by Tasks 3-5.
- Script and README wiring: covered by Task 6.
- Verification and benchmark: covered by Task 7.
- Teacher forced replay remains next phase: documented in saved spec and README update, not implemented in this plan by design.

### Placeholder scan

This plan avoids placeholder instructions. Every code-changing task includes exact code blocks, exact file paths, exact commands, and expected outcomes.

### Type consistency

- `student_spec_chunk_len` is the config field and CLI-derived actor field.
- Relax flag names use `tgsopd_native_student_speculative_*` and map to SGLang snake_case kwargs.
- Result fields match between SGLang runner, actor serialization, and Relax sample application.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-06-04-tgsopd-student-speculative-implementation.md`. Two execution options:

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints.

Which approach?
