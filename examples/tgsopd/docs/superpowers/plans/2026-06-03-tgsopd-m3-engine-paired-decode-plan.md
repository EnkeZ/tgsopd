# TGSOPD M3 Reusable SGLang Engine Paired Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the M2.3 smoke-only loop with a reusable SGLang `Engine` paired decode module that runs same-prefix TGSOPD using Triton/PyTorch backends first, then keep the smoke CLI as a thin wrapper around that module.

**Architecture:** Keep production-scheduler integration out of M3. Build a focused adapter layer around SGLang `Engine.generate`: the teacher adapter returns one-step top-K for the current prefix; the student adapter samples one token under `custom_params.tgsopd_teacher_topk_token_ids`; the paired runner enforces the invariant that every sampled student token is inside teacher top-K. This gives us a reusable, testable bridge from the pure M1/M2 sampler path to future native scheduler integration.

**Tech Stack:** Python 3.12, SGLang `Engine`, existing TGSOPD sampler mask custom params, Triton attention backend, PyTorch sampling backend, pytest.

---

## File Structure

- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_paired_decode.py`
  - Responsibility: reusable SGLang Engine adapter and paired decode runner.
  - Defines config/result dataclasses, teacher top-K extraction, student one-token sampling, backend kwargs, and same-prefix decode loop.
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/dual_engine_smoke.py`
  - Responsibility: CLI only. Parse args, call `run_sglang_engine_paired_decode`, print trace lines.
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`
  - Responsibility: export the new reusable M3 APIs.
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_paired_decode.py`
  - Responsibility: unit-test M3 adapter parsing, backend kwargs, environment guard, and same-prefix loop with fake engines.
- Modify if needed: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_dual_engine_smoke.py`
  - Responsibility: keep smoke CLI helper tests aligned after moving reusable code out.

## Task 1: Add reusable M3 tests for Engine paired decode

**Files:**
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_paired_decode.py`

- [ ] **Step 1: Write failing tests**

Create `/workspace/sglang-tgsopd/test/srt/tgsopd/test_engine_paired_decode.py` with:

```python
from __future__ import annotations

from collections.abc import Sequence

import pytest

from sglang.srt.tgsopd.engine_paired_decode import (
    SGLangEngineTGSOPDConfig,
    build_engine_kwargs,
    build_student_step_sampling_params,
    extract_single_output_id,
    extract_teacher_step_topk,
    run_sglang_engine_paired_decode_with_engines,
    use_triton_only_environment,
)


class FakeEngine:
    def __init__(self, responses_by_prefix: dict[tuple[int, ...], dict]):
        self.responses_by_prefix = responses_by_prefix
        self.calls: list[tuple[list[int], dict, bool, int | None]] = []

    def generate(
        self,
        *,
        input_ids: Sequence[int],
        sampling_params: dict,
        return_logprob: bool = False,
        top_logprobs_num: int | None = None,
    ) -> dict:
        prefix = tuple(input_ids)
        self.calls.append((list(input_ids), sampling_params, return_logprob, top_logprobs_num))
        return self.responses_by_prefix[prefix]


def test_build_engine_kwargs_force_triton_first_backends():
    config = SGLangEngineTGSOPDConfig(
        top_k=16,
        max_new_tokens=2,
        mem_fraction_static=0.2,
        attention_backend="triton",
        sampling_backend="pytorch",
        moe_runner_backend="triton",
        fp8_gemm_runner_backend="triton",
        max_total_tokens=2048,
    )

    kwargs = build_engine_kwargs(config)

    assert kwargs["attention_backend"] == "triton"
    assert kwargs["sampling_backend"] == "pytorch"
    assert kwargs["moe_runner_backend"] == "triton"
    assert kwargs["fp8_gemm_runner_backend"] == "triton"
    assert kwargs["disable_flashinfer_autotune"] is True
    assert kwargs["disable_radix_cache"] is True
    assert kwargs["tp_size"] == 1


def test_use_triton_only_environment_disables_flashinfer_detection(monkeypatch):
    monkeypatch.delenv("SGLANG_IS_FLASHINFER_AVAILABLE", raising=False)

    use_triton_only_environment()

    assert __import__("os").environ["SGLANG_IS_FLASHINFER_AVAILABLE"] == "false"


def test_extract_teacher_step_topk_parses_engine_response():
    response = {"meta_info": {"output_top_logprobs": [[(0.0, 7, None), (-1.0, 8, None)]]}}

    assert extract_teacher_step_topk(response, top_k=2) == [7, 8]


def test_extract_teacher_step_topk_rejects_missing_topk():
    with pytest.raises(ValueError, match="output_top_logprobs"):
        extract_teacher_step_topk({"meta_info": {}}, top_k=2)


def test_extract_single_output_id_requires_one_token():
    assert extract_single_output_id({"output_ids": [42]}) == 42
    with pytest.raises(ValueError, match="exactly one output token"):
        extract_single_output_id({"output_ids": [1, 2]})


def test_build_student_step_sampling_params_carries_teacher_topk():
    params = build_student_step_sampling_params([1, 2, 3])

    assert params["max_new_tokens"] == 1
    assert params["temperature"] == 0.0
    assert params["top_p"] == 1.0
    assert params["top_k"] == 1
    assert params["custom_params"] == {"tgsopd_teacher_topk_token_ids": [1, 2, 3]}


def test_paired_decode_with_engines_keeps_same_prefix_and_checks_topk():
    teacher = FakeEngine(
        {
            (10,): {"meta_info": {"output_top_logprobs": [[(0.0, 2, None), (-1.0, 4, None)]]}},
            (10, 2): {"meta_info": {"output_top_logprobs": [[(0.0, 3, None), (-1.0, 4, None)]]}},
        }
    )
    student = FakeEngine(
        {
            (10,): {"output_ids": [2]},
            (10, 2): {"output_ids": [3]},
        }
    )

    result = run_sglang_engine_paired_decode_with_engines(
        teacher=teacher,
        student=student,
        prompt_ids=[10],
        config=SGLangEngineTGSOPDConfig(top_k=2, max_new_tokens=2),
    )

    assert result.prompt_ids == [10]
    assert result.generated_ids == [2, 3]
    assert [trace.prefix_ids for trace in result.traces] == [[10], [10, 2]]
    assert [call[0] for call in teacher.calls] == [[10], [10, 2]]
    assert [call[0] for call in student.calls] == [[10], [10, 2]]
    assert student.calls[0][1]["custom_params"] == {"tgsopd_teacher_topk_token_ids": [2, 4]}
    assert student.calls[1][1]["custom_params"] == {"tgsopd_teacher_topk_token_ids": [3, 4]}


def test_paired_decode_with_engines_rejects_student_token_outside_teacher_topk():
    teacher = FakeEngine({(10,): {"meta_info": {"output_top_logprobs": [[(0.0, 2, None), (-1.0, 4, None)]]}}})
    student = FakeEngine({(10,): {"output_ids": [9]}})

    with pytest.raises(AssertionError, match="not in teacher top-K"):
        run_sglang_engine_paired_decode_with_engines(
            teacher=teacher,
            student=student,
            prompt_ids=[10],
            config=SGLangEngineTGSOPDConfig(top_k=2, max_new_tokens=1),
        )
```

- [ ] **Step 2: Run tests to verify RED**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_paired_decode.py -v
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'sglang.srt.tgsopd.engine_paired_decode'`.

## Task 2: Implement reusable engine paired decode module

**Files:**
- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_paired_decode.py`

- [ ] **Step 1: Implement minimal module**

Create `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_paired_decode.py` with:

```python
from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from sglang.srt.tgsopd.engine_trace import extract_output_topk_token_ids


@dataclass(frozen=True)
class SGLangEngineTGSOPDConfig:
    top_k: int
    max_new_tokens: int
    mem_fraction_static: float = 0.20
    attention_backend: str = "triton"
    sampling_backend: str = "pytorch"
    moe_runner_backend: str = "triton"
    fp8_gemm_runner_backend: str = "triton"
    max_total_tokens: int = 2048
    eos_token_id: int | None = None


@dataclass(frozen=True)
class SGLangEngineTGSOPDStepTrace:
    step: int
    prefix_ids: list[int]
    teacher_topk_token_ids: list[int]
    sampled_token_id: int
    teacher_generate_ms: float
    student_generate_ms: float


@dataclass(frozen=True)
class SGLangEngineTGSOPDResult:
    prompt_ids: list[int]
    generated_ids: list[int]
    traces: list[SGLangEngineTGSOPDStepTrace]
    total_tokens_per_second: float


def use_triton_only_environment() -> None:
    os.environ.setdefault("SGLANG_IS_FLASHINFER_AVAILABLE", "false")


def build_engine_kwargs(config: SGLangEngineTGSOPDConfig) -> dict[str, Any]:
    return {
        "tp_size": 1,
        "mem_fraction_static": config.mem_fraction_static,
        "disable_radix_cache": True,
        "attention_backend": config.attention_backend,
        "sampling_backend": config.sampling_backend,
        "moe_runner_backend": config.moe_runner_backend,
        "fp8_gemm_runner_backend": config.fp8_gemm_runner_backend,
        "disable_flashinfer_autotune": True,
        "log_level": "warning",
        "max_total_tokens": config.max_total_tokens,
    }


def extract_single_output_id(response: dict[str, Any]) -> int:
    output_ids = response.get("output_ids")
    if not isinstance(output_ids, list) or len(output_ids) != 1:
        raise ValueError(f"SGLang response must contain exactly one output token, got output_ids={output_ids!r}")
    token_id = output_ids[0]
    if not isinstance(token_id, int):
        raise ValueError(f"SGLang output token id must be int, got {token_id!r}")
    return token_id


def build_student_step_sampling_params(teacher_topk_token_ids: Sequence[int]) -> dict[str, Any]:
    if not teacher_topk_token_ids:
        raise ValueError("teacher_topk_token_ids must be non-empty")
    return {
        "max_new_tokens": 1,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "custom_params": {"tgsopd_teacher_topk_token_ids": [int(x) for x in teacher_topk_token_ids]},
    }


def extract_teacher_step_topk(response: dict[str, Any], top_k: int) -> list[int]:
    meta_info = response.get("meta_info")
    if not isinstance(meta_info, dict):
        raise ValueError("SGLang teacher response is missing meta_info")
    rows = extract_output_topk_token_ids(meta_info)
    if len(rows) != 1:
        raise ValueError(f"SGLang teacher step response must contain exactly one top-K row, got {len(rows)}")
    row = rows[0]
    if len(row) < top_k:
        raise ValueError(f"SGLang teacher top-K row has {len(row)} tokens, expected at least {top_k}")
    return row[:top_k]


def run_sglang_engine_paired_decode_with_engines(
    *,
    teacher: Any,
    student: Any,
    prompt_ids: Sequence[int],
    config: SGLangEngineTGSOPDConfig,
) -> SGLangEngineTGSOPDResult:
    if config.top_k <= 0:
        raise ValueError("TGSOPD top_k must be positive")
    if config.max_new_tokens < 0:
        raise ValueError("TGSOPD max_new_tokens must be non-negative")

    prefix_ids = list(prompt_ids)
    generated_ids: list[int] = []
    traces: list[SGLangEngineTGSOPDStepTrace] = []
    total_start = perf_counter()

    for step in range(config.max_new_tokens):
        step_prefix = list(prefix_ids)
        teacher_start = perf_counter()
        teacher_response = teacher.generate(
            input_ids=step_prefix,
            sampling_params={"max_new_tokens": 1, "temperature": 0.0, "top_p": 1.0},
            return_logprob=True,
            top_logprobs_num=config.top_k,
        )
        teacher_generate_ms = (perf_counter() - teacher_start) * 1000.0
        teacher_topk = extract_teacher_step_topk(teacher_response, config.top_k)

        student_start = perf_counter()
        student_response = student.generate(
            input_ids=step_prefix,
            sampling_params=build_student_step_sampling_params(teacher_topk),
            return_logprob=True,
        )
        student_generate_ms = (perf_counter() - student_start) * 1000.0
        sampled_token_id = extract_single_output_id(student_response)
        if sampled_token_id not in teacher_topk:
            raise AssertionError(f"sampled token {sampled_token_id} is not in teacher top-K {teacher_topk} at step {step}")

        generated_ids.append(sampled_token_id)
        prefix_ids.append(sampled_token_id)
        traces.append(
            SGLangEngineTGSOPDStepTrace(
                step=step,
                prefix_ids=step_prefix,
                teacher_topk_token_ids=teacher_topk,
                sampled_token_id=sampled_token_id,
                teacher_generate_ms=teacher_generate_ms,
                student_generate_ms=student_generate_ms,
            )
        )
        if config.eos_token_id is not None and sampled_token_id == config.eos_token_id:
            break

    elapsed_s = perf_counter() - total_start
    return SGLangEngineTGSOPDResult(
        prompt_ids=list(prompt_ids),
        generated_ids=generated_ids,
        traces=traces,
        total_tokens_per_second=len(generated_ids) / elapsed_s if elapsed_s > 0 else 0.0,
    )


def run_sglang_engine_paired_decode(
    *,
    teacher_model_path: str,
    student_model_path: str,
    prompt: str,
    config: SGLangEngineTGSOPDConfig,
) -> SGLangEngineTGSOPDResult:
    use_triton_only_environment()

    import sglang as sgl
    from sglang.srt.utils.hf_transformers_utils import get_tokenizer

    engine_kwargs = build_engine_kwargs(config)
    teacher = None
    student = None
    try:
        teacher = sgl.Engine(model_path=teacher_model_path, **engine_kwargs)
        student = sgl.Engine(model_path=student_model_path, **engine_kwargs)
        tokenizer = get_tokenizer(student_model_path)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        return run_sglang_engine_paired_decode_with_engines(
            teacher=teacher,
            student=student,
            prompt_ids=prompt_ids,
            config=config,
        )
    finally:
        if student is not None:
            student.shutdown()
        if teacher is not None:
            teacher.shutdown()
```

- [ ] **Step 2: Run M3 unit tests**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_engine_paired_decode.py -v
```

Expected: all tests PASS.

## Task 3: Make smoke CLI a thin wrapper around M3 module

**Files:**
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/dual_engine_smoke.py`
- Modify: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_dual_engine_smoke.py`

- [ ] **Step 1: Update smoke tests to import reusable helpers from M3 module**

In `/workspace/sglang-tgsopd/test/srt/tgsopd/test_dual_engine_smoke.py`, change imports so helper tests import from `sglang.srt.tgsopd.engine_paired_decode` instead of `sglang.srt.tgsopd.dual_engine_smoke`:

```python
from sglang.srt.tgsopd.engine_paired_decode import (
    build_engine_kwargs,
    build_student_step_sampling_params,
    extract_single_output_id,
    extract_teacher_step_topk,
    use_triton_only_environment,
)
```

If the existing test refers to `_engine_kwargs` or `_use_triton_only_environment`, rename it to `build_engine_kwargs` or `use_triton_only_environment`.

- [ ] **Step 2: Replace CLI implementation**

Replace `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/dual_engine_smoke.py` with:

```python
from __future__ import annotations

import argparse
from typing import Optional

from sglang.srt.tgsopd.engine_paired_decode import (
    SGLangEngineTGSOPDConfig,
    run_sglang_engine_paired_decode,
)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run a low-memory dual-engine TGSOPD smoke test.")
    parser.add_argument("--teacher-model-path", required=True)
    parser.add_argument("--student-model-path", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=2)
    parser.add_argument("--mem-fraction-static", type=float, default=0.20)
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument("--sampling-backend", default="pytorch")
    parser.add_argument("--moe-runner-backend", default="triton")
    parser.add_argument("--fp8-gemm-runner-backend", default="triton")
    parser.add_argument("--max-total-tokens", type=int, default=2048)
    args = parser.parse_args(argv)

    print(f"[TGSOPD][smoke] loading teacher: {args.teacher_model_path}", flush=True)
    print(f"[TGSOPD][smoke] loading student: {args.student_model_path}", flush=True)
    result = run_sglang_engine_paired_decode(
        teacher_model_path=args.teacher_model_path,
        student_model_path=args.student_model_path,
        prompt=args.prompt,
        config=SGLangEngineTGSOPDConfig(
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            mem_fraction_static=args.mem_fraction_static,
            attention_backend=args.attention_backend,
            sampling_backend=args.sampling_backend,
            moe_runner_backend=args.moe_runner_backend,
            fp8_gemm_runner_backend=args.fp8_gemm_runner_backend,
            max_total_tokens=args.max_total_tokens,
        ),
    )
    for trace in result.traces:
        print(
            "[TGSOPD][smoke] "
            f"step={trace.step} sampled={trace.sampled_token_id} "
            f"in_topk=True topk={trace.teacher_topk_token_ids} "
            f"teacher_ms={trace.teacher_generate_ms:.3f} student_ms={trace.student_generate_ms:.3f}",
            flush=True,
        )
    print(f"[TGSOPD][smoke] generated_ids={result.generated_ids}", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run smoke helper tests**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_dual_engine_smoke.py test/srt/tgsopd/test_engine_paired_decode.py -v
```

Expected: all tests PASS.

## Task 4: Export M3 APIs

**Files:**
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`

- [ ] **Step 1: Add M3 imports**

Append these imports to `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`:

```python
from sglang.srt.tgsopd.engine_paired_decode import (
    SGLangEngineTGSOPDConfig,
    SGLangEngineTGSOPDResult,
    SGLangEngineTGSOPDStepTrace,
    build_engine_kwargs,
    run_sglang_engine_paired_decode,
    run_sglang_engine_paired_decode_with_engines,
)
```

Add these names to `__all__`:

```python
    "SGLangEngineTGSOPDConfig",
    "SGLangEngineTGSOPDResult",
    "SGLangEngineTGSOPDStepTrace",
    "build_engine_kwargs",
    "run_sglang_engine_paired_decode",
    "run_sglang_engine_paired_decode_with_engines",
```

- [ ] **Step 2: Run import check**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH python - <<'PY'
from sglang.srt.tgsopd import SGLangEngineTGSOPDConfig, run_sglang_engine_paired_decode
print(SGLangEngineTGSOPDConfig(top_k=16, max_new_tokens=2))
print(run_sglang_engine_paired_decode.__name__)
PY
```

Expected output contains:

```text
SGLangEngineTGSOPDConfig(top_k=16, max_new_tokens=2
run_sglang_engine_paired_decode
```

## Task 5: Verify M3 with local SGLang Engine smoke

**Files:**
- Verify only.

- [ ] **Step 1: Run full TGSOPD tests**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd -v
```

Expected: all tests PASS.

- [ ] **Step 2: Run M3 smoke on CUDA 0 with Triton/PyTorch backend**

Run:

```bash
cd /workspace/sglang-tgsopd
TRITON_CACHE_DIR=/tmp/tgsopd-triton-cache CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH python -m sglang.srt.tgsopd.dual_engine_smoke \
  --teacher-model-path /workspace/JustRL-DeepSeek-1.5B \
  --student-model-path /workspace/Qwen3-1.7B-Base \
  --prompt 'Solve 1+1. Answer briefly.' \
  --top-k 16 \
  --max-new-tokens 2 \
  --mem-fraction-static 0.20 \
  --attention-backend triton \
  --sampling-backend pytorch \
  --moe-runner-backend triton \
  --fp8-gemm-runner-backend triton
```

Expected:

```text
[TGSOPD][smoke] step=0 ... in_topk=True ...
[TGSOPD][smoke] step=1 ... in_topk=True ...
[TGSOPD][smoke] generated_ids=[...]
```

Exit code must be `0`.

## Self-Review

- Spec coverage: This plan keeps strict same-prefix teacher top-K student sampling and moves M2.3 from smoke-only code into a reusable SGLang Engine paired decode API. It does not implement production scheduler batching; that remains the next milestone after this reusable API is stable.
- Placeholder scan: No `TBD`, `TODO`, or unspecified code steps remain.
- Type consistency: The plan consistently uses `SGLangEngineTGSOPDConfig`, `SGLangEngineTGSOPDResult`, `SGLangEngineTGSOPDStepTrace`, `run_sglang_engine_paired_decode`, and `run_sglang_engine_paired_decode_with_engines`.
