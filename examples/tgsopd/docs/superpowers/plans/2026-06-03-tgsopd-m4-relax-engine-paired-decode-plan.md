# TGSOPD M4 Relax Engine Paired Decode Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Relax-side native-sglang paired-decode integration smoke path that uses the reusable SGLang M3 `engine_paired_decode` API instead of the legacy ZMQ coordinator / teacher fanout path.

**Architecture:** Keep M4 as an integration bridge, not a scheduler rewrite. Add a focused Relax helper that converts a `Sample` + sampling params into a call to `sglang.srt.tgsopd.run_sglang_engine_paired_decode`, then writes generated tokens, decoded text, timing metadata, teacher top-K traces, and logprob placeholders back to the `Sample`. Wire this helper behind `--tgsopd-mode native-sglang` through a custom generate function so examples can run it without changing the normal rollout HTTP path yet.

**Tech Stack:** Relax Python 3.10+, SGLang `/workspace/sglang-tgsopd` Python package, existing `Sample`, existing `custom_generate_function_path`, pytest, Triton/PyTorch SGLang backends.

---

## File Structure

- Create: `/workspace/Relax/relax/algorithms/tgsopd/native_engine_generate.py`
  - Responsibility: Relax-side adapter from `Sample` to SGLang M3 paired decode API.
  - Defines pure helpers for config construction, prompt token selection, result-to-sample update, and an async `generate_native_engine_tgsopd` entrypoint compatible with Relax custom generation.
- Create: `/workspace/Relax/tests/algorithms/tgsopd/test_native_engine_generate.py`
  - Responsibility: unit-test the adapter without loading real models by monkeypatching the SGLang paired decode function and using a fake tokenizer.
- Modify: `/workspace/Relax/examples/tgsopd/smoke_preset.sh`
  - Responsibility: when `TGSOPD_MODE=native-sglang`, set `CUSTOM_GENERATE_FUNCTION_PATH=relax.algorithms.tgsopd.native_engine_generate.generate_native_engine_tgsopd` for smoke runs.
- Modify: `/workspace/Relax/examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
  - Responsibility: pass `--custom-generate-function-path` only when requested by env, preserving legacy behavior.
- Modify: `/workspace/Relax/examples/tgsopd/README.md`
  - Responsibility: document that native-sglang M4 uses SGLang Engine paired decode as an integration smoke path, while speculative TGSOPD remains future optimization.

## Task 1: Add failing tests for Relax native Engine adapter

**Files:**
- Create: `/workspace/Relax/tests/algorithms/tgsopd/test_native_engine_generate.py`

- [ ] **Step 1: Write failing tests**

Create `/workspace/Relax/tests/algorithms/tgsopd/test_native_engine_generate.py` with:

```python
from argparse import Namespace
from types import SimpleNamespace

import pytest

from relax.utils.types import Sample


class FakeTokenizer:
    def __init__(self):
        self.decoded: list[list[int]] = []

    def decode(self, token_ids, skip_special_tokens=True):
        self.decoded.append(list(token_ids))
        return "<decoded:" + ",".join(str(x) for x in token_ids) + ">"


class FakeTrace:
    def __init__(self, step, prefix_ids, teacher_topk_token_ids, sampled_token_id):
        self.step = step
        self.prefix_ids = prefix_ids
        self.teacher_topk_token_ids = teacher_topk_token_ids
        self.sampled_token_id = sampled_token_id
        self.teacher_generate_ms = 1.0
        self.student_generate_ms = 2.0


class FakeResult:
    prompt_ids = [10, 11]
    generated_ids = [220, 16]
    traces = [
        FakeTrace(0, [10, 11], [220, 5], 220),
        FakeTrace(1, [10, 11, 220], [16, 17], 16),
    ]
    total_tokens_per_second = 12.5


def _args(**overrides):
    values = dict(
        use_tgsopd=True,
        tgsopd_mode="native-sglang",
        tgsopd_top_k=16,
        tgsopd_teacher_load="/models/teacher",
        opd_teacher_load=None,
        tgsopd_teacher_temperature=1.0,
        tgsopd_native_mem_fraction_static=0.20,
        tgsopd_native_attention_backend="triton",
        tgsopd_native_sampling_backend="pytorch",
        tgsopd_native_moe_runner_backend="triton",
        tgsopd_native_fp8_gemm_runner_backend="triton",
        tgsopd_native_max_total_tokens=2048,
        eos_token_id=151643,
    )
    values.update(overrides)
    return Namespace(**values)


def test_build_native_engine_config_uses_tgsopd_args():
    from relax.algorithms.tgsopd.native_engine_generate import build_native_engine_config

    config = build_native_engine_config(_args(), {"max_new_tokens": 3})

    assert config.top_k == 16
    assert config.max_new_tokens == 3
    assert config.mem_fraction_static == 0.20
    assert config.attention_backend == "triton"
    assert config.sampling_backend == "pytorch"
    assert config.moe_runner_backend == "triton"
    assert config.fp8_gemm_runner_backend == "triton"
    assert config.max_total_tokens == 2048
    assert config.eos_token_id == 151643


def test_resolve_teacher_model_path_prefers_tgsopd_teacher_load():
    from relax.algorithms.tgsopd.native_engine_generate import resolve_teacher_model_path

    assert resolve_teacher_model_path(_args(tgsopd_teacher_load="/teacher-a", opd_teacher_load="/teacher-b")) == "/teacher-a"
    assert resolve_teacher_model_path(_args(tgsopd_teacher_load=None, opd_teacher_load="/teacher-b")) == "/teacher-b"


def test_resolve_teacher_model_path_requires_teacher():
    from relax.algorithms.tgsopd.native_engine_generate import resolve_teacher_model_path

    with pytest.raises(ValueError, match="requires --tgsopd-teacher-load"):
        resolve_teacher_model_path(_args(tgsopd_teacher_load=None, opd_teacher_load=None))


def test_apply_paired_decode_result_updates_sample_tokens_text_and_metadata():
    from relax.algorithms.tgsopd.native_engine_generate import apply_paired_decode_result_to_sample

    sample = Sample(prompt="prompt", tokens=[10, 11], rollout_tokens=[10, 11], metadata={})
    tokenizer = FakeTokenizer()

    updated = apply_paired_decode_result_to_sample(sample, FakeResult(), tokenizer)

    assert updated is sample
    assert sample.tokens == [10, 11, 220, 16]
    assert sample.rollout_tokens == [10, 11, 220, 16]
    assert sample.response == "<decoded:220,16>"
    assert sample.response_length == 2
    assert sample.teacher_topk_token_ids == [[220, 5], [16, 17]]
    assert sample.rollout_log_probs == []
    assert sample.metadata["tgsopd_native"]["generated_ids"] == [220, 16]
    assert sample.metadata["tgsopd_native"]["total_tokens_per_second"] == 12.5


@pytest.mark.asyncio
async def test_generate_native_engine_tgsopd_calls_sglang_runner(monkeypatch):
    import relax.algorithms.tgsopd.native_engine_generate as module

    calls = []

    def fake_runner(**kwargs):
        calls.append(kwargs)
        return FakeResult()

    monkeypatch.setattr(module, "run_sglang_engine_paired_decode", fake_runner)
    monkeypatch.setattr(module, "get_tokenizer", lambda _path: FakeTokenizer())

    sample = Sample(prompt="prompt", tokens=[10, 11], rollout_tokens=[10, 11], metadata={})
    updated = await module.generate_native_engine_tgsopd(
        _args(),
        sample,
        {"max_new_tokens": 2},
        evaluation=False,
    )

    assert updated.response_length == 2
    assert calls[0]["teacher_model_path"] == "/models/teacher"
    assert calls[0]["student_model_path"] == "/workspace/Qwen3-1.7B-Base"
    assert calls[0]["prompt"] == "prompt"
    assert calls[0]["prompt_ids"] == [10, 11]
    assert calls[0]["config"].max_new_tokens == 2


@pytest.mark.asyncio
async def test_generate_native_engine_tgsopd_rejects_evaluation():
    from relax.algorithms.tgsopd.native_engine_generate import generate_native_engine_tgsopd

    with pytest.raises(ValueError, match="does not support evaluation"):
        await generate_native_engine_tgsopd(_args(), Sample(prompt="p"), {"max_new_tokens": 1}, evaluation=True)
```

- [ ] **Step 2: Run tests to verify RED**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_engine_generate.py -v
```

Expected: FAIL during collection or first test with `ModuleNotFoundError: No module named 'relax.algorithms.tgsopd.native_engine_generate'`.

## Task 2: Implement Relax native Engine generate adapter

**Files:**
- Create: `/workspace/Relax/relax/algorithms/tgsopd/native_engine_generate.py`

- [ ] **Step 1: Implement adapter module**

Create `/workspace/Relax/relax/algorithms/tgsopd/native_engine_generate.py` with:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from argparse import Namespace
from typing import Any

from relax.utils.types import Sample
from sglang.srt.tgsopd import SGLangEngineTGSOPDConfig, run_sglang_engine_paired_decode
from sglang.srt.utils.hf_transformers_utils import get_tokenizer


def resolve_teacher_model_path(args: Namespace) -> str:
    teacher_model_path = getattr(args, "tgsopd_teacher_load", None) or getattr(args, "opd_teacher_load", None)
    if not teacher_model_path:
        raise ValueError("native Engine TGSOPD requires --tgsopd-teacher-load or --opd-teacher-load")
    return str(teacher_model_path)


def resolve_student_model_path(args: Namespace) -> str:
    model_path = getattr(args, "load", None) or getattr(args, "model_path", None)
    if not model_path:
        # The local M2/M3 smoke workspace uses this default; training scripts should pass --load.
        return "/workspace/Qwen3-1.7B-Base"
    return str(model_path)


def build_native_engine_config(args: Namespace, sampling_params: dict[str, Any]) -> SGLangEngineTGSOPDConfig:
    return SGLangEngineTGSOPDConfig(
        top_k=int(getattr(args, "tgsopd_top_k", 32)),
        max_new_tokens=int(sampling_params.get("max_new_tokens", 1)),
        mem_fraction_static=float(getattr(args, "tgsopd_native_mem_fraction_static", 0.20)),
        attention_backend=str(getattr(args, "tgsopd_native_attention_backend", "triton")),
        sampling_backend=str(getattr(args, "tgsopd_native_sampling_backend", "pytorch")),
        moe_runner_backend=str(getattr(args, "tgsopd_native_moe_runner_backend", "triton")),
        fp8_gemm_runner_backend=str(getattr(args, "tgsopd_native_fp8_gemm_runner_backend", "triton")),
        max_total_tokens=int(getattr(args, "tgsopd_native_max_total_tokens", 2048)),
        eos_token_id=int(getattr(args, "eos_token_id", 0) or 0),
    )


def apply_paired_decode_result_to_sample(sample: Sample, result: Any, tokenizer: Any) -> Sample:
    generated_ids = [int(x) for x in result.generated_ids]
    if not sample.tokens:
        sample.tokens = list(result.prompt_ids)
    if not sample.rollout_tokens:
        sample.rollout_tokens = list(result.prompt_ids)

    sample.tokens = list(sample.tokens) + generated_ids
    sample.rollout_tokens = list(sample.rollout_tokens) + generated_ids
    sample.response_length += len(generated_ids)
    sample.response += tokenizer.decode(generated_ids, skip_special_tokens=True)
    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.teacher_topk_token_ids = [list(trace.teacher_topk_token_ids) for trace in result.traces]
    sample.metadata["tgsopd_native"] = {
        "generated_ids": generated_ids,
        "total_tokens_per_second": float(result.total_tokens_per_second),
        "steps": [
            {
                "step": int(trace.step),
                "sampled_token_id": int(trace.sampled_token_id),
                "teacher_topk_token_ids": list(trace.teacher_topk_token_ids),
                "teacher_generate_ms": float(trace.teacher_generate_ms),
                "student_generate_ms": float(trace.student_generate_ms),
            }
            for trace in result.traces
        ],
    }
    return sample


async def generate_native_engine_tgsopd(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    if evaluation:
        raise ValueError("native Engine TGSOPD custom generation does not support evaluation")
    if getattr(args, "tgsopd_mode", None) != "native-sglang":
        raise ValueError("generate_native_engine_tgsopd requires --tgsopd-mode native-sglang")

    teacher_model_path = resolve_teacher_model_path(args)
    student_model_path = resolve_student_model_path(args)
    prompt_ids = list(sample.rollout_tokens or sample.tokens)
    result = run_sglang_engine_paired_decode(
        teacher_model_path=teacher_model_path,
        student_model_path=student_model_path,
        prompt=str(sample.prompt),
        prompt_ids=prompt_ids if prompt_ids else None,
        config=build_native_engine_config(args, sampling_params),
    )
    tokenizer = get_tokenizer(student_model_path)
    return apply_paired_decode_result_to_sample(sample, result, tokenizer)
```

- [ ] **Step 2: If M3 runner does not accept `prompt_ids`, update it**

Modify `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_paired_decode.py` function `run_sglang_engine_paired_decode` signature to accept optional prompt ids:

```python
def run_sglang_engine_paired_decode(
    *,
    teacher_model_path: str,
    student_model_path: str,
    prompt: str,
    config: SGLangEngineTGSOPDConfig,
    prompt_ids: Sequence[int] | None = None,
) -> SGLangEngineTGSOPDResult:
```

Inside the function, replace:

```python
tokenizer = get_tokenizer(student_model_path)
prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
```

with:

```python
if prompt_ids is None:
    tokenizer = get_tokenizer(student_model_path)
    resolved_prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
else:
    resolved_prompt_ids = list(prompt_ids)
```

and pass `resolved_prompt_ids` into `run_sglang_engine_paired_decode_with_engines`.

- [ ] **Step 3: Run adapter tests**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_engine_generate.py -v
```

Expected: all tests PASS.

## Task 3: Add native Engine backend arguments to Relax TGSOPD args

**Files:**
- Modify: `/workspace/Relax/relax/algorithms/tgsopd/arguments.py`
- Modify: `/workspace/Relax/tests/algorithms/tgsopd/test_native_engine_generate.py`

- [ ] **Step 1: Add parser test**

Append to `/workspace/Relax/tests/algorithms/tgsopd/test_native_engine_generate.py`:

```python
def test_tgsopd_native_engine_args_parse_defaults():
    import argparse

    from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments

    parser = argparse.ArgumentParser()
    add_tgsopd_arguments(parser)
    args = parser.parse_args([])

    assert args.tgsopd_native_mem_fraction_static == 0.20
    assert args.tgsopd_native_attention_backend == "triton"
    assert args.tgsopd_native_sampling_backend == "pytorch"
    assert args.tgsopd_native_moe_runner_backend == "triton"
    assert args.tgsopd_native_fp8_gemm_runner_backend == "triton"
    assert args.tgsopd_native_max_total_tokens == 2048
```

- [ ] **Step 2: Run parser test to verify RED**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_engine_generate.py::test_tgsopd_native_engine_args_parse_defaults -v
```

Expected: FAIL with `AttributeError` for missing `tgsopd_native_mem_fraction_static`.

- [ ] **Step 3: Add CLI arguments**

In `/workspace/Relax/relax/algorithms/tgsopd/arguments.py`, before `return parser`, add:

```python
    group.add_argument(
        "--tgsopd-native-mem-fraction-static",
        type=float,
        default=0.20,
        help="native-sglang Engine smoke path static memory fraction for both teacher and student engines.",
    )
    group.add_argument(
        "--tgsopd-native-attention-backend",
        type=str,
        default="triton",
        help="native-sglang Engine smoke path attention backend; use triton first to avoid FlashInfer issues.",
    )
    group.add_argument(
        "--tgsopd-native-sampling-backend",
        type=str,
        default="pytorch",
        help="native-sglang Engine smoke path sampling backend.",
    )
    group.add_argument(
        "--tgsopd-native-moe-runner-backend",
        type=str,
        default="triton",
        help="native-sglang Engine smoke path MoE runner backend.",
    )
    group.add_argument(
        "--tgsopd-native-fp8-gemm-runner-backend",
        type=str,
        default="triton",
        help="native-sglang Engine smoke path FP8 GEMM runner backend.",
    )
    group.add_argument(
        "--tgsopd-native-max-total-tokens",
        type=int,
        default=2048,
        help="native-sglang Engine smoke path max_total_tokens for both teacher and student engines.",
    )
```

- [ ] **Step 4: Run parser test to verify GREEN**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_engine_generate.py::test_tgsopd_native_engine_args_parse_defaults -v
```

Expected: PASS.

## Task 4: Wire example smoke env to custom generate function

**Files:**
- Modify: `/workspace/Relax/examples/tgsopd/smoke_preset.sh`
- Modify: `/workspace/Relax/examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`
- Test: `/workspace/Relax/tests/algorithms/tgsopd/test_native_engine_generate.py`

- [ ] **Step 1: Add shell-command construction test**

Append to `/workspace/Relax/tests/algorithms/tgsopd/test_native_engine_generate.py`:

```python
def test_native_engine_custom_generate_path_value():
    from relax.algorithms.tgsopd.native_engine_generate import NATIVE_ENGINE_GENERATE_FUNCTION_PATH

    assert NATIVE_ENGINE_GENERATE_FUNCTION_PATH == (
        "relax.algorithms.tgsopd.native_engine_generate.generate_native_engine_tgsopd"
    )
```

- [ ] **Step 2: Add constant to adapter**

At the top of `/workspace/Relax/relax/algorithms/tgsopd/native_engine_generate.py` after imports, add:

```python
NATIVE_ENGINE_GENERATE_FUNCTION_PATH = "relax.algorithms.tgsopd.native_engine_generate.generate_native_engine_tgsopd"
```

- [ ] **Step 3: Modify smoke preset**

In `/workspace/Relax/examples/tgsopd/smoke_preset.sh`, inside the native-sglang mode branch, export:

```bash
export CUSTOM_GENERATE_FUNCTION_PATH="relax.algorithms.tgsopd.native_engine_generate.generate_native_engine_tgsopd"
```

- [ ] **Step 4: Modify run script to pass custom function path**

In `/workspace/Relax/examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh`, add argument construction near the other optional flags:

```bash
CUSTOM_GENERATE_ARGS=()
if [ -n "${CUSTOM_GENERATE_FUNCTION_PATH:-}" ]; then
    CUSTOM_GENERATE_ARGS+=(--custom-generate-function-path "${CUSTOM_GENERATE_FUNCTION_PATH}")
fi
```

Then add this expansion to the Python training command:

```bash
    "${CUSTOM_GENERATE_ARGS[@]}" \
```

- [ ] **Step 5: Run targeted tests**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd/test_native_engine_generate.py tests/algorithms/tgsopd/test_native_mode_payload.py -v
```

Expected: all tests PASS.

## Task 5: Document M4 route and future speculative optimization

**Files:**
- Modify: `/workspace/Relax/examples/tgsopd/README.md`

- [ ] **Step 1: Add README section**

In `/workspace/Relax/examples/tgsopd/README.md`, near the native-sglang description, add:

```markdown
### Native SGLang Engine paired decode route (M4)

`TGSOPD_MODE=native-sglang` currently targets the strict paired-decode mainline. The smoke path uses the reusable SGLang Engine paired decode API from `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/engine_paired_decode.py` through Relax's custom generation hook:

```text
relax.algorithms.tgsopd.native_engine_generate.generate_native_engine_tgsopd
```

This path keeps the strict invariant: every accepted student token is sampled under the teacher top-K for the same prefix. It uses Triton/PyTorch backends first to avoid FlashInfer environment issues:

```text
attention_backend=triton
sampling_backend=pytorch
moe_runner_backend=triton
fp8_gemm_runner_backend=triton
```

For large-teacher/small-student settings, teacher decode can still be the bottleneck. The future optimization direction is speculative/MTP-style TGSOPD: student drafts multiple tokens, teacher verifies a chunk, and only the accepted prefix is kept. That is not the current M4 implementation target.
```

- [ ] **Step 2: Run markdown grep check**

Run:

```bash
cd /workspace/Relax
grep -n "Native SGLang Engine paired decode route\|speculative/MTP-style TGSOPD" examples/tgsopd/README.md
```

Expected: both phrases are printed with line numbers.

## Task 6: Verify M4 integration surface

**Files:**
- Verify only.

- [ ] **Step 1: Run Relax TGSOPD tests**

Run:

```bash
cd /workspace/Relax
PYTHONPATH=/workspace/Relax:/workspace/sglang-tgsopd/python:$PYTHONPATH pytest tests/algorithms/tgsopd -v
```

Expected: all tests PASS.

- [ ] **Step 2: Run SGLang TGSOPD tests remain green**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd -v
```

Expected: all tests PASS.

- [ ] **Step 3: Run M3/M4 CUDA smoke through SGLang CLI**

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

Expected: exit code `0` and output includes two `in_topk=True` trace lines.

## Self-Review

- Spec coverage: This plan implements the approved route: continue strict paired decode as mainline and record speculative TGSOPD as future optimization. It integrates M3 at Relax/example level without jumping to SGLang API/scheduler changes.
- Placeholder scan: No `TBD`, `TODO`, or undefined implementation steps remain.
- Type consistency: The plan consistently uses `generate_native_engine_tgsopd`, `build_native_engine_config`, `resolve_teacher_model_path`, `apply_paired_decode_result_to_sample`, and M3 `run_sglang_engine_paired_decode`.
