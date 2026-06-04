# TGSOPD M2.3 Dual Engine Smoke Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and run a CUDA_VISIBLE_DEVICES=0 smoke runner that loads teacher and student SGLang Engines simultaneously and performs same-prefix step-by-step TGSOPD decoding with minimum memory settings.

**Architecture:** Reuse the existing M1 sampler mask path by sending one-token student `Engine.generate` calls with `sampling_params.custom_params.tgsopd_teacher_topk_token_ids`. At each step, query the teacher Engine for one token with `return_logprob=True, top_logprobs_num=K` on the current shared prefix, parse teacher top-K, then query the student Engine on the same prefix under that top-K mask and append the student's sampled token.

**Tech Stack:** Python 3.12, SGLang `Engine`, CUDA device 0, existing `extract_output_topk_token_ids`, pytest, bash.

---

## File Structure

- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/dual_engine_smoke.py`
  - Responsibility: CLI and reusable functions for same-prefix dual-engine TGSOPD smoke.
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`
  - Responsibility: export reusable smoke helper functions.
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_dual_engine_smoke.py`
  - Responsibility: unit-test response parsing and student payload construction without loading models.

## Task 1: Add tests for one-step response helpers

**Files:**
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_dual_engine_smoke.py`

- [ ] Write failing tests for:
  - extracting output ids from SGLang Engine response;
  - building one-token student sampling params with `custom_params.tgsopd_teacher_topk_token_ids`;
  - rejecting teacher one-step responses without top-K data.

- [ ] Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_dual_engine_smoke.py -v
```

Expected: import failure for `sglang.srt.tgsopd.dual_engine_smoke`.

## Task 2: Implement dual-engine smoke helpers and CLI

**Files:**
- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/dual_engine_smoke.py`
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`

- [ ] Implement helper functions:

```python
extract_single_output_id(response: dict) -> int
build_student_step_sampling_params(teacher_topk_token_ids: list[int]) -> dict
run_dual_engine_tgsopd_smoke(...)
```

- [ ] Implement CLI args:

```text
--teacher-model-path
--student-model-path
--prompt
--top-k
--max-new-tokens
--mem-fraction-static
--attention-backend
--sampling-backend
```

- [ ] Use minimum-memory Engine kwargs:

```python
{
  "tp_size": 1,
  "mem_fraction_static": args.mem_fraction_static,
  "disable_radix_cache": True,
  "attention_backend": args.attention_backend,
  "sampling_backend": args.sampling_backend,
  "log_level": "warning",
}
```

- [ ] Run tests until green.

## Task 3: Run CUDA_VISIBLE_DEVICES=0 manual smoke

**Files:** verify only.

- [ ] Run with current local models:

```bash
cd /workspace/sglang-tgsopd
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH python -m sglang.srt.tgsopd.dual_engine_smoke \
  --teacher-model-path /workspace/JustRL-DeepSeek-1.5B \
  --student-model-path /workspace/Qwen3-1.7B-Base \
  --prompt 'Solve 1+1. Answer briefly.' \
  --top-k 16 \
  --max-new-tokens 2 \
  --mem-fraction-static 0.20 \
  --attention-backend triton \
  --sampling-backend pytorch
```

Expected: both engines load on visible GPU 0, two TGSOPD steps run, every sampled token is reported as inside teacher top-K.

## Self-Review

This plan covers simultaneous teacher/student Engine loading on CUDA device 0 and keeps memory low via `mem_fraction_static=0.20`, `tp_size=1`, `disable_radix_cache=True`, short prompt, and `max_new_tokens=2`. It does not implement production scheduler integration; that remains M3.
