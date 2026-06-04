# TGSOPD M2 Offline Paired Decode POC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline paired decode POC that proves the strict TGSOPD loop with teacher top-K constraining student sampling under the same prefix.

**Architecture:** Add a focused `paired_decode_poc.py` module under `sglang.srt.tgsopd` with a testable engine adapter protocol. Unit tests use fake teacher/student engines so correctness does not require loading real models; the CLI path can later wrap real SGLang `Engine` instances.

**Tech Stack:** Python 3.12, dataclasses, PyTorch tensors for logits/masking, existing `apply_teacher_topk_mask`, pytest.

---

## File Structure

- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/paired_decode_poc.py`
  - Responsibility: offline paired decode loop, trace dataclasses, fake-friendly engine protocol, optional CLI skeleton.
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`
  - Responsibility: export paired decode APIs.
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_paired_decode_poc.py`
  - Responsibility: tests for strict same-prefix semantics, teacher top-K membership, tokenizer/vocab checks, and timing fields.

## Task 1: Add paired decode POC tests

**Files:**
- Create: `/workspace/sglang-tgsopd/test/srt/tgsopd/test_paired_decode_poc.py`

- [ ] **Step 1: Write failing tests**

Create tests that import `run_paired_decode`, `TGSOPDDecodeConfig`, and `FakeLogitsEngine` expectations. Tests must cover:

1. sampled tokens always come from teacher top-K;
2. teacher and student prefixes are identical before each step;
3. vocab mismatch is rejected;
4. timing fields are present and non-negative.

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_paired_decode_poc.py -v
```

Expected: collection/import failure because `paired_decode_poc.py` does not exist.

## Task 2: Implement minimal paired decode loop

**Files:**
- Create: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/paired_decode_poc.py`
- Modify: `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/__init__.py`

- [ ] **Step 1: Add dataclasses and protocol**

Implement:

```python
@dataclass(frozen=True)
class TGSOPDDecodeConfig:
    top_k: int
    max_new_tokens: int
    eos_token_id: int | None = None
    require_same_vocab_size: bool = True

@dataclass(frozen=True)
class TGSOPDStepTrace:
    step: int
    prefix_ids: list[int]
    teacher_topk_token_ids: list[int]
    sampled_token_id: int
    teacher_forward_ms: float
    student_forward_ms: float
    mask_sample_ms: float

@dataclass(frozen=True)
class TGSOPDDecodeResult:
    prompt_ids: list[int]
    generated_ids: list[int]
    traces: list[TGSOPDStepTrace]
    total_tokens_per_second: float
```

Define the engine protocol as any object with:

```python
vocab_size: int
next_token_logits(prefix_ids: Sequence[int]) -> torch.Tensor
```

- [ ] **Step 2: Implement `run_paired_decode`**

Loop for `max_new_tokens`:

1. copy current prefix;
2. call teacher logits on prefix;
3. compute teacher top-K ids;
4. call student logits on same prefix;
5. apply `apply_teacher_topk_mask`;
6. greedy sample by `argmax` for deterministic POC;
7. assert sampled token is in teacher top-K;
8. append to generated ids and prefix;
9. stop on eos if configured;
10. record timings.

- [ ] **Step 3: Export APIs**

Update `__init__.py` to export the paired decode dataclasses and `run_paired_decode`.

- [ ] **Step 4: Run tests and verify GREEN**

Run:

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd/test_paired_decode_poc.py -v
```

Expected: all paired decode POC tests pass.

## Task 3: Run full TGSOPD focused verification

**Files:**
- Verify only.

- [ ] **Step 1: Run all TGSOPD SGLang tests**

```bash
cd /workspace/sglang-tgsopd
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH pytest test/srt/tgsopd -v
```

Expected: sampler mask tests and paired decode tests pass.

- [ ] **Step 2: Verify import path**

```bash
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH python - <<'PY'
import sglang
from sglang.srt.tgsopd import run_paired_decode
print(sglang.__file__)
print(run_paired_decode.__name__)
PY
```

Expected: `/workspace/sglang-tgsopd/python/sglang/__init__.py` and `run_paired_decode`.

## Self-Review

Spec coverage:
- M2 offline paired decode loop: Task 2.
- Same-prefix semantics: tests in Task 1.
- Teacher top-K membership: tests in Task 1.
- Tokenizer/vocab check: represented by vocab-size check in Task 1/2.
- Timing output: trace/result tests in Task 1.

Deferred:
- Real SGLang Engine/model loading CLI is intentionally left for the next M2 sub-slice after the pure loop is validated, because loading models is not suitable for unit tests.
