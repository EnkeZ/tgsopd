# TGSOPD Native SGLang Design

Date: 2026-06-03

## Purpose

TGSOPD requires the student rollout to sample every next token from the teacher model's top-K candidates under the same prefix, while still using the student's own logits within that hard constraint. The current implementation in Relax is correct in spirit but slow because it coordinates two independent SGLang `/generate` requests through Python custom logit processors and an external ZMQ coordinator on every decode step.

This design describes a staged path to move TGSOPD's per-token synchronization into SGLang, while keeping the existing Relax TGSOPD path as a baseline and fallback during development.

## Non-Negotiable Semantics

For prompt token ids `P` and previously sampled student tokens `Y_0:t`, define:

```text
prefix_t = P + Y_0:t
teacher_logits_t = Teacher(prefix_t).next_token_logits
teacher_topk_t = top_k(teacher_logits_t, K)
student_logits_t = Student(prefix_t).next_token_logits
student_logits_t[token not in teacher_topk_t] = -inf
y_t = sample(student_logits_t)
```

Then append `y_t` to both the student and teacher decode state:

```text
student prefix = P + Y_0:t + [y_t]
teacher prefix = P + Y_0:t + [y_t]
```

The implementation must never silently fall back to unconstrained student sampling when native TGSOPD fails. Failing fast is preferable to producing invalid training data.

## Current Legacy Architecture and Bottlenecks

Important current files:

```text
Relax/relax/algorithms/tgsopd/student_logit_processor.py
Relax/relax/algorithms/tgsopd/teacher_logit_processor.py
Relax/relax/algorithms/tgsopd/coordinator.py
Relax/relax/algorithms/tgsopd/channel.py
Relax/relax/algorithms/tgsopd/teacher_fanout.py
Relax/relax/algorithms/tgsopd/sglang_integration.py
Relax/relax/engine/rollout/sglang_rollout.py
Relax/examples/tgsopd/
```

Current flow:

```text
Relax rollout
  ├─ POST student /generate
  │    └─ student CustomLogitProcessor waits for teacher top-K
  └─ POST teacher /generate
       └─ teacher CustomLogitProcessor computes top-K and waits for forced student token

student LP ↔ ZMQ coordinator ↔ teacher LP
```

Primary bottlenecks:

1. Every decode token creates a synchronization barrier between student and teacher.
2. Teacher top-K currently leaves the efficient tensor path through operations such as GPU-to-CPU conversion and Python list serialization.
3. SGLang sees two independent requests, so its scheduler cannot optimize the paired relationship.
4. Relax's `teacher_fanout.py` makes the teacher request lifecycle part of rollout latency.
5. Long response lengths, large batches, and `n > 1` amplify all per-token Python/ZMQ overhead.

## SGLang Baseline and Development Checkout

The current Relax container imports SGLang from:

```text
/sgl-workspace/sglang/python/sglang
```

Observed runtime baseline:

```text
sglang.__version__ = 0.5.9
commit = bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2
```

Relax Dockerfile baseline:

```text
BASE_IMAGE=lmsysorg/sglang:v0.5.9
clone sgl-project/sglang:update-transformers-v5
rsync python/sglang into /sgl-workspace/sglang/python/sglang
apply Relax/docker/patch/latest/sglang.patch
```

Development should not directly modify `/sgl-workspace/sglang`. Instead, create a reproducible checkout:

```text
/workspace/sglang-tgsopd
```

The checkout should match the observed SGLang commit and include Relax's SGLang patch. The container should then import from this checkout with:

```bash
export PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH
```

Verification command:

```bash
PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH \
python -c "import sglang; print(sglang.__file__); print(getattr(sglang, '__version__', None))"
```

Expected import path:

```text
/workspace/sglang-tgsopd/python/sglang/__init__.py
```

## SGLang Layer Knowledge Map

For this task, SGLang can be viewed as five layers:

```text
HTTP / API layer
        ↓
Tokenizer / request manager
        ↓
Scheduler
        ↓
Model runner / forward batch
        ↓
Sampler
```

The currently identified files include:

```text
/sgl-workspace/sglang/python/sglang/srt/entrypoints/http_server.py
/sgl-workspace/sglang/python/sglang/srt/entrypoints/http_server_engine.py
/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py
/sgl-workspace/sglang/python/sglang/srt/layers/sampler.py
```

Each SGLang change should be documented in this format:

```text
Knowledge point: what this SGLang layer normally does
Current bottleneck: why TGSOPD is slow here
Design change: what will be inserted or replaced
Verification: how to prove correctness and speed
```

## Recommended Route

Use a staged route:

```text
M0: Establish SGLang reproducible development baseline
M1: SGLang sampler guided mask POC
M2: Offline paired decode POC
M3: SGLang native request/controller integration
M4: Relax native-sglang mode and performance comparison
```

This avoids rewriting the whole scheduler before proving the essential semantics.

## M0: Reproducible SGLang Baseline

Goal: create `/workspace/sglang-tgsopd` and make Python import SGLang from it.

Steps:

1. Clone or otherwise prepare SGLang under `/workspace/sglang-tgsopd`.
2. Check out commit `bbe9c7eeb520b0a67e92d133dfc137a3688dc7f2` if available from upstream history.
3. Apply `Relax/docker/patch/latest/sglang.patch` or reproduce the container's effective SGLang source state if the patch cannot be applied cleanly from that commit.
4. Set `PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH` for native TGSOPD runs.
5. Verify `import sglang` resolves to the checkout.

Success criteria:

```text
import path = /workspace/sglang-tgsopd/python/sglang/__init__.py
version = 0.5.9
SGLang changes are visible in git diff under /workspace/sglang-tgsopd
```

## M1: Sampler Guided Mask POC

The SGLang sampler currently lives at:

```text
/workspace/sglang-tgsopd/python/sglang/srt/layers/sampler.py
```

Its `Sampler.forward()` receives `logits_output.next_token_logits` and decides the next token after custom logit processors, NaN handling, temperature, top-k/top-p/min-p, and logprob attachment.

Add a TGSOPD hard-mask hook after logits preprocessing and before normal sampling:

```text
logits = logits_output.next_token_logits
logits = self._preprocess_logits(logits, sampling_info)
logits = self._apply_tgsopd_teacher_topk_mask(logits, sampling_info)
```

Mask semantics:

```text
student_logits[b, token_id] remains unchanged if token_id is in teacher_topk_token_ids[b]
student_logits[b, token_id] = -inf otherwise
```

Ordering with normal sampling:

```text
1. teacher top-K hard mask
2. temperature scaling
3. student top-p/top-k/min-p shaping
4. sample
```

Error handling:

- Empty teacher top-K is an error.
- Out-of-vocabulary top-K token id is an error.
- All `-inf` after mask is an error.
- TGSOPD failure must not fall back to normal student sampling.

Tests:

1. Greedy sampling cannot select a token outside teacher top-K.
2. Random sampling repeatedly produces only teacher top-K tokens.
3. Empty top-K fails.
4. Out-of-range token id fails.
5. All-masked logits fail.
6. Non-TGSOPD requests keep the original sampler behavior.

## M2: Offline Paired Decode POC

Add a research/POC entry under:

```text
/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/
```

The POC does not need to serve HTTP or integrate with Relax. Its purpose is to prove strict paired decode semantics using SGLang internals.

POC loop:

```text
for each decode step:
    teacher forward on prompt + sampled tokens
    teacher top-K
    student forward on same prompt + sampled tokens
    hard-mask student logits by teacher top-K
    sample student token
    append sampled token to both teacher and student state
```

Required outputs:

```text
generated token ids
per-step sampled-token-in-teacher-topK check
teacher forward ms
student forward ms
mask/sampler ms
total tokens/s
```

Success criteria:

1. Every sampled token is in the teacher top-K for the same prefix.
2. Teacher and student prefixes remain identical at every step.
3. Tokenizer/vocab checks pass before decode begins.
4. Timing output identifies whether the bottleneck is teacher forward, student forward, mask/sampler, or orchestration.

## M3: Native SGLang Request / Controller

Expose native TGSOPD through SGLang's existing `/generate` path by adding a `tgsopd` payload field:

```json
{
  "text": "...",
  "sampling_params": {
    "temperature": 1.0,
    "max_new_tokens": 1024
  },
  "tgsopd": {
    "enabled": true,
    "mode": "native_sglang",
    "teacher_model_path": "/path/to/teacher",
    "top_k": 16,
    "teacher_temperature": 1.0,
    "require_same_tokenizer": true,
    "return_teacher_logprobs": true,
    "return_teacher_topk": false
  }
}
```

Internal config shape:

```python
@dataclass
class TGSOPDConfig:
    enabled: bool
    teacher_model_path: str
    top_k: int
    teacher_temperature: float = 1.0
    require_same_tokenizer: bool = True
    return_teacher_logprobs: bool = False
    return_teacher_topk: bool = False
```

Recommended first production-like implementation is a SGLang-level paired controller managing two engine/model states, not a full single-server dual-model scheduler rewrite. This corresponds to the route:

```text
offline POC → two-engine paired controller → optional single-server dual-model scheduler
```

Native response metadata should include at least:

```json
{
  "meta_info": {
    "tgsopd": {
      "native": true,
      "top_k": 16,
      "tokens_constrained": 123
    }
  }
}
```

Debug-only metadata may include teacher top-K ids and teacher logprobs. It must be disabled by default because long sequences and large batches would create high CPU/JSON overhead.

Success criteria:

1. Normal `/generate` behavior is unchanged for non-TGSOPD requests.
2. `/generate` with `tgsopd.enabled=true` enters the native path.
3. Native TGSOPD rejects simultaneous use of custom logit processors.
4. Native TGSOPD does not depend on the Relax ZMQ coordinator.
5. Native failures do not fall back to unconstrained sampling.

## Tokenizer and Vocab Checks

The fast path assumes teacher and student share token ids, which is usually expected for Qwen-family experiments. Startup must validate at least:

```text
student vocab size == teacher vocab size
student eos token id == teacher eos token id
student pad token id == teacher pad token id, if used
important special tokens match
```

If checks fail, native TGSOPD must refuse to run. Token remapping or text-level alignment is out of scope for this design.

## M4: Relax Native Mode

Relax should keep the existing TGSOPD path and add a mode switch:

```bash
--tgsopd-mode legacy-zmq|native-sglang
```

Default:

```text
legacy-zmq
```

Mode behavior:

```text
if not use_tgsopd:
    normal rollout
elif tgsopd_mode == "legacy-zmq":
    existing coordinator + custom logit processor + teacher fanout path
elif tgsopd_mode == "native-sglang":
    send tgsopd payload to SGLang native path
else:
    raise ValueError
```

Important Relax files:

```text
/workspace/Relax/relax/algorithms/tgsopd/arguments.py
/workspace/Relax/relax/algorithms/tgsopd/sglang_integration.py
/workspace/Relax/relax/algorithms/tgsopd/teacher_fanout.py
/workspace/Relax/relax/engine/rollout/sglang_rollout.py
/workspace/Relax/examples/tgsopd/start_all.sh
/workspace/Relax/examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
/workspace/Relax/examples/tgsopd/smoke_preset.sh
/workspace/Relax/examples/tgsopd/README.md
```

Native mode should:

1. Not start the ZMQ coordinator.
2. Not inject TGSOPD custom logit processors.
3. Not use `teacher_fanout.py` for per-token synchronization.
4. Set or validate `PYTHONPATH=/workspace/sglang-tgsopd/python:$PYTHONPATH`.
5. Inject the SGLang `tgsopd` payload.
6. Fail clearly if native SGLang support is unavailable.

Example commands:

```bash
SMOKE=1 TGSOPD_MODE=legacy-zmq bash examples/tgsopd/start_all.sh
SMOKE=1 TGSOPD_MODE=native-sglang bash examples/tgsopd/start_all.sh
```

During early development, `native-sglang` smoke may fail with a clear "native SGLang TGSOPD not implemented" error. It must not silently run the legacy path.

## Metrics and Performance Comparison

Track native metrics:

```text
tgsopd/native_fast_path_enabled
tgsopd/paired_decode_tokens_per_sec
tgsopd/teacher_forward_ms
tgsopd/student_forward_ms
tgsopd/topk_mask_ms
tgsopd/sampler_ms
tgsopd/request_total_ms
tgsopd/teacher_student_step_lag
```

Compare against legacy metrics and logs:

```text
rollout wall time
tokens/s
GPU utilization
coordinator paired_steps, for legacy only
active_requests, for legacy only
```

Native success requires both correctness and measurable performance improvement against `legacy-zmq` under comparable prompts, batch size, top-K, and max response length.

## Testing Plan

SGLang tests:

1. Unit tests for sampler hard mask.
2. Unit tests for invalid top-K handling.
3. Offline paired decode test with small prompts and short outputs.
4. Non-TGSOPD regression test for normal sampling.

Relax tests:

1. Argument parsing for `--tgsopd-mode`.
2. Payload injection test: `legacy-zmq` includes custom logit processor; `native-sglang` includes `tgsopd` payload and excludes custom logit processor.
3. Example smoke tests for both modes.
4. Native unavailable test: clear failure rather than silent fallback.

Manual verification:

1. Confirm import path points to `/workspace/sglang-tgsopd`.
2. Run legacy smoke and native smoke.
3. Compare tokens/s and rollout wall time.
4. Confirm every native sampled token belongs to teacher top-K in debug mode.

## Out of Scope

The following are deliberately out of scope for the first implementation plan:

1. Supporting teacher/student tokenizers with different vocabularies.
2. Text-level token mapping between teacher and student.
3. Removing the legacy ZMQ path.
4. Full single-server dual-model scheduler rewrite before the offline and two-engine POCs are validated.
5. Always returning full teacher top-K traces in production runs.

## Final Design Decision

Implement TGSOPD acceleration as a staged SGLang native path:

```text
/workspace/sglang-tgsopd development checkout
  ↓
sampler hard-mask POC
  ↓
offline paired decode POC
  ↓
SGLang native paired controller
  ↓
Relax --tgsopd-mode native-sglang integration
```

Keep `legacy-zmq` as the default and baseline until native TGSOPD proves strict semantic correctness and faster rollout performance.
