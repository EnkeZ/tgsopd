# TGSOPD Student-Speculative Native SGLang Design

Date: 2026-06-04
Status: design draft for implementation planning

## Background

The current native SGLang TGSOPD path removes the legacy ZMQ coordinator and teacher fanout process, but benchmark results only improved modestly versus `legacy-zmq`:

- `legacy-zmq`: roughly 30-50 ms per steady-state step in the small-model smoke benchmark.
- `native-sglang`: roughly 25 ms per steady-state step in the same benchmark.

This is expected because the strict paired-decode algorithm still performs two model forwards per generated token:

```text
for each output token:
  teacher forward(prefix) -> teacher top-K
  student forward(prefix) constrained to teacher top-K -> sampled token
```

The eliminated communication overhead is small compared with teacher and student forward time. For a large teacher such as 72B, teacher forward becomes the dominant bottleneck. Native SGLang strict paired decode is therefore a necessary architecture simplification, but not the final performance solution.

## Key Design Correction

SGLang already provides native speculative decoding workers, including EAGLE, EAGLE3, MTP, STANDALONE, NGRAM, and experimental SpecV2. The first TGSOPD speculative implementation should not reimplement EAGLE/MTP draft-tree logic manually.

Instead, the first implementation should reuse SGLang's native speculative decoding support for the student rollout engine and keep TGSOPD teacher top-K verification as an outer constraint layer.

Relevant SGLang Engine kwargs and server flags verified in `/workspace/sglang-tgsopd/docs/advanced_features/speculative_decoding.md` and `/workspace/sglang-tgsopd/python/sglang/srt/server_args.py` include:

```text
speculative_algorithm / --speculative-algorithm
speculative_draft_model_path / --speculative-draft-model-path
speculative_num_steps / --speculative-num-steps
speculative_eagle_topk / --speculative-eagle-topk
speculative_num_draft_tokens / --speculative-num-draft-tokens
speculative_accept_threshold_single / --speculative-accept-threshold-single
speculative_accept_threshold_acc / --speculative-accept-threshold-acc
speculative_token_map / --speculative-token-map
speculative_draft_attention_backend / --speculative-draft-attention-backend
speculative_draft_model_quantization / --speculative-draft-model-quantization
```

The SGLang Engine API example in `/workspace/sglang-tgsopd/examples/runtime/engine/offline_batch_inference_eagle.py` shows these kwargs can be passed directly to `sgl.Engine`:

```python
llm = sgl.Engine(
    model_path="meta-llama/Llama-2-7b-chat-hf",
    speculative_algorithm="EAGLE",
    speculative_draft_model_path="lmsys/sglang-EAGLE-llama2-chat-7B",
    speculative_num_steps=3,
    speculative_eagle_topk=4,
    speculative_num_draft_tokens=16,
    cuda_graph_max_bs=8,
)
```

## Design Goals

1. Preserve final TGSOPD semantics: every final rollout token must be inside the teacher top-K for its actual accepted prefix.
2. Reuse SGLang native student speculative decoding instead of duplicating EAGLE/MTP workers.
3. Keep the first implementation low-risk by avoiding scheduler-level SGLang changes.
4. Record enough metrics to decide whether teacher verification or student generation is the remaining bottleneck.
5. Prepare a clean upgrade path to teacher forced-replay chunk verification for large-teacher acceleration.

## Non-Goals for the First Implementation

The first implementation does not:

- rewrite SGLang's speculative scheduler;
- implement a custom EAGLEWorker;
- make teacher verification fully chunked;
- guarantee that internal EAGLE draft candidates satisfy teacher top-K;
- solve student SGLang weight synchronization with the Megatron actor beyond the current native smoke path.

It only guarantees the final emitted rollout tokens satisfy teacher top-K after outer verification and recovery.

## Recommended Architecture

```text
Relax Rollout custom generate
        │
        ▼
TGSOPDNativeEngineActor
        │
        ├── Student SGLang Engine
        │     model_path = student rollout model
        │     speculative_algorithm = EAGLE / EAGLE3 / MTP / STANDALONE
        │     speculative_draft_model_path = student draft model, if needed
        │
        └── Teacher SGLang Engine
              model_path = frozen teacher model
              no speculative decoding in v0
              provides teacher top-K verification
```

The student engine remains the rollout policy. SGLang speculative decoding only accelerates student generation. The teacher engine remains a frozen guide that checks the TGSOPD constraint.

## Decode Modes

Add a native decode mode switch:

```text
--tgsopd-native-decode-mode strict | student-spec
```

- `strict`: current native strict paired-decode path.
- `student-spec`: new mode using SGLang native speculative decoding in the student engine, followed by teacher top-K verification.

## MTP-v0: Student Speculative + Outer Teacher Verification

### Flow

At each accepted prefix `P`:

1. Student engine generates a chunk using its native SGLang speculative path.
2. Teacher verifies each produced token against teacher top-K for the actual prefix path.
3. Accept the longest valid prefix.
4. If a token is rejected, use recovery strategy A:
   - discard the rejected token and all following chunk tokens;
   - run one strict TGSOPD recovery step at the rejection prefix;
   - continue from the recovered prefix.

### Pseudocode

```text
prefix = prompt_ids
generated = []

while len(generated) < max_new_tokens:
  chunk_len = min(config.student_spec_chunk_len, max_new_tokens - len(generated))

  student_response = student.generate(
      input_ids=prefix,
      sampling_params={
          "max_new_tokens": chunk_len,
          "temperature": rollout_temperature,
          "top_p": rollout_top_p,
          "top_k": rollout_top_k,
      },
      return_logprob=True,
  )
  candidate_tokens = student_response.output_ids

  accepted = []
  rejected_token = None

  for token in candidate_tokens:
      teacher_topk = teacher_topk_for_prefix(prefix + accepted)
      if token in teacher_topk:
          accepted.append(token)
      else:
          rejected_token = token
          break

  append accepted to generated and prefix

  if rejected_token is not None:
      teacher_topk = teacher_topk_for_prefix(prefix)
      recovery_token = student_strict_sample_with_teacher_topk(prefix, teacher_topk)
      append recovery_token to generated and prefix

  stop on EOS or max_new_tokens
```

### Final-token Guarantee

The first implementation does not constrain tokens before they are drafted by the student speculative engine. It verifies the final tokens before writing them to the Relax sample.

The invariant is:

```text
for every token y_t in the final rollout:
  y_t is in teacher_topK(prefix before y_t)
```

A token satisfies the invariant by either:

1. passing teacher top-K verification; or
2. being produced by a strict one-token TGSOPD recovery step.

## Recovery Strategy A

When the student speculative chunk is rejected at position `r`:

```text
candidate = [a, b, c, d]
a passes
b passes
c rejected
```

The algorithm:

1. accepts `[a, b]`;
2. discards `[c, d]`;
3. computes teacher top-K at `prefix + [a, b]`;
4. samples one student token constrained to that top-K;
5. resumes speculative generation from the recovered prefix.

This keeps the final sequence valid while avoiding a full fallback to strict mode.

## MTP-v1: Teacher Forced-Replay Chunk Verification

MTP-v0 may still be teacher-bound because teacher verification is performed per token. The next performance step is teacher forced replay.

Desired API:

```python
teacher.score_tokens_with_topk(
    input_ids=prefix,
    continuation_ids=student_tokens,
    top_k=K,
)
```

or an equivalent Engine `generate` path that forces teacher output tokens to follow `student_tokens` and returns `output_top_logprobs` for every forced position.

This is needed because ordinary `teacher.generate(input_ids=prefix, max_new_tokens=N)` follows the teacher's own generated tokens, not the student candidate path. It cannot correctly verify teacher top-K for `prefix + student_tokens[:i]` unless the teacher is forced along the student path.

Possible v1 routes:

1. Native custom logit processor with per-request `forced_output_ids`.
2. A new SGLang Engine scoring/replay API.
3. Reusing SGLang speculative target-verification internals directly.

The first implementation should leave this as a planned follow-up, not block on it.

## Relax CLI Additions

Minimum first-pass CLI additions in `relax/algorithms/tgsopd/arguments.py`:

```text
--tgsopd-native-decode-mode {strict,student-spec}
--tgsopd-native-student-speculative-algorithm
--tgsopd-native-student-speculative-draft-model-path
--tgsopd-native-student-speculative-num-steps
--tgsopd-native-student-speculative-eagle-topk
--tgsopd-native-student-speculative-num-draft-tokens
--tgsopd-native-student-spec-chunk-len
```

Optional second-pass CLI additions:

```text
--tgsopd-native-student-speculative-accept-threshold-single
--tgsopd-native-student-speculative-accept-threshold-acc
--tgsopd-native-student-speculative-token-map
--tgsopd-native-student-speculative-draft-attention-backend
--tgsopd-native-student-speculative-draft-model-quantization
--tgsopd-native-student-enable-spec-v2
```

`--tgsopd-native-student-enable-spec-v2` should set `SGLANG_ENABLE_SPEC_V2=True` in the native actor runtime environment. SpecV2 requires `speculative_eagle_topk=1`; the implementation should validate this.

## Actor Changes

`relax/algorithms/tgsopd/native_engine_actor.py` currently creates teacher and student engines with shared `engine_config` and GPU assignment.

Modify actor construction so student-only speculative kwargs are added only to `student_kwargs`:

```python
teacher_kwargs = dict(engine_config)
teacher_kwargs["base_gpu_id"] = teacher_gpu_id

student_kwargs = dict(engine_config)
student_kwargs["base_gpu_id"] = student_gpu_id
student_kwargs.update(student_speculative_kwargs)
```

Teacher speculative decoding remains disabled in v0.

## SGLang Runner Changes

In `/workspace/sglang-tgsopd/python/sglang/srt/tgsopd/`, add a new runner or extend the existing native TGSOPD runner with a student-spec mode.

Suggested file:

```text
python/sglang/srt/tgsopd/engine_student_spec_decode.py
```

Suggested entrypoint:

```python
def run_sglang_engine_student_spec_tgsopd_with_engines(
    *,
    teacher: Any,
    student: Any,
    prompt_ids: Sequence[int],
    config: SGLangEngineStudentSpecTGSOPDConfig,
) -> SGLangEngineStudentSpecTGSOPDResult:
    ...
```

This should be kept separate from strict `engine_paired_decode.py` until the mode is stable.

## Metrics

Store per-sample metadata under `sample.metadata["tgsopd_native"]` or a nested `student_spec` field:

```text
mode = student-spec
speculative_algorithm
speculative_num_steps
speculative_eagle_topk
speculative_num_draft_tokens
chunks
candidate_tokens
accepted_tokens
rejected_chunks
recovery_tokens
acceptance_rate
student_generate_ms
teacher_verify_ms
recovery_ms
total_tokens_per_second
```

Key interpretation:

- high acceptance rate: increase chunk length or speculative draft capacity;
- low acceptance rate: decrease chunk length, increase teacher top-K, or accept lower speedup;
- high teacher verify ms: prioritize MTP-v1 forced replay;
- high recovery count: student distribution is far from teacher distribution.

## Testing Plan

### Unit Tests

Use FakeEngine tests for the student-spec runner:

1. all tokens accepted;
2. middle token rejected and recovery used;
3. first token rejected and recovery used;
4. EOS inside accepted candidate chunk;
5. `max_new_tokens` truncates chunk length;
6. teacher top-K extraction failures raise clear errors;
7. final invariant check: every emitted token has a matching teacher top-K row containing it.

### Actor Tests

Test `_make_engine_config_dict` or a new helper that extracts student speculative kwargs from Relax args.

Validate:

- no speculative kwargs when algorithm is unset;
- correct snake_case SGLang Engine kwargs when enabled;
- SpecV2 rejects `eagle_topk != 1`.

### Smoke Tests

1. SGLang-only EAGLE Engine API smoke using a supported draft model.
2. Native TGSOPD strict smoke remains passing.
3. Native TGSOPD `student-spec` smoke with small `speculative_num_steps`, `speculative_eagle_topk`, and `speculative_num_draft_tokens`.

## Validation Commands

From `/workspace/sglang-tgsopd`:

```bash
python -m pytest test/srt/tgsopd -q
```

From `/workspace/Relax`:

```bash
pytest tests/algorithms -q
SMOKE=1 TGSOPD_MODE=native-sglang bash examples/tgsopd/start_all.sh
```

The exact smoke command should be updated after the new CLI flags are wired into the example scripts.

## Implementation Order

1. Add Relax CLI flags for native student speculative mode.
2. Add helper to build student-only SGLang speculative kwargs.
3. Add SGLang student-spec runner with FakeEngine tests.
4. Extend `TGSOPDNativeEngineActor` with `decode_mode` and student speculative kwargs.
5. Extend `generate_native_engine_tgsopd` to choose strict vs student-spec mode.
6. Add metadata extraction and sample writing for student-spec results.
7. Update TGSOPD example script environment variables.
8. Run unit tests and native smoke.
9. Benchmark strict native vs student-spec native.
10. If teacher verify dominates, start MTP-v1 forced replay design and implementation.

## Open Questions

1. Which student draft model should be used for Qwen3-1.7B or the target training student? A compatible EAGLE/EAGLE3 draft checkpoint is required unless using a model with built-in MTP.
2. Should `student-spec` be allowed when no draft model path is set? It should be allowed only for MTP-enabled models where SGLang supports omitting the draft path.
3. What default chunk length should be used? Start with 4 or the configured `speculative_num_steps`, then tune from acceptance metrics.
4. How should teacher forced replay be implemented in v1: custom logit processor or a new SGLang scoring API?

## Approval Gate

This design should be reviewed before implementation planning. After approval, create a detailed implementation plan and then execute it with tests.
