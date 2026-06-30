# TGSOPD Tail-Aware Critical Path Scheduler Design

## Goal

Reduce TGSOPD formal-train rollout critical path by targeting tail/straggler responses: responses whose chunk count and completion time are much worse than the batch median and therefore dominate step wall-clock.

This design is Phase 1 only. It keeps TGSOPD token acceptance semantics and GRPO group semantics unchanged. It does not drop samples, does not replace samples, does not allow partial groups, and does not change reward or advantage computation.

## Current evidence

The latest `two_speed + resp2048` formal train reached stable step8-equivalent progress (`train/step` 0 through 7) without fatal errors. The relevant bottleneck evidence was:

- `generated = 2048` for all parsed TGSOPD summaries.
- Average `chunks ≈ 52.4` per response.
- Worst observed `chunks = 119`.
- Average `critical_path_done_ms ≈ 526s`.
- Rollout catch-up wait was also large, roughly `278s / step`, but TransferQueue producer/consumer itself was not the primary bottleneck.
- Verifier health was stable: no backlog, no in-flight buildup, and no teacher HTTP errors.
- `teacher_ids_only_requested = 0`, so the run still used full/fallback teacher top-logprobs responses.

Interpretation: the first optimization target should be rollout generation tail latency: a small number of responses with excessive chunk count and slow completion drag the step critical path.

## Non-negotiable constraints

1. Teacher top-K membership remains the only authority for accepting a token.
2. Risk, confidence, tail state, prefetch, and route selection may only affect scheduling and latency; they must not accept or reject tokens directly.
3. GRPO prompt group semantics remain unchanged: each prompt still contributes `n_samples_per_prompt` completed samples to the training batch.
4. No cross-prompt replacement is allowed in Phase 1.
5. No partial prompt group enters training in Phase 1.
6. No `max_staleness` change is included in Phase 1.
7. New behavior must be gated by explicit config/env and observable through stable metrics.

## Design overview

Add a Tail-Aware Critical Path Scheduler as an extension layer on top of the existing `two_speed` risk scheduler.

The scheduler watches each response while it is being generated. Once a response becomes a likely tail sample, it adjusts the next chunk's scheduling policy:

- If the tail sample is accepting well, use a larger draft cap and allow fast prefetch to reduce remaining chunk count.
- If the tail sample is tailing because of rejects/recovery/high risk, use smaller bounded draft lengths but still allow small prefetch to reduce serial idle gaps.
- Keep all decisions advisory: every generated token must still pass normal teacher top-K verification.

The first implementation should be conservative and metrics-heavy. It should prove whether p95/max chunks and `critical_path_done_ms` improve without increasing recovery or discarded prefetch too much.

## Tail state detector

Introduce a small helper that classifies the current response state before choosing the next draft length and prefetch policy.

Suggested output fields:

- `tail_aware_enabled`: whether the feature is enabled.
- `tail_level`: one of `none`, `watch`, `tail`, `severe`.
- `tail_reason`: stable low-cardinality reason string.
- `tail_chunks`: current chunk count.
- `tail_generated_tokens`: generated token count.
- `tail_recent_accept_ratio`: recent acceptance ratio when available.
- `tail_recovery_chunks`: recovery chunk count.

Initial thresholds, derived from the formal train evidence:

- `watch`: `generated_tokens >= 1024 and chunks >= 48`
- `tail`: `generated_tokens >= 1024 and chunks >= 64`
- `severe`: `generated_tokens >= 1536 and chunks >= 80`, or `chunks >= 96`

These must be configurable:

- `TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1`
- `TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS=48`
- `TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS=64`
- `TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS=80`

## Tail-aware draft policy

The policy runs after the existing risk/confidence evaluation and before the next draft is submitted.

### Case A: tail with good acceptance

Condition:

- `tail_level` is `tail` or `severe`.
- Recent acceptance ratio is high, initially `>= 0.90`.
- Recent recovery is low.
- Current risk level is not `red`.

Action:

- Increase the next draft length cap.
- Allow fast or normal prefetch.
- Preserve normal teacher verification.

Suggested caps:

- `tail`: ensure next draft target can reach at least `48`.
- `severe`: ensure next draft target can reach at least `64`.

Config:

- `TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT=64`

### Case B: tail with reject/recovery/high risk

Condition:

- `tail_level` is `tail` or `severe`.
- Recent acceptance is low, or recovery chunks are frequent, or current risk level is `red`.

Action:

- Do not blindly increase draft length.
- Cap draft length to a small/medium value.
- Allow small prefetch instead of fully blocking prefetch.
- Mark verify priority high where the existing plumbing supports it.

Suggested caps:

- red tail: small prefetch cap `8` or `12`.
- yellow tail: medium prefetch cap `24` or `32`.

Config:

- `TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH=12`
- `TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH=32`

## Red/yellow small prefetch

The existing `two_speed` behavior can fully block prefetch in guarded/red states. For already-tail samples, full prefetch blocking makes the slow path more serial:

`student draft -> teacher verify -> accept/recover -> next student draft`

The new behavior should distinguish normal red from tail red:

- normal red: preserve current guarded behavior unless explicitly changed later.
- tail red: allow bounded small prefetch.
- tail yellow: allow bounded medium prefetch.
- tail green: allow fast prefetch.

Metrics:

- `tail_prefetch_submitted_chunks`
- `tail_prefetch_adopted_chunks`
- `tail_prefetch_discarded_chunks`
- `tail_prefetch_cancelled_chunks`
- `tail_red_small_prefetch_chunks`
- `tail_yellow_medium_prefetch_chunks`
- `tail_fast_prefetch_chunks`

## Direct-worker route reuse audit/cache

The formal train logs showed very large `student_direct_worker_discovery_ms_sum` values. The first step is to ensure that route discovery is not repeated unnecessarily per chunk.

Phase 1 should add or verify per-response route reuse:

- Resolve direct worker once when possible.
- Reuse the route for later chunks of the same response/session.
- If the route changes or falls back, record a stable reason.

Metrics:

- `student_direct_worker_route_reused_chunks`
- `student_direct_worker_route_discovery_chunks`
- `student_direct_worker_route_changed_chunks`
- `student_direct_worker_route_fallback_chunks`

If existing code already caches the route, this task should fix the metric naming/interpretation rather than adding redundant cache layers.

## Teacher ids-only compact requirement

Phase 1 experiments should run with teacher ids-only compact responses enabled:

- `TGSOPD_ZMQ_DRAFT_DISABLE_IDS_ONLY=0`

Acceptance criteria for ids-only:

- `teacher_ids_only_requested > 0`
- `teacher_ids_only_field_present > 0`
- `teacher_ids_only_missed = 0`
- `teacher_fallback_input_top_logprobs_present` is zero or sharply reduced.
- `teacher_response_bytes_sum` drops materially from the formal-train baseline.

This reduces per-chunk teacher response overhead and compounds over dozens of chunks per response.

## Metrics and logs

Add stable low-cardinality metrics to the existing TGSOPD summary path:

- `tail_aware_enabled`
- `tail_level_last`
- `tail_watch_chunks`
- `tail_tail_chunks`
- `tail_severe_chunks`
- `tail_good_accept_chunks`
- `tail_recovery_limited_chunks`
- `tail_draft_len_boosted_chunks`
- `tail_small_prefetch_chunks`
- `tail_medium_prefetch_chunks`
- `tail_fast_prefetch_chunks`
- `tail_prefetch_adopted_chunks`
- `tail_prefetch_discarded_chunks`
- `tail_prefetch_cancelled_chunks`
- route reuse metrics listed above

Existing metrics that must be compared before/after:

- `critical_path_done_ms`
- `critical_path_tail_le2_ms`
- `chunks`
- `recovery_chunks`
- `student_client_http_ms_sum`
- `student_sglang_total_ms_sum`
- `teacher_response_bytes_sum`
- `teacher_ids_only_requested`
- `teacher_ids_only_missed`
- `teacher_fallback_input_top_logprobs_present`
- `risk_green`, `risk_yellow`, `risk_red`
- `risk_fast`, `risk_guarded`

## CLI and environment

Prefer an additive flag rather than replacing `two_speed`:

- Existing: `--tgsopd-zmq-draft-risk-scheduler two_speed`
- New additive flag: `--tgsopd-zmq-draft-tail-aware-scheduler`

Environment variables for scripts:

- `TGSOPD_ZMQ_DRAFT_TAIL_AWARE=1`
- `TGSOPD_ZMQ_DRAFT_TAIL_WATCH_CHUNKS=48`
- `TGSOPD_ZMQ_DRAFT_TAIL_CHUNKS=64`
- `TGSOPD_ZMQ_DRAFT_TAIL_SEVERE_CHUNKS=80`
- `TGSOPD_ZMQ_DRAFT_TAIL_SMALL_PREFETCH=12`
- `TGSOPD_ZMQ_DRAFT_TAIL_MEDIUM_PREFETCH=32`
- `TGSOPD_ZMQ_DRAFT_TAIL_FAST_DRAFT=64`

The default should remain disabled until a benchmark confirms safety and speed.

## Validation plan

### Targeted tests

Add tests for:

1. Tail detector thresholds: `none`, `watch`, `tail`, `severe`.
2. Good-accept tail boosts draft cap.
3. Red/recovery tail uses small prefetch instead of fully blocking prefetch.
4. Tail-aware disabled path is identical to current behavior.
5. Metrics are initialized, accumulated, finalized, and formatted.
6. Script/env plumbing passes the tail-aware config.
7. ids-only compact remains requested in both top-level payload and `sampling_params`.

### Static/syntax checks

Use targeted checks, not broad claims about unavailable tooling:

```bash
python -m py_compile \
  relax/algorithms/tgsopd/arguments.py \
  relax/algorithms/tgsopd/zmq_draft_verify_generate.py \
  relax/algorithms/tgsopd/zmq_draft_teacher_verify.py \
  examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh

bash -n examples/tgsopd/start_all.sh
bash -n examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
bash -n examples/tgsopd/smoke_preset.sh
git diff --check
```

### Runtime experiments

Run in this order:

1. Short benchmark with ids-only enabled and tail-aware disabled, to isolate ids-only impact.
2. Short benchmark with ids-only enabled and tail-aware enabled.
3. Formal `resp2048` train to step8+ only after targeted tests and short benchmark pass.

Primary success metrics:

- `chunks p95/max` decreases.
- `critical_path_done_ms` decreases.
- `critical_path_tail_le2_ms` decreases.
- No fatal errors.
- No increase in `recovery_chunks` large enough to erase speed gains.
- No severe increase in prefetch discard/cancel.

Initial target:

- `chunks max: 119 -> < 90`
- `chunks avg: 52 -> 45-48`
- `critical_path_done_ms: 526s -> < 470s`

## Deferred phases

### Phase 2: same-prompt replacement shadow mode

Record how much time could be saved if tail samples were aborted and regenerated with the same prompt. Do not actually drop or replace in Phase 2 shadow mode.

### Phase 3: same-prompt hedge experiment

For each prompt, generate `n_samples_per_prompt + k` candidates and keep the first `n_samples_per_prompt` completed samples for that same prompt. Abort surplus candidates. This preserves prompt identity but may introduce completion-time sampling bias, so it requires explicit bias metrics.

### Phase 4: rollout/train overlap

Evaluate `max_staleness=1` to overlap rollout generation with train consumption. This targets the observed `catchup_wait ≈ 278s / step` but is separate from rollout generation critical path and may affect training staleness semantics.

## Out of scope for Phase 1

- Cross-prompt replacement.
- Partial prompt groups for GRPO.
- Advantage/reward computation changes.
- Teacher acceptance semantic changes.
- Default enabling before benchmark validation.
