# Strict Risk-Aware TGSOPD Scheduler Design

## Context

TGSOPD must preserve strict teacher top-K semantics: every final generated token must be verified under the current true prefix and must satisfy teacher top-K membership. Recent work improved the native chunk paired path with teacher native sessions, ids-only teacher responses, student SGLang timing instrumentation, `cost_aware` adaptive draft length, and gated one-step prefetch. The current fastest practical line is native teacher session + ids-only with student session off and `cost_aware` adaptive draft length.

The latest measurements show the main remaining bottleneck is student SGLang decode time, not HTTP response body reads, JSON parsing, or scheduler queue time. Gated prefetch can overlap some wait, but it does not reduce student work and can perturb adaptive scheduling. The next meaningful speedup should reduce invalid or low-value student decode, reduce recovery chunks, and make teacher verification scheduling more critical-path-aware while preserving exact semantics.

## Goals

- Preserve strict TGSOPD semantics: teacher verify remains the only accept/reject authority.
- Reduce wasted student decode, especially candidate suffixes that are later rejected or made invalid by recovery.
- Reduce bad runs where chunks and recovery increase sharply.
- Improve over the current `cost_aware` adaptive baseline without relying on deeper speculative prefetch.
- Keep the implementation staged, observable, and easy to disable.
- Prepare a long-term path toward scheduler-native strict speculative TGSOPD if SGLang supports the required KV state operations.

Target success signals for short response256 probes:

- `tok_per_s` improves over the current `cost_aware` baseline.
- `critical_path_done_ms` decreases.
- `student_returned_tokens_sum / generated` decreases or stays near `1.0`.
- `recovery_chunks` does not increase.
- `chunks` does not increase materially.
- `student_sglang_decode_ms` decreases or remains stable while throughput improves.

## Non-goals

- Do not skip teacher verification.
- Do not use confidence as an approximate accept rule.
- Do not change accept/recovery semantics.
- Do not implement external HTTP-layer multi-branch draft trees.
- Do not increase prefetch depth beyond bounded one-step fast-path use.
- Do not default-enable student native session.
- Do not immediately modify SGLang scheduler internals before a feasibility audit.

## Architecture

The design adds a strict risk-aware scheduling layer around the existing chunk draft/verify loop:

```text
student draft
  -> RiskSignalCollector
  -> teacher verify
  -> RiskEstimator
  -> ChunkScheduler
  -> optional VerifierBridge
  -> next chunk
```

The existing teacher native session, ids-only top-K response, cost-aware adaptive policy, and accept/recovery semantics remain the correctness baseline.

### RiskSignalCollector

`RiskSignalCollector` extracts per-chunk student confidence and timing signals from the student draft response. It is observational only and cannot accept or reject tokens.

Initial metrics:

- `risk_confidence_min`
- `risk_confidence_avg`
- `risk_confidence_tail_min`
- `risk_confidence_tail_avg`
- `risk_low_conf_count`
- `risk_tail_low_conf_count`
- `risk_first_low_conf_pos`

If reliably available from SGLang metadata, add:

- `risk_margin_min`
- `risk_margin_tail_min`
- `risk_entropy_avg`
- `risk_entropy_tail_avg`

These metrics are logged alongside existing chunk outcomes:

- `drafted`
- `accepted`
- `reject_pos`
- `recovered`
- `full_accept`
- `adaptive_draft_len`
- `student_sglang_decode_ms`
- `teacher_http_ms`
- `verifier_total_ms`

### RiskEstimator

`RiskEstimator` combines current confidence signals with recent history and returns scheduling risk, not semantic decisions.

Inputs:

- Confidence summary from `RiskSignalCollector`.
- Recent full-accept streak.
- Recent recovery count.
- Recent early reject positions.
- Student latency pressure.
- Existing cost-aware state.

Outputs:

- `risk_score`
- `risk_level`: `green`, `yellow`, or `red`
- `risk_reason`
- `risk_cap`, an optional maximum draft length for the next chunk

Initial classification rules should be conservative:

- `green`: healthy confidence tail, recent full accepts, no recent recovery, latency below backoff.
- `yellow`: neutral/default state.
- `red`: recent recovery, low-confidence tail, early reject pattern, or high latency combined with poor acceptance.

### ChunkScheduler

`ChunkScheduler` wraps the existing `cost_aware` policy with a risk-aware envelope.

Phase 1 behavior is conservative:

```text
cost_next = existing_cost_aware(...)
risk_cap = risk_to_cap(...)
next_len = min(cost_next, risk_cap)
```

Risk can only cap the next draft length in Phase 1. It cannot make scheduling more aggressive than the existing `cost_aware` policy.

Phase 2 introduces two-speed scheduling:

- Fast path:
  - Conditions: `green`, recent full-accept streak, no recent recovery.
  - Behavior: allow normal cost-aware increases, allow bounded one-step prefetch, allow tiny verifier batching wait.
- Normal path:
  - Conditions: `yellow`.
  - Behavior: preserve existing cost-aware behavior.
- Guarded path:
  - Conditions: `red`, recent recovery, low-confidence tail, or early reject pattern.
  - Behavior: cap draft length, disable prefetch, prioritize immediate teacher verify.

The scheduler outputs:

- `next_draft_len`
- `prefetch_allowed`
- `verify_priority`
- `verify_batch_deadline_ms`
- `risk_mode`

### VerifierBridge

`VerifierBridge` is an optional deadline-aware tiny batching layer for teacher verify tasks. It is designed to capture limited SGLang continuous batching benefit without recreating the historical queue-wait problem.

Task fields:

- `sample_id`
- `prefix_ids` or teacher session request id
- `candidate_token_ids`
- `priority`
- `deadline_ms`
- `risk_level`

Flush rules:

- Red/high-priority tasks flush immediately.
- Yellow tasks may wait a tiny window, for example `0.5ms`.
- Green tasks may wait a tiny window, for example `1-2ms`, to opportunistically batch with other ready tasks.
- Any critical-path task reaching its deadline flushes immediately.
- Batch size is capped, initially `2-4`.

Metrics:

- `verifier_bridge_queue_ms`
- `verifier_bridge_batch_size_avg`
- `verifier_bridge_batch_size_max`
- `verifier_bridge_deadline_flush`
- `verifier_bridge_priority_flush`
- `verifier_bridge_critical_path_wait_ms`

VerifierBridge must not change teacher verify payload semantics or accept/recovery logic.

### SGLang Native Strict Speculative Audit

In parallel with the outer-loop scheduler work, perform a read-only audit of SGLang native speculative decoding and KV state management. The audit determines whether a future scheduler-native strict TGSOPD backend is feasible.

Questions to answer:

- How does SGLang speculative decode represent draft, verify, accept, reject, and commit?
- Is there request-level KV checkpoint support?
- Is rollback, branch, commit, or cancel available or reasonably patchable?
- Can teacher top-K verification be inserted as a strict verifier?
- Can a multi-model student/teacher verifier be scheduled without large cross-engine overhead?

Possible outcomes:

- Feasible: write a scheduler-native strict TGSOPD prototype plan.
- Partially feasible: migrate only parts such as verify task scheduling or session commit semantics.
- Not feasible: continue optimizing the outer-loop risk-aware scheduler.

## Phased implementation plan

### Phase 0: Attribution only

Add risk/confidence metrics and log them with existing chunk outcomes. Do not change behavior.

Success criteria:

- Logs can answer whether confidence tail, low-confidence count, or margin/entropy signals predict partial reject or recovery.
- Metric overhead does not materially affect throughput.

Stop criteria:

- Confidence/risk signals show no useful relationship with teacher accept/recovery.

### Phase 1: Risk cap

Use risk only to cap `cost_aware` draft length:

```text
next_len = min(cost_aware_next, risk_cap)
```

Success criteria:

- `student_returned_tokens_sum / generated` decreases.
- `recovery_chunks` does not increase.
- `tok_per_s` is not worse than the `cost_aware` baseline.
- Bad-run tails improve.

### Phase 2: Two-speed scheduler

Enable fast, normal, and guarded modes. Add prefetch gating and verify priority decisions based on risk.

Success criteria:

- `critical_path_done_ms` decreases.
- `chunks` does not materially increase.
- `recovery_chunks` decreases or remains stable.
- `tok_per_s` consistently exceeds the current `cost_aware` baseline in short probes.

### Phase 3: VerifierBridge

Add deadline-aware tiny batching for teacher verify tasks.

Success criteria:

- `teacher_http_ms` or `verifier_total_ms` decreases.
- Bridge queue time remains small and does not dominate critical path.
- Throughput improves over Phase 2 or the bridge auto-disables when it is harmful.

### Phase 4: Native audit decision

Use the SGLang audit result to decide whether to plan scheduler-native strict speculative TGSOPD.

## Testing strategy

Unit tests should cover:

- Missing confidence metadata safely degrades to neutral risk.
- Risk classification returns expected green/yellow/red results.
- Phase 1 risk cap never increases beyond `cost_aware` output.
- Red/guarded mode disables prefetch.
- Green/fast mode allows prefetch only when existing full-accept streak gates are satisfied.
- Verify priority and deadline decisions follow risk mode.
- VerifierBridge flushes on deadline, priority, and batch-size triggers.
- Teacher verify payload and accept/recovery behavior remain unchanged.

Targeted checks:

```bash
python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py
python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py
python -m pytest -q tests/algorithms/tgsopd/test_tgsopd_run_script_modes.py
bash -n examples/tgsopd/start_all.sh
bash -n examples/tgsopd/run-qwen3-1p7B-tgsopd-sglang.sh
git diff --check
```

Do not claim `ruff` passed unless the environment provides a working `ruff` executable or module.

## Benchmark strategy

Compare incrementally:

1. Current `cost_aware` adaptive baseline.
2. Phase 0 attribution-only run, to confirm no overhead regression.
3. Phase 1 risk cap.
4. Phase 2 risk-aware two-speed scheduler.
5. Phase 3 risk-aware scheduler plus VerifierBridge.

Record:

- `tok_per_s`
- `critical_path_done_ms`
- `chunks`
- `recovery_chunks`
- `accepted_per_call`
- `student_returned_tokens_sum / generated`
- `student_sglang_decode_ms`
- `teacher_http_ms`
- `verifier_total_ms`
- `prefetch_submitted/adopted/cancelled/discarded`
- `risk_green/yellow/red counts`
- `risk_cap_applied counts`
- `verifier_bridge_queue_ms`
- `verifier_bridge_batch_size_avg`

## Risks and guardrails

Risks:

- Confidence signals may not predict teacher top-K accept/recovery.
- Risk caps may be too conservative and increase chunks.
- Tiny batching may reintroduce queue wait.
- Extra logprob metadata may increase payload or parsing overhead.
- More logic in the current generation loop may reduce maintainability.

Guardrails:

- Phase 0 proves signal usefulness before behavior changes.
- Phase 1 only caps and cannot make scheduling more aggressive.
- All new behavior is opt-in.
- Keep existing `cost_aware` path as a one-flag fallback.
- VerifierBridge has strict max wait and can auto-disable.
- Risk components never decide token acceptance.

## Expected gains

Estimated incremental gains:

- Phase 1: `+2%` to `+5%`, mostly from reducing bad tails.
- Phase 2: `+5%` to `+12%`, from fewer bad chunks, fewer recoveries, and smarter prefetch/verify priority.
- Phase 3: additional `+2%` to `+8%` if tiny verifier batching helps.

Realistic combined target: `+8%` to `+15%` over current `cost_aware` baseline.

Optimistic combined target: `+15%` to `+20%`.

If a future scheduler-native strict speculative backend becomes feasible, expected gains could be larger, but that belongs in a separate design after the SGLang audit.
