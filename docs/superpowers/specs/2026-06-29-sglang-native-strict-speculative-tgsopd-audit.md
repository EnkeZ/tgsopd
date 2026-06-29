# SGLang Native Strict Speculative TGSOPD Audit

## Purpose

Determine whether TGSOPD can become a scheduler-native strict speculative decoding backend in SGLang without violating teacher top-K semantics.

## Strict semantic invariant

Every final token must be verified under the current true prefix and must satisfy teacher top-K membership. Confidence, speculative prediction, or branch preference may affect scheduling only; they may not replace teacher verification.

## Questions to answer

1. How does SGLang native speculative decoding represent draft tokens, target verification, accepted prefix, rejected suffix, and commit?
2. Is there request-level KV checkpoint support?
3. Is request-level rollback available?
4. Is request-level branch/fork available?
5. Is branch commit/cancel available?
6. Can a verifier return top-K membership rows instead of normal speculative acceptance probabilities?
7. Can student and teacher models participate in one scheduler-native state machine without excessive cross-engine overhead?
8. Can recovery token insertion be represented after partial reject?
9. How are EOS, abort, timeout, and session close handled with rollback or branch state?
10. What tests would prove no KV contamination after reject?

## Decision outcomes

### Outcome A: Feasible

SGLang supports or can safely expose checkpoint, rollback, branch, commit, and cancel. Next step: write a scheduler-native strict TGSOPD prototype plan.

### Outcome B: Partially feasible

SGLang supports only part of the needed state management. Next step: identify a smaller migration, such as native verifier task scheduling or safer session commit/reset.

### Outcome C: Not currently feasible

SGLang lacks safe request-level KV state control. Next step: continue outer-loop Risk-Aware Scheduler optimization and avoid scheduler internals.

## Audit output template

- Files inspected:
- Existing speculative decode entry points:
- KV state APIs found:
- Missing APIs:
- Correctness risks:
- Recommended outcome: A / B / C
- Recommended next plan:
