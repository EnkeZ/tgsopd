# Task 5 Report: Wire Phase 1 risk cap into adaptive draft length

## Status
DONE

## Files changed
- `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Added `update_risk_scheduler_stats(...)`.
  - Wired `estimate_draft_risk(...)` and `apply_risk_cap_to_draft_len(...)` after cost-aware adaptive draft length update.
  - Added risk scheduler fields to the existing attribution metrics log formatting.
- `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/tests/algorithms/tgsopd/test_zmq_draft_channel.py`
  - Added RED/GREEN test for risk scheduler stats level/cap counters.
  - Imported `update_risk_scheduler_stats`.

## Tests run
- RED: `cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk_scheduler_stats"`
  - Result: expected collection failure before implementation: `ImportError: cannot import name 'update_risk_scheduler_stats'`.
- GREEN targeted: `cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk_scheduler_stats"`
  - Result: `1 passed, 178 deselected`.
- Final targeted verification: `cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk" && python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Result: `6 passed, 173 deselected`; `py_compile` produced no output.
- Diff hygiene: `cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && git status --short && git diff --check -- relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_channel.py`
  - Result: only intended modified files plus untracked `.claude/worktrees/`; `git diff --check` produced no output.

## Commit hash
`5f9e991`

## Self-review findings
- Risk cap is applied only after `update_adaptive_draft_len_with_state(...)`, so it composes with and can only reduce/hold the cost-aware adaptive output.
- `apply_risk_cap_to_draft_len(...)` remains the only clamp path and uses `min(base, cap_value)`, preserving the no-increase invariant.
- Teacher verification path and accept authority were not changed.
- `.claude/worktrees/` was not staged or committed.


## Review Important Finding Fix

### Status
DONE

### Files changed
- `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Added prefetch/risk-cap invariant helper and counter.
  - Tracks submitted one-step prefetch draft length and cancels over-cap pending prefetch after risk cap is computed.
  - Discards any already-completed prefetched result whose candidate length exceeds the capped next draft length before it can be adopted.
- `/hpc_stor01/home/enke.zhang_sx/tgsopd/Relax/tests/algorithms/tgsopd/test_zmq_draft_channel.py`
  - Added targeted helper coverage for discarding over-cap prefetched results.

### Tests run
- RED: `cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "prefetch_cap_invariant"`
  - Result: expected collection failure before helper implementation: `ImportError: cannot import name 'update_prefetch_cap_invariant_stats'`.
- GREEN helper: `cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "prefetch_cap_invariant"`
  - Result: `1 passed, 179 deselected`.
- Required verification: `cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m pytest -q tests/algorithms/tgsopd/test_zmq_draft_channel.py -k "risk or prefetch" && python -m py_compile relax/algorithms/tgsopd/zmq_draft_verify_generate.py`
  - Result: `21 passed, 159 deselected, 2 warnings`; `py_compile` produced no output. Warnings are existing SWIG deprecation warnings.
- Diff hygiene: `cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && git diff --check -- relax/algorithms/tgsopd/zmq_draft_verify_generate.py tests/algorithms/tgsopd/test_zmq_draft_channel.py .superpowers/sdd/task-5-report.md`
  - Result: no output.

### Commit hash
`2e3f61d`

### Self-review findings
- Pending one-step prefetch requests submitted before risk is known are cancelled when their submitted draft length exceeds the capped next draft length.
- Completed prefetched results are discarded if their candidate token length exceeds the capped next draft length, preventing later adoption from bypassing the cap.
- Teacher verify/accept semantics were not changed; this only controls whether prefetched student draft work is reusable.
