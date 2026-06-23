# TGSOPD Group Active State Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make TGSOPD `active_samples_at_start/end` reflect the real rollout group active sample count so `tail_active_le_2_ms` is based on group-level tail state instead of always reading `1`.

**Architecture:** Keep the existing `attach_tgsopd_group_active_state()` shared dict mechanism, but move group active decrement into per-sample task lifecycle wrappers inside `generate_and_rm_group()`. The ordered completion helper continues to record completion rank and ordered return semantics, while the shared active state is updated by the sample task wrapper and therefore works for both ordered helper and `asyncio.gather` fallback.

**Tech Stack:** Python 3.10+, `asyncio`, Relax rollout engine, pytest async tests.

---

## File Structure

- Modify: `relax/engine/rollout/sglang_rollout.py`
  - Add a small async wrapper helper near `_run_group_generation_tasks_ordered()`.
  - Use the wrapper when creating per-sample generation tasks in `generate_and_rm_group()`.
  - Keep ordered/gather A/B switch unchanged.
- Modify: `relax/algorithms/tgsopd/critical_path_trace.py`
  - Adjust `run_group_generation_tasks_ordered()` so it no longer mutates shared `_tgsopd_group_active_state["active_samples"]`; it should only record completion rank and completion snapshot metadata.
  - Optionally add a small helper for safe active snapshot updates if needed.
- Modify: `tests/engine/rollout/test_tgsopd_tail_async.py`
  - Add TDD coverage for active state decrement happening in the sample task wrapper before ordered helper consumes the result.
  - Add TDD coverage that gather fallback gets the same active decrement behavior.
  - Update old ordered-helper active-state test expectations if the helper no longer owns shared-state decrement.

---

### Task 1: Add failing tests for group-level active state lifecycle

**Files:**
- Modify: `tests/engine/rollout/test_tgsopd_tail_async.py`

- [ ] **Step 1: Write failing tests**

Add imports and tests that exercise the intended helper API from `sglang_rollout.py` without loading full runtime behavior beyond the module import already used by this test file.

Expected test shape:

```python
@pytest.mark.asyncio
async def test_sample_task_wrapper_decrements_shared_active_state_when_sample_finishes():
    from relax.engine.rollout.sglang_rollout import _run_sample_generation_with_active_state

    first_finished = asyncio.Event()
    release_second = asyncio.Event()
    first_sample_stub = SampleStub({"name": "sample-0"})
    second_sample_stub = SampleStub({"name": "sample-1"})
    shared_state = attach_tgsopd_group_active_state([first_sample_stub, second_sample_stub], active_samples=2)
    observed_active = []

    async def first_generation():
        return first_sample_stub

    async def second_generation():
        await first_finished.wait()
        observed_active.append(shared_state["active_samples"])
        release_second.set()
        return second_sample_stub

    first_task = asyncio.create_task(
        _run_sample_generation_with_active_state(first_generation(), shared_state)
    )
    second_task = asyncio.create_task(
        _run_sample_generation_with_active_state(second_generation(), shared_state)
    )

    await first_task
    first_finished.set()
    await release_second.wait()
    await second_task

    assert observed_active == [1]
    assert shared_state["active_samples"] == 0
```

Add a gather fallback behavior test:

```python
@pytest.mark.asyncio
async def test_sample_task_wrapper_updates_active_state_without_ordered_helper():
    from relax.engine.rollout.sglang_rollout import _run_sample_generation_with_active_state

    first_sample_stub = SampleStub({"name": "sample-0"})
    second_sample_stub = SampleStub({"name": "sample-1"})
    shared_state = attach_tgsopd_group_active_state([first_sample_stub, second_sample_stub], active_samples=2)
    first_finished = asyncio.Event()
    release_second = asyncio.Event()
    observed_active = []

    async def first_generation():
        return first_sample_stub

    async def second_generation():
        await first_finished.wait()
        observed_active.append(shared_state["active_samples"])
        release_second.set()
        return second_sample_stub

    first_task = asyncio.create_task(
        _run_sample_generation_with_active_state(first_generation(), shared_state)
    )
    second_task = asyncio.create_task(
        _run_sample_generation_with_active_state(second_generation(), shared_state)
    )

    await first_task
    first_finished.set()
    await release_second.wait()
    results = await asyncio.gather(first_task, second_task)

    assert results == [first_sample_stub, second_sample_stub]
    assert observed_active == [1]
    assert shared_state["active_samples"] == 0
```

Update the existing `test_run_group_generation_tasks_ordered_updates_shared_active_state_for_running_samples()` to reflect that `run_group_generation_tasks_ordered()` no longer owns live shared-state decrement. It should assert that the helper preserves ordered return and completion rank but does not decrement `_tgsopd_group_active_state` on its own.

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && pytest tests/engine/rollout/test_tgsopd_tail_async.py -q
```

Expected: FAIL because `_run_sample_generation_with_active_state` does not exist yet, or because ordered helper still mutates shared active state.

---

### Task 2: Implement sample lifecycle active decrement

**Files:**
- Modify: `relax/engine/rollout/sglang_rollout.py`
- Modify: `relax/algorithms/tgsopd/critical_path_trace.py`

- [ ] **Step 1: Add wrapper helper**

In `relax/engine/rollout/sglang_rollout.py`, near `_run_group_generation_tasks_ordered()`, add:

```python
async def _run_sample_generation_with_active_state(coro, active_state: dict[str, int]) -> Sample:
    try:
        return await coro
    finally:
        active_state["active_samples"] = max(0, int(active_state.get("active_samples", 0)) - 1)
```

Use existing style and type imports. If type checking complains about generic coroutine type, use `Any` consistently with this file's existing typing style.

- [ ] **Step 2: Use wrapper in `generate_and_rm_group()`**

Change:

```python
attach_tgsopd_group_active_state(group, active_samples=len(group))
```

to:

```python
active_state = attach_tgsopd_group_active_state(group, active_samples=len(group))
```

Change task creation from:

```python
tasks.append(
    asyncio.create_task(generate_and_rm(args, sample, current_sampling_params, evaluation=evaluation))
)
```

to:

```python
tasks.append(
    asyncio.create_task(
        _run_sample_generation_with_active_state(
            generate_and_rm(args, sample, current_sampling_params, evaluation=evaluation),
            active_state,
        )
    )
)
```

- [ ] **Step 3: Stop ordered helper from mutating shared active state**

In `relax/algorithms/tgsopd/critical_path_trace.py`, change `run_group_generation_tasks_ordered()` so it no longer tracks `active_state` or writes:

```python
active_state["active_samples"] = len(tasks) - completion_rank
```

It should still set per-sample metadata:

```python
metadata["tgsopd_group_completion_rank"] = completion_rank
metadata["tgsopd_active_samples"] = len(tasks) - completion_rank
```

This metadata is a completion-time snapshot for diagnostics. Live chunk reads should come from `_tgsopd_group_active_state`, updated by the wrapper.

- [ ] **Step 4: Run tests to verify green**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && pytest tests/engine/rollout/test_tgsopd_tail_async.py -q
```

Expected: PASS.

---

### Task 3: Run targeted regression tests for trace behavior

**Files:**
- Test only:
  - `tests/algorithms/tgsopd/test_critical_path_trace.py`
  - `tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py`
  - `tests/engine/rollout/test_tgsopd_tail_async.py`

- [ ] **Step 1: Run trace and rollout async tests**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && pytest \
  tests/algorithms/tgsopd/test_critical_path_trace.py \
  tests/algorithms/tgsopd/test_zmq_draft_critical_path_trace.py \
  tests/engine/rollout/test_tgsopd_tail_async.py \
  -q
```

Expected: all tests pass.

- [ ] **Step 2: Run compile and whitespace checks**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && python -m py_compile \
  relax/algorithms/tgsopd/critical_path_trace.py \
  relax/engine/rollout/sglang_rollout.py && git diff --check
```

Expected: exit code 0.

---

### Task 4: Report status and decide benchmark rerun

**Files:**
- No code changes.

- [ ] **Step 1: Inspect diff**

Run:

```bash
cd /hpc_stor01/home/enke.zhang_sx/tgsopd/Relax && git diff -- \
  relax/algorithms/tgsopd/critical_path_trace.py \
  relax/engine/rollout/sglang_rollout.py \
  tests/engine/rollout/test_tgsopd_tail_async.py
```

Expected: diff only contains active-state lifecycle fix and tests.

- [ ] **Step 2: Report result**

Report:

- whether tests passed;
- what files changed;
- whether group active state now updates in sample task lifecycle;
- that benchmark rerun is the next step to confirm runtime active diagnostics change from all `1` to group-level values.

Do not claim benchmark behavior changed until a fresh benchmark is run.
