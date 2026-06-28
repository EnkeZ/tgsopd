# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio

import pytest

from relax.algorithms.tgsopd.critical_path_trace import (
    aggregate_rollout_timing,
    aggregate_tgsopd_tail_metrics,
    attach_tgsopd_group_active_state,
    run_group_generation_tasks_ordered,
    should_disable_async_completion_trace,
)
from relax.engine.rollout.sglang_rollout import (
    _attach_rollout_batch_active_state,
    _record_completed_rollout_group,
    _run_sample_generation_with_active_state,
)


class SampleStub:
    def __init__(self, metadata):
        self.metadata = metadata


class NoMetadataSampleStub:
    pass


def test_attach_rollout_batch_active_state_uses_all_samples_across_prompt_groups():
    samples = [
        [SampleStub({"name": "sample-0"})],
        [SampleStub({"name": "sample-1"})],
        [SampleStub({"name": "sample-2"})],
    ]

    active_state = _attach_rollout_batch_active_state(samples)

    assert active_state["active_samples"] == 3
    attached_states = [group[0].metadata["_tgsopd_group_active_state"] for group in samples]
    assert attached_states == [active_state, active_state, active_state]
    assert [group[0].metadata["tgsopd_active_samples"] for group in samples] == [3, 3, 3]


def test_aggregate_tgsopd_tail_metrics_reads_sample_metadata():
    samples = [
        SampleStub(
            {
                "tgsopd_critical_path": {
                    "req_id": "req-0",
                    "sample_index": 0,
                    "sample_completion_ms": 100.0,
                    "chunks": 4,
                    "recovery_chunks": 0,
                    "tail_active_le_2_ms": 0.0,
                    "student_http_ms_sum": 40.0,
                    "teacher_wait_ms_sum": 30.0,
                    "slowest_worker_url": "http://worker-a:30000",
                }
            }
        ),
        SampleStub(
            {
                "tgsopd_critical_path": {
                    "req_id": "req-1",
                    "sample_index": 1,
                    "sample_completion_ms": 450.0,
                    "chunks": 8,
                    "recovery_chunks": 3,
                    "tail_active_le_2_ms": 240.0,
                    "student_http_ms_sum": 220.0,
                    "teacher_wait_ms_sum": 80.0,
                    "slowest_worker_url": "http://worker-b:30000",
                }
            }
        ),
    ]

    metrics = aggregate_tgsopd_tail_metrics(samples)

    assert metrics["tgsopd_tail/sample_count"] == 2
    assert metrics["tgsopd_tail/sample_done_ms/max"] == 450.0
    assert metrics["tgsopd_tail/last_minus_median_ms"] == 350.0
    assert metrics["tgsopd_tail/slowest_sample_index"] == 1
    assert metrics["tgsopd_tail/slowest_sample_chunks"] == 8
    assert metrics["tgsopd_tail/slowest_sample_recovery_chunks"] == 3


def test_aggregate_tgsopd_tail_metrics_skips_malformed_metadata():
    samples = [NoMetadataSampleStub(), SampleStub(None), SampleStub([]), SampleStub("metadata")]

    assert aggregate_tgsopd_tail_metrics(samples) == {}


def test_aggregate_tgsopd_tail_metrics_only_returns_numeric_values():
    samples = [
        SampleStub(
            {
                "tgsopd_critical_path": {
                    "sample_index": 0,
                    "sample_completion_ms": 100.0,
                    "chunks": 4,
                    "recovery_chunks": 0,
                    "slowest_worker_url": "http://worker-a:30000",
                }
            }
        )
    ]

    metrics = aggregate_tgsopd_tail_metrics(samples)

    assert "tgsopd_tail/slowest_worker_url_hash" not in metrics
    assert metrics
    assert all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in metrics.values())


def test_aggregate_rollout_timing_keeps_timing_metrics_without_tgsopd_metadata():
    samples = [
        SampleStub({"_timing": {"generate": 2.0, "post_generate": 4.0}}),
        SampleStub({"_timing": {"generate": 6.0, "post_generate": 8.0}}),
    ]

    metrics = aggregate_rollout_timing(samples, [1.0, 3.0])

    assert metrics["perf_detail/rollout/generate_time/mean"] == 4.0
    assert metrics["perf_detail/rollout/generate_time/max"] == 6.0
    assert metrics["perf_detail/rollout/post_generate_time/mean"] == 6.0
    assert metrics["perf_detail/rollout/post_generate_time/max"] == 8.0
    assert metrics["perf_detail/rollout/get_samples_time/total"] == 4.0
    assert metrics["perf_detail/rollout/get_samples_time/mean"] == 2.0
    assert not any(key.startswith("tgsopd_tail/") for key in metrics)


class SampleStatus:
    COMPLETED = "completed"
    ABORTED = "aborted"


class RolloutSampleStub:
    def __init__(self, status=SampleStatus.COMPLETED, response="response"):
        self.status = status
        self.response = response
        self.metadata = {}


class RolloutStateStub:
    def __init__(self, remaining_batch_size):
        self.remaining_batch_size = remaining_batch_size


def test_record_completed_rollout_group_counts_only_trainable_samples(monkeypatch):
    from relax.engine.rollout import sglang_rollout

    monkeypatch.setattr(sglang_rollout.Sample, "Status", SampleStatus)
    state = RolloutStateStub(remaining_batch_size=2)
    data = []
    batch_to_transfer = []
    aborted_samples = []

    added = _record_completed_rollout_group(
        [RolloutSampleStub()],
        rollout_id=0,
        data=data,
        batch_to_transfer=batch_to_transfer,
        aborted_samples=aborted_samples,
        state=state,
        target_data_size=2,
    )

    assert added == 1
    assert len(data) == 1
    assert len(batch_to_transfer) == 1
    assert aborted_samples == []
    assert state.remaining_batch_size == 2


def test_record_completed_rollout_group_excludes_aborted_samples_from_data(monkeypatch):
    from relax.engine.rollout import sglang_rollout

    monkeypatch.setattr(sglang_rollout.Sample, "Status", SampleStatus)
    state = RolloutStateStub(remaining_batch_size=2)
    data = []
    batch_to_transfer = []
    aborted_samples = []
    group = [RolloutSampleStub(status=SampleStatus.ABORTED)]

    added = _record_completed_rollout_group(
        group,
        rollout_id=3,
        data=data,
        batch_to_transfer=batch_to_transfer,
        aborted_samples=aborted_samples,
        state=state,
        target_data_size=2,
    )

    assert added == 0
    assert data == []
    assert batch_to_transfer == []
    assert aborted_samples == [group]
    assert group[0].metadata["start_rollout_id"] == 3
    assert state.remaining_batch_size == 1


@pytest.mark.asyncio
async def test_run_group_generation_tasks_ordered_preserves_input_order_and_records_completion_order():
    completion_order = []
    release_events = [asyncio.Event() for _ in range(3)]

    async def make_sample(index):
        await release_events[index].wait()
        sample = SampleStub({"name": f"sample-{index}"})
        completion_order.append(index)
        return sample

    tasks = [asyncio.create_task(make_sample(index)) for index in range(3)]
    release_events[1].set()
    await asyncio.sleep(0)
    release_events[2].set()
    await asyncio.sleep(0)
    release_events[0].set()

    results = await run_group_generation_tasks_ordered(tasks)

    assert [sample.metadata["name"] for sample in results] == ["sample-0", "sample-1", "sample-2"]
    assert completion_order == [1, 2, 0]
    assert [sample.metadata["tgsopd_group_completion_rank"] for sample in results] == [2, 0, 1]
    assert [sample.metadata["tgsopd_active_samples"] for sample in results] == [1, 3, 2]


@pytest.mark.asyncio
async def test_run_group_generation_tasks_ordered_uses_stable_order_for_already_completed_tasks():
    async def make_sample(index):
        return SampleStub({"name": f"sample-{index}"})

    tasks = [asyncio.create_task(make_sample(index)) for index in range(3)]
    await asyncio.sleep(0)

    results = await run_group_generation_tasks_ordered(tasks)

    assert [sample.metadata["name"] for sample in results] == ["sample-0", "sample-1", "sample-2"]
    assert [sample.metadata["tgsopd_group_completion_rank"] for sample in results] == [0, 1, 2]
    assert [sample.metadata["tgsopd_active_samples"] for sample in results] == [3, 2, 1]


@pytest.mark.asyncio
async def test_run_group_generation_tasks_ordered_initializes_missing_metadata():
    async def make_sample(index):
        if index == 0:
            return NoMetadataSampleStub()
        return SampleStub(None)

    tasks = [asyncio.create_task(make_sample(index)) for index in range(2)]
    results = await run_group_generation_tasks_ordered(tasks)

    assert [sample.metadata["tgsopd_group_completion_rank"] for sample in results] == [0, 1]
    assert [sample.metadata["tgsopd_active_samples"] for sample in results] == [2, 1]


@pytest.mark.asyncio
async def test_run_group_generation_tasks_ordered_preserves_none_results():
    async def make_result(index):
        if index == 1:
            return None
        return SampleStub({"name": f"sample-{index}"})

    tasks = [asyncio.create_task(make_result(index)) for index in range(3)]

    results = await run_group_generation_tasks_ordered(tasks)

    assert len(results) == 3
    assert results[0].metadata["name"] == "sample-0"
    assert results[1] is None
    assert results[2].metadata["name"] == "sample-2"


@pytest.mark.asyncio
async def test_run_group_generation_tasks_ordered_cancels_pending_children_on_cancellation():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocked_sample():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    child = asyncio.create_task(blocked_sample())
    parent = asyncio.create_task(run_group_generation_tasks_ordered([child]))
    await started.wait()

    parent.cancel()
    with pytest.raises(asyncio.CancelledError):
        await parent

    assert child.cancelled()
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_sample_task_wrapper_decrements_shared_active_state_when_sample_finishes():
    first_done = asyncio.Event()
    release_second = asyncio.Event()
    first_sample_stub = SampleStub({"name": "sample-0"})
    second_sample_stub = SampleStub({"name": "sample-1"})
    shared_state = attach_tgsopd_group_active_state([first_sample_stub, second_sample_stub], active_samples=2)
    observed_active = []

    async def first_sample():
        return first_sample_stub

    async def second_sample():
        await first_done.wait()
        observed_active.append(shared_state["active_samples"])
        release_second.set()
        return second_sample_stub

    tasks = [
        asyncio.create_task(_run_sample_generation_with_active_state(first_sample(), shared_state)),
        asyncio.create_task(_run_sample_generation_with_active_state(second_sample(), shared_state)),
    ]

    while not tasks[0].done():
        await asyncio.sleep(0)
    first_done.set()
    await release_second.wait()
    results = await run_group_generation_tasks_ordered(tasks)

    assert observed_active == [1]
    assert shared_state["active_samples"] == 0
    assert [sample.metadata["name"] for sample in results] == ["sample-0", "sample-1"]


@pytest.mark.asyncio
async def test_sample_task_wrapper_updates_active_state_without_ordered_helper():
    first_done = asyncio.Event()
    release_second = asyncio.Event()
    first_sample_stub = SampleStub({"name": "sample-0"})
    second_sample_stub = SampleStub({"name": "sample-1"})
    shared_state = attach_tgsopd_group_active_state([first_sample_stub, second_sample_stub], active_samples=2)
    observed_active = []

    async def first_sample():
        return first_sample_stub

    async def second_sample():
        await first_done.wait()
        observed_active.append(shared_state["active_samples"])
        release_second.set()
        return second_sample_stub

    first_task = asyncio.create_task(_run_sample_generation_with_active_state(first_sample(), shared_state))
    second_task = asyncio.create_task(_run_sample_generation_with_active_state(second_sample(), shared_state))

    while not first_task.done():
        await asyncio.sleep(0)
    first_done.set()
    await release_second.wait()
    results = await asyncio.gather(first_task, second_task)

    assert observed_active == [1]
    assert shared_state["active_samples"] == 0
    assert [sample.metadata["name"] for sample in results] == ["sample-0", "sample-1"]


@pytest.mark.asyncio
async def test_run_group_generation_tasks_ordered_updates_shared_active_state_for_running_samples():
    first_sample_stub = SampleStub({"name": "sample-0"})
    second_sample_stub = SampleStub({"name": "sample-1"})
    shared_state = attach_tgsopd_group_active_state([first_sample_stub, second_sample_stub], active_samples=2)

    async def first_sample():
        return first_sample_stub

    async def second_sample():
        return second_sample_stub

    tasks = [asyncio.create_task(first_sample()), asyncio.create_task(second_sample())]
    results = await run_group_generation_tasks_ordered(tasks)

    assert [sample.metadata["name"] for sample in results] == ["sample-0", "sample-1"]
    assert [sample.metadata["tgsopd_group_completion_rank"] for sample in results] == [0, 1]
    assert [sample.metadata["tgsopd_active_samples"] for sample in results] == [2, 1]
    assert shared_state["active_samples"] == 2


def test_should_disable_async_completion_trace_reads_env_switch():
    assert should_disable_async_completion_trace({}) is False
    assert should_disable_async_completion_trace({"TGSOPD_DISABLE_ASYNC_COMPLETION_TRACE": "0"}) is False
    assert should_disable_async_completion_trace({"TGSOPD_DISABLE_ASYNC_COMPLETION_TRACE": "1"}) is True
