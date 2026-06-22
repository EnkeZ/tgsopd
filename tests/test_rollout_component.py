# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import concurrent.futures
import threading
import time
from types import SimpleNamespace

import pytest

from relax.components.rollout import Rollout, _await_ray_ref_without_cancelling_remote
from relax.distributed.ray.rollout import _await_to_thread_without_cancelling_work


@pytest.mark.asyncio
async def test_rollout_run_cancellation_does_not_cancel_background_rollout_task():
    rollout = object.__new__(Rollout.func_or_class)
    rollout.config = SimpleNamespace(rollout_global_dataset=False)
    rollout._run_task = None
    rollout._stop_event = asyncio.Event()
    completed = asyncio.Event()

    async def fake_async_run():
        try:
            await asyncio.sleep(0.05)
            completed.set()
        except asyncio.CancelledError:
            completed.set()
            raise

    rollout._async_run = fake_async_run

    run_task = asyncio.create_task(rollout.run())
    await asyncio.sleep(0)
    run_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await run_task

    assert rollout._run_task is not None
    assert not rollout._run_task.cancelled()

    await asyncio.wait_for(completed.wait(), timeout=1.0)
    await rollout._run_task


@pytest.mark.asyncio
async def test_to_thread_waiter_cancellation_does_not_cancel_rollout_work():
    started = threading.Event()
    allow_finish = threading.Event()
    finished = threading.Event()

    def blocking_work():
        started.set()
        allow_finish.wait(timeout=1.0)
        finished.set()
        return "done"

    waiter = asyncio.create_task(_await_to_thread_without_cancelling_work(blocking_work))
    assert await asyncio.wait_for(asyncio.to_thread(started.wait, 1.0), timeout=1.5)

    waiter.cancel()
    await asyncio.sleep(0)

    assert not finished.is_set()
    allow_finish.set()

    result = await asyncio.wait_for(waiter, timeout=1.0)

    assert result == "done"
    assert finished.is_set()


@pytest.mark.asyncio
async def test_to_thread_waiter_repeated_cancellation_does_not_cancel_rollout_work():
    started = threading.Event()
    allow_finish = threading.Event()
    finished = threading.Event()

    def blocking_work():
        started.set()
        allow_finish.wait(timeout=1.0)
        finished.set()
        return "done"

    waiter = asyncio.create_task(_await_to_thread_without_cancelling_work(blocking_work))
    assert await asyncio.wait_for(asyncio.to_thread(started.wait, 1.0), timeout=1.5)

    waiter.cancel()
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)

    assert not finished.is_set()
    allow_finish.set()

    result = await asyncio.wait_for(waiter, timeout=1.0)

    assert result == "done"
    assert finished.is_set()


@pytest.mark.asyncio
async def test_to_thread_waiter_forwards_keyword_arguments():
    def blocking_work(*, evaluation):
        return evaluation

    result = await _await_to_thread_without_cancelling_work(blocking_work, evaluation=False)

    assert result is False


@pytest.mark.asyncio
async def test_await_ray_ref_cancellation_after_cancellation_handler_does_not_cancel_rollout_work():
    started = threading.Event()
    allow_finish = threading.Event()
    finished = threading.Event()

    def blocking_work():
        started.set()
        allow_finish.wait(timeout=1.0)
        finished.set()
        return "done"

    waiter = asyncio.create_task(_await_to_thread_without_cancelling_work(blocking_work))
    assert await asyncio.wait_for(asyncio.to_thread(started.wait, 1.0), timeout=1.5)

    waiter.cancel()
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)

    assert not finished.is_set()
    allow_finish.set()

    result = await asyncio.wait_for(waiter, timeout=1.0)

    assert result == "done"
    assert finished.is_set()


@pytest.mark.asyncio
async def test_await_ray_ref_cancellation_waits_for_remote_ref_to_finish():
    class _FakeRef:
        def __init__(self):
            self.cancelled = False
            self.completed = False

            async def _complete():
                await asyncio.sleep(0.05)
                self.completed = True
                return "done"

            self.future = asyncio.create_task(_complete())

        def cancel(self):
            self.cancelled = True
            self.future.cancel()

    fake_ref = _FakeRef()
    started_at = time.monotonic()

    waiter = asyncio.create_task(_await_ray_ref_without_cancelling_remote(fake_ref))
    await asyncio.sleep(0)
    waiter.cancel()

    result = await asyncio.wait_for(waiter, timeout=1.0)

    assert result == "done"
    assert not fake_ref.cancelled
    assert fake_ref.completed
    assert time.monotonic() - started_at < 1.0


@pytest.mark.asyncio
async def test_await_ray_ref_accepts_refs_with_future_method():
    class _FakeRef:
        def __init__(self):
            self.future_called = False
            self._future = asyncio.Future()
            self._future.set_result("done")

        def future(self):
            self.future_called = True
            return self._future

    fake_ref = _FakeRef()

    result = await _await_ray_ref_without_cancelling_remote(fake_ref)

    assert result == "done"
    assert fake_ref.future_called


@pytest.mark.asyncio
async def test_await_ray_ref_waits_for_wrapped_concurrent_future_on_waiter_cancel():
    future = concurrent.futures.Future()
    ref = SimpleNamespace(future=lambda: future)
    waiter_cancelled = threading.Event()

    waiter = asyncio.create_task(_await_ray_ref_without_cancelling_remote(ref))
    await asyncio.sleep(0)
    waiter.cancel()

    await asyncio.sleep(0)
    assert not future.cancelled()

    def complete_future():
        waiter_cancelled.wait(timeout=1.0)
        future.set_result("done")

    thread = threading.Thread(target=complete_future)
    thread.start()
    waiter_cancelled.set()
    result = await asyncio.wait_for(waiter, timeout=1.0)
    thread.join(timeout=1.0)

    assert result == "done"

@pytest.mark.asyncio
async def test_await_ray_ref_uses_ray_get_for_object_ref(monkeypatch):
    class _FakeObjectRef:
        pass

    ref = _FakeObjectRef()
    calls = []

    def fake_ray_get(obj_ref):
        calls.append(obj_ref)
        return "done"

    monkeypatch.setattr("relax.components.rollout.ray.ObjectRef", _FakeObjectRef)
    monkeypatch.setattr("relax.components.rollout.ray.get", fake_ray_get)

    result = await _await_ray_ref_without_cancelling_remote(ref)

    assert result == "done"
    assert calls == [ref]
