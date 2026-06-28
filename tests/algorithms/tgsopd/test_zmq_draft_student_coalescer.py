# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio

import pytest

from relax.algorithms.tgsopd.zmq_draft_student_coalescer import StudentDraftCoalescer


@pytest.mark.asyncio
async def test_student_draft_coalescer_returns_single_response():
    async def fake_post(url, payload, headers=None):
        return {"url": url, "rid": payload["rid"], "headers": headers}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=1, max_batch_size=4, max_inflight=2)

    result = await coalescer.submit(
        url="http://router/generate",
        payload={"rid": "req-1:draft:0"},
        headers={"X-SMG-Routing-Key": "session-a"},
        req_id="req-1",
        start_step=0,
    )

    assert result.response == {
        "url": "http://router/generate",
        "rid": "req-1:draft:0",
        "headers": {"X-SMG-Routing-Key": "session-a"},
    }
    assert result.flush_size == 1
    assert result.mode == "single"


@pytest.mark.asyncio
async def test_student_draft_coalescer_flushes_concurrent_submits_together():
    async def fake_post(url, payload, headers=None):
        await asyncio.sleep(0)
        return {"rid": payload["rid"]}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=20, max_batch_size=8, max_inflight=4)

    results = await asyncio.gather(
        *[
            coalescer.submit(
                url="http://router/generate",
                payload={"rid": f"req-{idx}:draft:0"},
                headers={"X-SMG-Routing-Key": "session-a"},
                req_id=f"req-{idx}",
                start_step=0,
            )
            for idx in range(3)
        ]
    )

    assert [result.response["rid"] for result in results] == [
        "req-0:draft:0",
        "req-1:draft:0",
        "req-2:draft:0",
    ]
    assert {result.flush_size for result in results} == {3}


@pytest.mark.asyncio
async def test_student_draft_coalescer_flushes_immediately_at_max_batch_size():
    async def fake_post(url, payload, headers=None):
        return {"rid": payload["rid"]}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=1000, max_batch_size=2, max_inflight=2)

    results = await asyncio.wait_for(
        asyncio.gather(
            coalescer.submit(
                url="http://router/generate",
                payload={"rid": "req-1:draft:0"},
                headers=None,
                req_id="req-1",
                start_step=0,
            ),
            coalescer.submit(
                url="http://router/generate",
                payload={"rid": "req-2:draft:0"},
                headers=None,
                req_id="req-2",
                start_step=0,
            ),
        ),
        timeout=0.5,
    )

    assert {result.flush_size for result in results} == {2}


@pytest.mark.asyncio
async def test_student_draft_coalescer_keeps_routing_keys_in_separate_lanes():
    async def fake_post(url, payload, headers=None):
        return {"rid": payload["rid"], "routing": headers["X-SMG-Routing-Key"]}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=20, max_batch_size=8, max_inflight=4)

    results = await asyncio.gather(
        coalescer.submit(
            url="http://router/generate",
            payload={"rid": "req-1:draft:0"},
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://router/generate",
            payload={"rid": "req-2:draft:0"},
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert [result.response["routing"] for result in results] == ["session-a", "session-b"]
    assert [result.flush_size for result in results] == [1, 1]


@pytest.mark.asyncio
async def test_student_draft_coalescer_isolates_single_request_failure():
    async def fake_post(url, payload, headers=None):
        if payload["rid"] == "req-bad:draft:0":
            raise RuntimeError("boom")
        return {"rid": payload["rid"]}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=10, max_batch_size=4, max_inflight=2)

    ok_task = asyncio.create_task(
        coalescer.submit(
            url="http://router/generate",
            payload={"rid": "req-ok:draft:0"},
            headers=None,
            req_id="req-ok",
            start_step=0,
        )
    )
    bad_task = asyncio.create_task(
        coalescer.submit(
            url="http://router/generate",
            payload={"rid": "req-bad:draft:0"},
            headers=None,
            req_id="req-bad",
            start_step=0,
        )
    )

    ok_result = await ok_task
    with pytest.raises(RuntimeError, match="boom"):
        await bad_task
    assert ok_result.response == {"rid": "req-ok:draft:0"}


@pytest.mark.asyncio
async def test_student_draft_coalescer_drops_cancelled_pending_request():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(payload["rid"])
        return {"rid": payload["rid"]}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=50, max_batch_size=4, max_inflight=2)
    task = asyncio.create_task(
        coalescer.submit(
            url="http://router/generate",
            payload={"rid": "req-cancel:draft:0"},
            headers=None,
            req_id="req-cancel",
            start_step=0,
        )
    )

    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.08)

    assert calls == []


@pytest.mark.asyncio
async def test_student_draft_coalescer_respects_max_inflight():
    active = 0
    max_seen = 0

    async def fake_post(url, payload, headers=None):
        nonlocal active, max_seen
        active += 1
        max_seen = max(max_seen, active)
        await asyncio.sleep(0.02)
        active -= 1
        return {"rid": payload["rid"]}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=1, max_batch_size=8, max_inflight=2)

    await asyncio.gather(
        *[
            coalescer.submit(
                url="http://router/generate",
                payload={"rid": f"req-{idx}:draft:0"},
                headers=None,
                req_id=f"req-{idx}",
                start_step=0,
            )
            for idx in range(5)
        ]
    )

    assert max_seen == 2


@pytest.mark.asyncio
async def test_student_draft_coalescer_batch_mode_posts_once_for_same_lane():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"url": url, "payload": payload, "headers": headers})
        return [
            {"rid": "req-1:draft:0", "text": "a"},
            {"rid": "req-2:draft:0", "text": "b"},
        ]

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=20, max_batch_size=8, max_inflight=4, mode="batch")

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [1, 2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [3, 4],
                "sampling_params": {"max_new_tokens": 8},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 1
    assert calls[0] == {
        "url": "http://worker/generate",
        "payload": {
            "input_ids": [[1, 2], [3, 4]],
            "sampling_params": [{"max_new_tokens": 4}, {"max_new_tokens": 8}],
            "return_logprob": [True, True],
            "rid": ["req-1:draft:0", "req-2:draft:0"],
        },
        "headers": {"X-SMG-Routing-Key": "session-a"},
    }
    assert [result.response for result in results] == [
        {"rid": "req-1:draft:0", "text": "a"},
        {"rid": "req-2:draft:0", "text": "b"},
    ]
    assert {result.flush_size for result in results} == {2}
    assert {result.mode for result in results} == {"batch"}


@pytest.mark.asyncio
async def test_student_draft_coalescer_batch_mode_keeps_routing_keys_separate():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"payload": payload, "headers": headers})
        return [{"rid": payload["rid"][0], "routing": headers["X-SMG-Routing-Key"]}]

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=20, max_batch_size=8, max_inflight=4, mode="batch")

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 2
    assert {tuple(call["payload"]["rid"]) for call in calls} == {("req-1:draft:0",), ("req-2:draft:0",)}
    assert [result.response["routing"] for result in results] == ["session-a", "session-b"]
    assert [result.flush_size for result in results] == [1, 1]


@pytest.mark.asyncio
async def test_student_draft_coalescer_batch_mode_splits_response_by_rid_or_order():
    calls = 0

    async def fake_post(url, payload, headers=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return [
                {"rid": "req-2:draft:0", "text": "b"},
                {"rid": "req-1:draft:0", "text": "a"},
            ]
        return [{"text": "c"}, {"text": "d"}]

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=20, max_batch_size=8, max_inflight=4, mode="batch")

    first = await asyncio.gather(
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers=None,
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers=None,
            req_id="req-2",
            start_step=0,
        ),
    )
    second = await asyncio.gather(
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [3],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-3:draft:0",
            },
            headers=None,
            req_id="req-3",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [4],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-4:draft:0",
            },
            headers=None,
            req_id="req-4",
            start_step=0,
        ),
    )

    assert [result.response["text"] for result in first] == ["a", "b"]
    assert [result.response["text"] for result in second] == ["c", "d"]


@pytest.mark.asyncio
async def test_student_draft_coalescer_batch_mode_falls_back_to_single_on_post_error():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(payload)
        if isinstance(payload["rid"], list):
            raise RuntimeError("batch unsupported")
        return {"rid": payload["rid"]}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=20, max_batch_size=8, max_inflight=4, mode="batch")

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers=None,
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers=None,
            req_id="req-2",
            start_step=0,
        ),
    )

    assert [call["rid"] for call in calls] == [["req-1:draft:0", "req-2:draft:0"], "req-1:draft:0", "req-2:draft:0"]
    assert [result.response["rid"] for result in results] == ["req-1:draft:0", "req-2:draft:0"]
    assert {result.mode for result in results} == {"single"}


@pytest.mark.asyncio
async def test_student_draft_coalescer_batch_mode_falls_back_to_single_on_unsupported_response_shape():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(payload)
        if isinstance(payload["rid"], list):
            return {"rid": payload["rid"]}
        return {"rid": payload["rid"]}

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=20, max_batch_size=8, max_inflight=4, mode="batch")

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers=None,
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers=None,
            req_id="req-2",
            start_step=0,
        ),
    )

    assert [call["rid"] for call in calls] == [["req-1:draft:0", "req-2:draft:0"], "req-1:draft:0", "req-2:draft:0"]
    assert [result.response["rid"] for result in results] == ["req-1:draft:0", "req-2:draft:0"]


@pytest.mark.asyncio
async def test_student_draft_coalescer_batch_mode_skips_cancelled_pending():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(payload)
        return [{"rid": rid} for rid in payload["rid"]]

    coalescer = StudentDraftCoalescer(post_fn=fake_post, window_ms=50, max_batch_size=8, max_inflight=4, mode="batch")
    cancelled = asyncio.create_task(
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-cancel:draft:0",
            },
            headers=None,
            req_id="req-cancel",
            start_step=0,
        )
    )
    kept = asyncio.create_task(
        coalescer.submit(
            url="http://worker/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-keep:draft:0",
            },
            headers=None,
            req_id="req-keep",
            start_step=0,
        )
    )

    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    kept_result = await kept

    assert calls[0]["rid"] == ["req-keep:draft:0"]
    assert kept_result.response == {"rid": "req-keep:draft:0"}


@pytest.mark.asyncio
async def test_student_draft_coalescer_url_lane_batches_different_routing_keys():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"url": url, "payload": payload, "headers": headers})
        return [
            {"rid": "req-1:draft:0", "text": "a"},
            {"rid": "req-2:draft:0", "text": "b"},
        ]

    coalescer = StudentDraftCoalescer(
        post_fn=fake_post,
        window_ms=20,
        max_batch_size=8,
        max_inflight=4,
        mode="batch",
        lane_key_mode="url",
    )

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [1, 2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [3, 4],
                "sampling_params": {"max_new_tokens": 8},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 1
    assert calls[0]["url"] == "http://worker-0/generate"
    assert calls[0]["payload"]["rid"] == ["req-1:draft:0", "req-2:draft:0"]
    assert [result.response["text"] for result in results] == ["a", "b"]
    assert {result.flush_size for result in results} == {2}
    assert {result.mode for result in results} == {"batch"}


@pytest.mark.asyncio
async def test_student_draft_coalescer_url_lane_keeps_worker_urls_separate():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"url": url, "payload": payload})
        return [{"rid": payload["rid"][0], "url": url}]

    coalescer = StudentDraftCoalescer(
        post_fn=fake_post,
        window_ms=20,
        max_batch_size=8,
        max_inflight=4,
        mode="batch",
        lane_key_mode="url",
    )

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker-1/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 2
    assert {call["url"] for call in calls} == {"http://worker-0/generate", "http://worker-1/generate"}
    assert [result.flush_size for result in results] == [1, 1]
    assert [result.response["url"] for result in results] == [
        "http://worker-0/generate",
        "http://worker-1/generate",
    ]


@pytest.mark.asyncio
async def test_student_draft_coalescer_default_routing_lane_still_separates_routing_keys():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"payload": payload, "headers": headers})
        return [{"rid": payload["rid"][0], "routing": headers["X-SMG-Routing-Key"]}]

    coalescer = StudentDraftCoalescer(
        post_fn=fake_post,
        window_ms=20,
        max_batch_size=8,
        max_inflight=4,
        mode="batch",
    )

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 2
    assert [result.flush_size for result in results] == [1, 1]
    assert [result.response["routing"] for result in results] == ["session-a", "session-b"]


def test_tgsopd_zmq_draft_coalesce_lane_key_cli_flag_defaults_to_routing():
    import argparse

    from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments

    parser = add_tgsopd_arguments(argparse.ArgumentParser())

    args = parser.parse_args([])

    assert args.tgsopd_zmq_draft_coalesce_lane_key == "routing"


def test_tgsopd_zmq_draft_coalesce_lane_key_cli_flag_accepts_url():
    import argparse

    from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments

    parser = add_tgsopd_arguments(argparse.ArgumentParser())

    args = parser.parse_args(["--tgsopd-zmq-draft-coalesce-lane-key", "url"])

    assert args.tgsopd_zmq_draft_coalesce_lane_key == "url"


@pytest.mark.asyncio
async def test_get_student_draft_coalescer_uses_url_lane_from_args():
    from argparse import Namespace

    from relax.algorithms.tgsopd.zmq_draft_student_coalescer import get_student_draft_coalescer

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(payload)
        return [{"rid": rid} for rid in payload["rid"]]

    args = Namespace(
        tgsopd_zmq_draft_coalesce_mode="batch",
        tgsopd_zmq_draft_coalesce_window_ms=20,
        tgsopd_zmq_draft_coalesce_max_batch_size=8,
        tgsopd_zmq_draft_coalesce_max_inflight=4,
        tgsopd_zmq_draft_coalesce_lane_key="url",
    )
    coalescer = get_student_draft_coalescer(args, fake_post)

    results = await asyncio.gather(
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-1:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-a"},
            req_id="req-1",
            start_step=0,
        ),
        coalescer.submit(
            url="http://worker-0/generate",
            payload={
                "input_ids": [2],
                "sampling_params": {"max_new_tokens": 4},
                "return_logprob": True,
                "rid": "req-2:draft:0",
            },
            headers={"X-SMG-Routing-Key": "session-b"},
            req_id="req-2",
            start_step=0,
        ),
    )

    assert len(calls) == 1
    assert calls[0]["rid"] == ["req-1:draft:0", "req-2:draft:0"]
    assert [result.response["rid"] for result in results] == ["req-1:draft:0", "req-2:draft:0"]
