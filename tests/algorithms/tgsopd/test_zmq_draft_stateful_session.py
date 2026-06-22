# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.algorithms.tgsopd.stateful_session import (
    TgsopdStatefulSessionClient,
    build_tgsopd_session_generate_payload,
    close_tgsopd_stateful_session,
    create_tgsopd_stateful_session,
    generate_tgsopd_stateful_session,
    is_student_draft_stateful_session_enabled,
    probe_tgsopd_stateful_session,
    reset_tgsopd_stateful_session,
    unwrap_tgsopd_session_generate_response,
)


def test_stateful_session_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION", raising=False)
    args = Namespace()

    assert is_student_draft_stateful_session_enabled(args) is False


def test_stateful_session_can_be_enabled_by_args():
    args = Namespace(tgsopd_zmq_draft_stateful_session=True)

    assert is_student_draft_stateful_session_enabled(args) is True


def test_stateful_session_can_be_enabled_by_env(monkeypatch):
    monkeypatch.setenv("TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION", "1")
    args = Namespace(tgsopd_zmq_draft_stateful_session=None)

    assert is_student_draft_stateful_session_enabled(args) is True


def test_build_tgsopd_session_generate_payload_uses_full_prefix_ids_and_sampling_params():
    payload = build_tgsopd_session_generate_payload(
        session_id="sess-1",
        prefix_ids=[1, 2, 3],
        current_draft_len=8,
        sampling_params={"temperature": 0.7, "top_p": 0.9, "top_k": 20},
        fallback_to_generate=True,
    )

    assert payload == {
        "session_id": "sess-1",
        "input_ids": [1, 2, 3],
        "sampling_params": {
            "max_new_tokens": 8,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 20,
        },
        "fallback_to_generate": True,
    }


def test_unwrap_tgsopd_session_generate_response_returns_inner_generate_output():
    response = {
        "success": True,
        "session_id": "sess-1",
        "mode": "fallback_generate",
        "output": {"output_ids": [11, 22], "meta_info": {"completion_tokens": 2}},
    }

    output = unwrap_tgsopd_session_generate_response(response)

    assert output == {"output_ids": [11, 22], "meta_info": {"completion_tokens": 2}}


def test_unwrap_tgsopd_session_generate_response_rejects_failed_wrapper():
    response = {
        "success": False,
        "session_id": "sess-1",
        "mode": "unavailable",
        "message": "TGSOPD session does not exist",
        "reasons": ["session_not_found"],
    }

    with pytest.raises(RuntimeError, match="session_not_found"):
        unwrap_tgsopd_session_generate_response(response)


def test_stateful_session_client_generate_url_points_to_session_endpoint():
    client = TgsopdStatefulSessionClient(worker_url="http://worker-a:30000", session_id="sess-1", mode="phase1")

    assert client.generate_url == "http://worker-a:30000/tgsopd_session_generate"
    assert client.reset_url == "http://worker-a:30000/tgsopd_session_reset"
    assert client.close_url == "http://worker-a:30000/tgsopd_session_close"


@pytest.mark.asyncio
async def test_probe_tgsopd_stateful_session_posts_to_probe_endpoint():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"available": True, "mode": "phase1_fallback_only", "reasons": []}

    available, mode, reasons = await probe_tgsopd_stateful_session("http://worker-a:30000/", fake_post)

    assert available is True
    assert mode == "phase1_fallback_only"
    assert reasons == []
    assert calls == [("http://worker-a:30000/tgsopd/direct_worker/probe", {}, None)]


@pytest.mark.asyncio
async def test_probe_tgsopd_stateful_session_returns_unavailable_reasons():
    async def fake_post(url, payload, headers=None):
        return {"available": False, "mode": "unavailable", "reasons": ["tp_size must be 1"]}

    available, mode, reasons = await probe_tgsopd_stateful_session("http://worker-a:30000", fake_post)

    assert available is False
    assert mode == "unavailable"
    assert reasons == ["tp_size must be 1"]


@pytest.mark.asyncio
async def test_create_tgsopd_stateful_session_returns_client():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"success": True, "session_id": "sess-1", "mode": "phase1_fallback_only"}

    client = await create_tgsopd_stateful_session("http://worker-a:30000/", fake_post, session_id="sess-1")

    assert client == TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000",
        session_id="sess-1",
        mode="phase1_fallback_only",
    )
    assert calls == [
        (
            "http://worker-a:30000/tgsopd_session_create",
            {"session_id": "sess-1", "fallback_to_generate": True},
            None,
        )
    ]


@pytest.mark.asyncio
async def test_create_tgsopd_stateful_session_raises_on_failure():
    async def fake_post(url, payload, headers=None):
        return {"success": False, "message": "create failed", "reasons": ["unavailable"]}

    with pytest.raises(RuntimeError, match="unavailable"):
        await create_tgsopd_stateful_session("http://worker-a:30000", fake_post, session_id="sess-1")


@pytest.mark.asyncio
async def test_generate_tgsopd_stateful_session_wraps_session_response_into_generate_output():
    calls = []
    client = TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000",
        session_id="sess-1",
        mode="phase1_fallback_only",
    )

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {
            "success": True,
            "session_id": "sess-1",
            "mode": "phase1_fallback_only",
            "output": {"output_ids": [4, 5], "meta_info": {"completion_tokens": 2}},
        }

    output = await generate_tgsopd_stateful_session(
        client,
        fake_post,
        prefix_ids=[1, 2, 3],
        current_draft_len=2,
        sampling_params={"temperature": 0.8, "top_p": 0.95, "top_k": 10},
        headers={"x-test": "1"},
    )

    assert output == {"output_ids": [4, 5], "meta_info": {"completion_tokens": 2}}
    assert calls == [
        (
            "http://worker-a:30000/tgsopd_session_generate",
            {
                "session_id": "sess-1",
                "input_ids": [1, 2, 3],
                "sampling_params": {
                    "max_new_tokens": 2,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 10,
                },
                "fallback_to_generate": True,
            },
            {"x-test": "1"},
        )
    ]


@pytest.mark.asyncio
async def test_reset_and_close_tgsopd_stateful_session_return_success_flags():
    calls = []
    client = TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000/",
        session_id="sess-1",
        mode="phase1_fallback_only",
    )

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/tgsopd_session_reset"):
            return {"success": True}
        return {"success": False}

    reset_success = await reset_tgsopd_stateful_session(client, fake_post)
    close_success = await close_tgsopd_stateful_session(client, fake_post)

    assert reset_success is True
    assert close_success is False
    assert calls == [
        ("http://worker-a:30000/tgsopd_session_reset", {"session_id": "sess-1"}, None),
        ("http://worker-a:30000/tgsopd_session_close", {"session_id": "sess-1"}, None),
    ]
