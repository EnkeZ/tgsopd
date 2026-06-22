# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.algorithms.tgsopd.stateful_session import (
    TgsopdStatefulSessionClient,
    build_tgsopd_session_generate_payload,
    is_student_draft_stateful_session_enabled,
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
