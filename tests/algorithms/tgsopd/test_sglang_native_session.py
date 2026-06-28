# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace


def test_build_first_chunk_payload_has_session_id_not_rid():
    from relax.algorithms.tgsopd.sglang_native_session import build_session_draft_payload

    payload = build_session_draft_payload(
        is_first=True,
        session_id="sess-1",
        last_rid=None,
        prefix_ids=[1, 2, 3],
        draft_len=32,
        sampling_params={"temperature": 0.7, "top_p": 0.9},
    )

    sp = payload["sampling_params"]
    assert sp["max_new_tokens"] == 32
    assert sp["temperature"] == 0.7
    assert sp["top_p"] == 0.9
    assert payload["input_ids"] == [1, 2, 3]
    sp_session = payload["session_params"]
    assert sp_session["id"] == "sess-1"
    # First chunk: session_params must NOT have "rid" (SGLang creates root request)
    assert "rid" not in sp_session
    assert sp_session["replace"] is False
    # Payload-level rid still set for request routing
    assert payload["rid"] is not None
    assert payload["rid"] == "sess-1:chunk-0"


def test_build_append_chunk_payload_uses_batched_empty_input_ids_sentinel():
    from relax.algorithms.tgsopd.sglang_native_session import build_session_draft_payload

    payload = build_session_draft_payload(
        is_first=False,
        session_id="sess-1",
        last_rid="sess-1:chunk-1",
        prefix_ids=[1, 2, 3, 10, 11],
        draft_len=32,
        sampling_params={"temperature": 0.7},
    )

    sp_session = payload["session_params"]
    assert sp_session["id"] == "sess-1"
    assert sp_session["rid"] == "sess-1:chunk-1"
    assert sp_session["replace"] is False
    # Append with no new tokens: SGLang's HTTP layer rejects a single-example empty
    # input_ids list; batch form lets Session.create_req() append previous output.
    assert payload["input_ids"] == [[]]


def test_build_append_chunk_payload_can_include_new_input_ids():
    from relax.algorithms.tgsopd.sglang_native_session import build_session_draft_payload

    payload = build_session_draft_payload(
        is_first=False,
        session_id="sess-1",
        last_rid="sess-1:chunk-1",
        prefix_ids=[1, 2, 3, 10, 11],
        draft_len=32,
        sampling_params={"temperature": 0.7},
        append_input_ids=[10, 11],
    )

    assert payload["input_ids"] == [10, 11]


def test_extract_output_ids_and_logprobs_from_standard_response():
    from relax.algorithms.tgsopd.sglang_native_session import extract_output_ids_and_logprobs

    response = {"output_ids": [10, 11, 12], "meta_info": {"output_token_logprobs": [[-0.1, 10], [-0.2, 11], [-0.3, 12]]}}

    ids, logprobs = extract_output_ids_and_logprobs(response)
    assert ids == [10, 11, 12]
    assert logprobs == [-0.1, -0.2, -0.3]


def test_extract_output_ids_and_logprobs_from_batched_response():
    from relax.algorithms.tgsopd.sglang_native_session import extract_output_ids_and_logprobs, normalize_generate_response

    response = [{"output_ids": [10, 11], "meta_info": {"id": "rid_0", "output_token_logprobs": [[-0.1, 10], [-0.2, 11]]}}]

    normalized = normalize_generate_response(response)
    assert normalized["meta_info"]["id"] == "rid_0"
    ids, logprobs = extract_output_ids_and_logprobs(response)
    assert ids == [10, 11]
    assert logprobs == [-0.1, -0.2]


def test_is_native_session_enabled_defaults_false(monkeypatch):
    monkeypatch.delenv("TGSOPD_NATIVE_SESSION", raising=False)

    from relax.algorithms.tgsopd.sglang_native_session import is_native_session_enabled

    assert is_native_session_enabled(None) is False


def test_is_native_session_enabled_true_when_env_is_1(monkeypatch):
    monkeypatch.setenv("TGSOPD_NATIVE_SESSION", "1")

    from relax.algorithms.tgsopd.sglang_native_session import is_native_session_enabled

    assert is_native_session_enabled(None) is True


def test_is_native_session_enabled_true_for_native_chunk_sglang_native_args(monkeypatch):
    monkeypatch.delenv("TGSOPD_NATIVE_SESSION", raising=False)

    from relax.algorithms.tgsopd.sglang_native_session import is_native_session_enabled

    args = Namespace(tgsopd_native_chunk_paired=True, tgsopd_native_chunk_student_session="sglang-native")

    assert is_native_session_enabled(args) is True


def test_is_native_session_enabled_false_for_native_chunk_stateful_args(monkeypatch):
    monkeypatch.delenv("TGSOPD_NATIVE_SESSION", raising=False)

    from relax.algorithms.tgsopd.sglang_native_session import is_native_session_enabled

    args = Namespace(tgsopd_native_chunk_paired=True, tgsopd_native_chunk_student_session="stateful")

    assert is_native_session_enabled(args) is False


def test_is_native_session_enabled_respects_explicit_arg(monkeypatch):
    monkeypatch.setenv("TGSOPD_NATIVE_SESSION", "1")

    from relax.algorithms.tgsopd.sglang_native_session import is_native_session_enabled

    assert is_native_session_enabled(Namespace(tgsopd_native_session=False)) is False
    assert is_native_session_enabled(Namespace(tgsopd_native_session="true")) is True
