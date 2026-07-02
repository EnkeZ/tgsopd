# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import httpx
import pytest
from sglang.srt.sampling.sampling_params import SamplingParams

from relax.algorithms.tgsopd.sglang_ids_only_patch import _compact_top_logprobs_to_token_ids, apply_patch
from relax.algorithms.tgsopd.zmq_draft_teacher_verify import (
    build_teacher_http_limits_kwargs,
    build_teacher_http_timeout,
    build_teacher_replay_payload,
    build_teacher_session_replay_payload,
    build_teacher_session_state_for_request,
    clear_teacher_session_state,
    commit_teacher_session_state_for_request,
    build_verifier_draft_event_message,
    build_verifier_health_message,
    build_verifier_startup_message,
    extract_topk_rows_from_teacher_response,
    forced_replay_topk,
    forced_replay_topk_with_consistency_check,
    is_fail_fast_teacher_error,
    process_teacher_draft_request,
    session_replay_topk,
)


def test_sglang_ids_only_patch_compacts_top_logprobs_rows():
    compact = _compact_top_logprobs_to_token_ids(
        [
            [(-0.1, 101, None), (-0.2, 102, None)],
            None,
            [],
            [(-0.3, 201, None)],
        ]
    )

    assert compact == [[101, 102], None, [], [201]]


def test_sglang_ids_only_patch_uses_original_request_flag_after_tokenization():
    apply_patch()

    from sglang.srt.managers import tokenizer_manager

    class DummyManager:
        def detokenize_logprob_tokens(self, token_logprobs_val, token_logprobs_idx, decode_to_text):
            return [
                (logprob, token_id, None)
                for logprob, token_id in zip(token_logprobs_val, token_logprobs_idx)
            ]

        def detokenize_top_logprobs_tokens(self, top_logprobs_val, top_logprobs_idx, decode_to_text):
            return [
                [(logprob, token_id, None) for logprob, token_id in zip(row_vals, row_ids)]
                for row_vals, row_ids in zip(top_logprobs_val, top_logprobs_idx)
            ]

    class Obj:
        return_input_top_logprobs_token_ids_only = True
        sampling_params = SamplingParams(max_new_tokens=1, temperature=0.0, custom_params={})

    class State:
        obj = Obj()
        input_token_logprobs_val = []
        input_token_logprobs_idx = []
        output_token_logprobs_val = []
        output_token_logprobs_idx = []
        input_top_logprobs_val = [[-0.1, -0.2]]
        input_top_logprobs_idx = [[101, 102]]
        output_top_logprobs_val = []
        output_top_logprobs_idx = []
        input_token_ids_logprobs_val = []
        input_token_ids_logprobs_idx = []
        output_token_ids_logprobs_val = []
        output_token_ids_logprobs_idx = []
        input_token_logprobs = []
        output_token_logprobs = []
        input_top_logprobs = []
        output_top_logprobs = []
        input_token_ids_logprobs = []
        output_token_ids_logprobs = []

    meta_info = {}
    tokenizer_manager.TokenizerManager.add_logprob_to_meta_info(
        DummyManager(), meta_info, State(), top_logprobs_num=2, token_ids_logprob=None, return_text_in_logprobs=False
    )

    assert meta_info["input_top_logprobs_token_ids"] == [[101, 102]]
    assert "input_top_logprobs" not in meta_info


    message_kwargs = build_verifier_startup_message(
        coord_endpoint="tcp://127.0.0.1:29555",
        teacher_url="http://127.0.0.1:30010",
        worker_id="zmq_draft_tch_test",
        top_k=16,
        timeout_ms=10000,
        concurrency=2,
    )

    assert "coord=tcp://127.0.0.1:29555" in message_kwargs["message"]
    assert "teacher=http://127.0.0.1:30010" in message_kwargs["message"]
    assert "worker=zmq_draft_tch_test" in message_kwargs["message"]
    assert "top_k=16" in message_kwargs["message"]
    assert message_kwargs["flush"] is True


def test_build_verifier_startup_message_can_be_passed_to_print(capsys):
    message_kwargs = build_verifier_startup_message(
        coord_endpoint="tcp://127.0.0.1:29555",
        teacher_url="http://127.0.0.1:30010",
        worker_id="zmq_draft_tch_test",
        top_k=16,
        timeout_ms=10000,
        concurrency=2,
    )

    print(*message_kwargs["args"], flush=message_kwargs["flush"])

    assert "worker=zmq_draft_tch_test" in capsys.readouterr().out




def test_build_verifier_health_message_includes_stability_fields():
    message_kwargs = build_verifier_health_message(
        worker_id="zmq_draft_tch_test",
        queue_size=2,
        queue_maxsize=4,
        queued_total=10,
        processed_total=7,
        inflight=1,
        teacher_http_transport_errors=2,
        teacher_http_status_errors=1,
        verifier_errors_total=3,
        teacher_http_last_error="ConnectError: refused",
        rss_mb=123.45,
    )

    message = message_kwargs["message"]
    assert "event=health" in message
    assert "worker=zmq_draft_tch_test" in message
    assert "rss_mb=123.45" in message
    assert "queue_size=2" in message
    assert "queue_maxsize=4" in message
    assert "queued_total=10" in message
    assert "processed_total=7" in message
    assert "backlog=3" in message
    assert "inflight=1" in message
    assert "teacher_http_errors_total=3" in message
    assert "teacher_http_transport_errors=2" in message
    assert "teacher_http_status_errors=1" in message
    assert "verifier_errors_total=3" in message
    assert "teacher_http_last_error=ConnectError: refused" in message
    assert message_kwargs["flush"] is True


def test_get_process_rss_mb_non_negative():
    from relax.algorithms.tgsopd.zmq_draft_teacher_verify import get_process_rss_mb

    assert get_process_rss_mb() >= 0.0
    message_kwargs = build_verifier_draft_event_message(
        event="pulled",
        req_id="req-1",
        start_step=7,
        prefix_len=11,
        draft_len=32,
        queue_size=1,
    )

    assert "event=pulled" in message_kwargs["message"]
    assert "req=req-1" in message_kwargs["message"]
    assert "start=7" in message_kwargs["message"]
    assert "prefix_len=11" in message_kwargs["message"]
    assert "draft_len=32" in message_kwargs["message"]
    assert "queue_size=1" in message_kwargs["message"]
    assert message_kwargs["flush"] is True

def test_build_verifier_draft_event_message_includes_completion_metrics_and_flush():
    message_kwargs = build_verifier_draft_event_message(
        event="sent",
        req_id="req-1",
        start_step=7,
        prefix_len=11,
        draft_len=32,
        queue_size=1,
        verifier_queue_ms=12.34,
        verifier_total_ms=56.78,
        teacher_http_ms=45.67,
        teacher_topk_rows=32,
    )

    assert "event=sent" in message_kwargs["message"]
    assert "verifier_queue_ms=12.34" in message_kwargs["message"]
    assert "verifier_total_ms=56.78" in message_kwargs["message"]
    assert "teacher_http_ms=45.67" in message_kwargs["message"]
    assert "teacher_topk_rows=32" in message_kwargs["message"]
    assert message_kwargs["flush"] is True


def test_build_verifier_draft_event_message_includes_error_summary():
    message_kwargs = build_verifier_draft_event_message(
        event="error",
        req_id="req-1",
        start_step=7,
        prefix_len=11,
        draft_len=32,
        queue_size=1,
        verifier_error="TimeoutError: teacher replay timed out",
    )

    assert "event=error" in message_kwargs["message"]
    assert "verifier_error=TimeoutError: teacher replay timed out" in message_kwargs["message"]


def test_build_teacher_http_limits_kwargs_clamps_to_one():
    assert build_teacher_http_limits_kwargs(concurrency=0) == {
        "max_connections": 1,
        "max_keepalive_connections": 1,
    }


def test_build_teacher_http_timeout_uses_channel_budget():
    timeout = build_teacher_http_timeout(timeout_ms=10000)

    assert timeout.connect == 10.0
    assert timeout.read == 10.0
    assert timeout.write == 10.0
    assert timeout.pool == 10.0

    payload = build_teacher_replay_payload(prefix_ids=[11, 12, 13], draft_token_ids=[21, 22], top_k=3)

    assert payload == {
        "input_ids": [11, 12, 13, 21, 22],
        "sampling_params": {
            "max_new_tokens": 1,
            "temperature": 0.0,
            "top_p": 1.0,
        },
        "return_logprob": True,
        "logprob_start_len": 2,
        "top_logprobs_num": 3,
        "return_input_top_logprobs_token_ids_only": True,
    }
    assert "custom_logit_processor" not in payload
    assert "custom_params" not in payload
    assert "request_id" not in payload


def test_build_teacher_replay_payload_can_disable_ids_only_for_consistency_check():
    payload = build_teacher_replay_payload(prefix_ids=[11], draft_token_ids=[21], top_k=3, ids_only=False)

    assert payload["input_ids"] == [11, 21]
    assert "return_input_top_logprobs_token_ids_only" not in payload


def test_build_teacher_replay_payload_handles_empty_prefix():
    payload = build_teacher_replay_payload(prefix_ids=[], draft_token_ids=[21], top_k=2)

    assert payload["input_ids"] == [21]
    assert payload["logprob_start_len"] == 0


def test_build_teacher_session_replay_payload_first_chunk_has_session_id_not_rid():
    payload = build_teacher_session_replay_payload(
        prefix_ids=[11, 12, 13],
        draft_token_ids=[21, 22],
        top_k=3,
        session_id="sess-1",
        rid="sess-1:verify-0",
    )

    assert payload["input_ids"] == [11, 12, 13, 21, 22]
    assert payload["logprob_start_len"] == 2
    assert payload["session_params"] == {"id": "sess-1", "replace": False}
    assert payload["rid"] == "sess-1:verify-0"
    assert payload["return_input_top_logprobs_token_ids_only"] is True
    assert "return_input_top_logprobs_token_ids_only" not in payload["sampling_params"]


def test_build_teacher_session_replay_payload_append_sends_only_draft_suffix():
    payload = build_teacher_session_replay_payload(
        prefix_ids=[11, 12, 13, 21, 22],
        draft_token_ids=[31, 32],
        top_k=3,
        session_id="sess-1",
        last_rid="sess-1:verify-0_0",
        rid="sess-1:verify-1",
    )

    assert payload["input_ids"] == [31, 32]
    assert payload["logprob_start_len"] == 4
    assert payload["session_params"] == {"id": "sess-1", "replace": False, "rid": "sess-1:verify-0_0"}
    assert payload["rid"] == "sess-1:verify-1"


def test_build_teacher_session_state_reuses_contiguous_prefix_and_resets_on_gap():
    state = {}

    session_id, last_rid, generation, reset = build_teacher_session_state_for_request(
        "req-1", prefix_len=10, draft_len=4, teacher_session_state=state
    )
    assert (session_id, last_rid, generation, reset) == ("req-1:teacher:0", None, 0, False)
    assert state == {}
    commit_teacher_session_state_for_request(
        "req-1",
        session_id=session_id,
        generation=generation,
        prefix_len=10,
        draft_len=4,
        response_rid="req-1:teacher:0:verify:0",
        teacher_session_state=state,
    )

    session_id, last_rid, generation, reset = build_teacher_session_state_for_request(
        "req-1", prefix_len=14, draft_len=4, teacher_session_state=state
    )
    assert (session_id, last_rid, generation, reset) == (
        "req-1:teacher:0",
        "req-1:teacher:0:verify:0",
        0,
        False,
    )

    session_id, last_rid, generation, reset = build_teacher_session_state_for_request(
        "req-1", prefix_len=12, draft_len=4, teacher_session_state=state
    )
    assert (session_id, last_rid, generation, reset) == ("req-1:teacher:1", None, 1, True)


def test_clear_teacher_session_state_removes_request_keys():
    state = {
        "req-1": "sess",
        "req-1:generation": 0,
        "req-1:last_rid": "rid",
        "req-1:expected_prefix_len": 10,
        "other": "keep",
    }

    clear_teacher_session_state("req-1", state)

    assert state == {"other": "keep"}


def test_compute_teacher_json_payload_size_handles_basic_payload():
    from relax.algorithms.tgsopd.zmq_draft_teacher_verify import compute_teacher_json_payload_size

    assert compute_teacher_json_payload_size({"input_ids": [1, 2, 3]}) > 0
    assert compute_teacher_json_payload_size(None) == 0


@pytest.mark.asyncio
async def test_forced_replay_topk_reports_payload_response_and_parse_ms(monkeypatch):
    import relax.algorithms.tgsopd.zmq_draft_teacher_verify as module

    class ResponseStub:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "meta_info": {
                    "input_top_logprobs_token_ids": [[[1, 2], [3, 4]][0], [5, 6]],
                    "cached_tokens": 3,
                    "prompt_tokens": 5,
                }
            }

    class ClientStub:
        async def post(self, url, json):
            return ResponseStub()

    perf_counter_values = iter([10.0, 12.0, 13.0, 14.0])
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(perf_counter_values))

    topk_rows, _, metrics = await module.forced_replay_topk(
        ClientStub(),
        "http://teacher:30000",
        prefix_ids=[1, 2, 3],
        draft_token_ids=[4, 5],
        top_k=2,
        ids_only=True,
    )

    assert topk_rows == [[1, 2], [5, 6]]
    assert metrics["teacher_payload_bytes"] > 0
    assert metrics["teacher_response_bytes"] > 0
    assert metrics["teacher_response_parse_ms"] == 1000.0
    assert metrics["teacher_http_ms"] == 4000.0
    assert metrics["teacher_forced_replay_input_len"] == 5
    assert metrics["teacher_topk_rows"] == 2


def test_extract_topk_rows_from_teacher_response_uses_ids_only_fast_path():
    response = {
        "meta_info": {
            "input_top_logprobs_token_ids": [
                [101, 102],
                [201, 202],
                [301, 302, 303],
                [401, 402, 403],
            ]
        }
    }

    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(response, draft_len=2, top_k=2)

    assert topk_rows == [[301, 302], [401, 402]]
    assert logprob_rows == [[], []]




def test_extract_topk_rows_from_teacher_response_uses_ids_only_alias():
    response = {
        "meta_info": {
            "input_top_logprobs_token_ids_only": [
                [101, 102],
                [201, 202],
                [301, 302, 303],
                [401, 402, 403],
            ]
        }
    }

    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(response, draft_len=2, top_k=2)

    assert topk_rows == [[301, 302], [401, 402]]
    assert logprob_rows == [[], []]


def test_extract_teacher_ids_only_metrics_marks_miss():
    from relax.algorithms.tgsopd.zmq_draft_teacher_verify import extract_teacher_ids_only_metrics

    payload = build_teacher_replay_payload(prefix_ids=[11], draft_token_ids=[21], top_k=2)
    response = {"meta_info": {"input_top_logprobs": [[(-0.1, 101)], [(-0.2, 201)]]}}

    metrics = extract_teacher_ids_only_metrics(payload, response)

    assert metrics["teacher_ids_only_requested"] is True
    assert metrics["teacher_ids_only_field_present"] is False
    assert metrics["teacher_ids_only_field_name"] == ""
    assert metrics["teacher_ids_only_missed"] is True
    assert metrics["teacher_fallback_input_top_logprobs_present"] is True


    response = {
        "meta_info": {
            "input_top_logprobs": [
                [(-0.1, 101), (-0.2, 102)],
                [(-0.3, 201), (-0.4, 202)],
                [(-0.5, 301), (-0.6, 302), (-0.7, 303)],
                [(-0.8, 401), (-0.9, 402), (-1.0, 403)],
            ]
        }
    }

    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(response, draft_len=2, top_k=2)

    assert topk_rows == [[301, 302], [401, 402]]
    assert logprob_rows == [[-0.5, -0.6], [-0.8, -0.9]]


def test_extract_topk_rows_from_teacher_response_supports_dict_fallback_items():
    response = {
        "meta_info": {
            "input_top_logprobs": [
                [{"token_id": 101, "logprob": -0.1}, {"token_id": 102, "logprob": -0.2}],
                [{"token_id": 201, "logprob": -0.3}, {"token_id": 202, "logprob": -0.4}],
                [{"token_id": 301, "logprob": -0.5}, {"token_id": 302, "logprob": -0.6}],
                [{"token_id": 401, "logprob": -0.8}, {"token_id": 402, "logprob": -0.9}],
            ]
        }
    }

    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(response, draft_len=2, top_k=2)

    assert topk_rows == [[301, 302], [401, 402]]
    assert logprob_rows == [[-0.5, -0.6], [-0.8, -0.9]]


def test_extract_topk_rows_from_teacher_response_handles_missing_rows():
    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response({}, draft_len=2, top_k=2)

    assert topk_rows == []
    assert logprob_rows == []


@pytest.mark.asyncio
async def test_forced_replay_topk_records_ids_only_metrics(monkeypatch):
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    async def fake_post_teacher_generate(client, url, payload):
        return {
            "meta_info": {
                "input_top_logprobs_token_ids": [[101, 102], [201, 202], [301, 302]],
                "output_top_logprobs": [[(-0.1, 999)]],
                "cached_tokens": 3,
            }
        }

    monkeypatch.setattr(zmq_draft_teacher_verify, "post_teacher_generate", fake_post_teacher_generate)

    topk_rows, logprob_rows, metrics = await forced_replay_topk(
        client=object(),
        teacher_url="http://teacher",
        prefix_ids=[1, 2],
        draft_token_ids=[11, 22],
        top_k=2,
    )

    assert topk_rows == [[201, 202], [301, 302]]
    assert logprob_rows == [[], []]
    assert metrics["teacher_ids_only_requested"] is True
    assert metrics["teacher_ids_only_field_present"] is True
    assert metrics["teacher_ids_only_field_name"] == "input_top_logprobs_token_ids"
    assert metrics["teacher_ids_only_missed"] is False
    assert metrics["teacher_fallback_input_top_logprobs_present"] is False
    assert metrics["teacher_input_top_rows"] == 3
    assert metrics["teacher_input_top_last_row_len"] == 2
    assert metrics["teacher_output_top_logprobs_present"] is True


@pytest.mark.asyncio
async def test_session_replay_topk_sends_session_payload_and_tracks_response_rid(monkeypatch):
    import relax.algorithms.tgsopd.zmq_draft_teacher_verify as module

    seen_payloads = []

    async def fake_post_teacher_generate(client, url, payload, *, return_parse_ms=False):
        seen_payloads.append(payload)
        response = {
            "meta_info": {
                "id": "sess-1:verify-1_0",
                "input_top_logprobs_token_ids": [[101, 102], [201, 202]],
                "cached_tokens": 7,
                "prompt_tokens": 9,
            }
        }
        return (response, 1.25) if return_parse_ms else response

    monkeypatch.setattr(module, "post_teacher_generate", fake_post_teacher_generate)

    topk_rows, logprob_rows, metrics = await session_replay_topk(
        client=object(),
        teacher_url="http://teacher",
        prefix_ids=[1, 2, 3, 4, 5],
        draft_token_ids=[4, 5],
        top_k=2,
        session_id="sess-1",
        last_rid="sess-1:verify-0_0",
        rid="sess-1:verify-1",
    )

    assert seen_payloads[0]["input_ids"] == [4, 5]
    assert seen_payloads[0]["session_params"] == {"id": "sess-1", "replace": False, "rid": "sess-1:verify-0_0"}
    assert topk_rows == [[101, 102], [201, 202]]
    assert logprob_rows == [[], []]
    assert metrics["teacher_session_enabled"] is True
    assert metrics["teacher_session_id"] == "sess-1"
    assert metrics["teacher_session_last_rid"] == "sess-1:verify-0_0"
    assert metrics["teacher_session_response_rid"] == "sess-1:verify-1_0"
    assert metrics["teacher_forced_replay_input_len"] == 2
    assert metrics["teacher_payload_bytes"] > 0
    assert metrics["teacher_response_parse_ms"] == 1.25


@pytest.mark.asyncio
async def test_forced_replay_topk_with_consistency_check_falls_back_on_mismatch(monkeypatch):
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    seen_payloads = []

    async def fake_post_teacher_generate(client, url, payload):
        seen_payloads.append(payload)
        if payload.get("return_input_top_logprobs_token_ids_only"):
            return {"meta_info": {"input_top_logprobs_token_ids": [[999], [998]]}}
        return {"meta_info": {"input_top_logprobs": [[(-0.1, 101)], [(-0.2, 201)]]}}

    monkeypatch.setattr(zmq_draft_teacher_verify, "post_teacher_generate", fake_post_teacher_generate)

    topk_rows, logprob_rows, metrics = await forced_replay_topk_with_consistency_check(
        client=object(),
        teacher_url="http://teacher",
        prefix_ids=[1],
        draft_token_ids=[11],
        top_k=1,
    )

    assert topk_rows == [[201]]
    assert logprob_rows == [[-0.2]]
    assert seen_payloads[0]["return_input_top_logprobs_token_ids_only"] is True
    assert "return_input_top_logprobs_token_ids_only" not in seen_payloads[1]
    assert metrics["teacher_ids_only_consistency_checked"] is True
    assert metrics["teacher_ids_only_consistency_match"] is False
    assert metrics["teacher_ids_only_consistency_mismatch"] is True


@pytest.mark.asyncio
async def test_forced_replay_topk_with_consistency_check_keeps_ids_only_on_match(monkeypatch):
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    async def fake_post_teacher_generate(client, url, payload):
        if payload.get("return_input_top_logprobs_token_ids_only"):
            return {"meta_info": {"input_top_logprobs_token_ids": [[101], [201]]}}
        return {"meta_info": {"input_top_logprobs": [[(-0.1, 101)], [(-0.2, 201)]]}}

    monkeypatch.setattr(zmq_draft_teacher_verify, "post_teacher_generate", fake_post_teacher_generate)

    topk_rows, logprob_rows, metrics = await forced_replay_topk_with_consistency_check(
        client=object(),
        teacher_url="http://teacher",
        prefix_ids=[1],
        draft_token_ids=[11],
        top_k=1,
    )

    assert topk_rows == [[201]]
    assert logprob_rows == [[]]
    assert metrics["teacher_ids_only_consistency_checked"] is True
    assert metrics["teacher_ids_only_consistency_match"] is True
def test_fail_fast_teacher_error_matches_http_and_oom_errors():
    request = httpx.Request("POST", "http://teacher/generate")
    response = httpx.Response(500, request=request)

    assert is_fail_fast_teacher_error(httpx.ConnectError("connection refused")) is True
    assert is_fail_fast_teacher_error(httpx.HTTPStatusError("server error", request=request, response=response)) is True
    assert is_fail_fast_teacher_error(RuntimeError("CUDA out of memory while allocating")) is True
    assert is_fail_fast_teacher_error(RuntimeError("torch.OutOfMemoryError: CUDA OOM")) is True
    assert is_fail_fast_teacher_error(TimeoutError("local queue wait timed out")) is False

@pytest.mark.asyncio
async def test_process_teacher_draft_request_uses_session_replay_when_enabled(monkeypatch):
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    class _Channel:
        def __init__(self):
            self.exchanges = []

        def exchange_draft(self, req_id, start_step, topk_rows, logprob_rows, metrics):
            self.exchanges.append((req_id, start_step, topk_rows, logprob_rows, metrics))

    seen_calls = []

    async def fake_session_replay_topk(client, teacher_url, prefix_ids, draft_token_ids, top_k, **kwargs):
        seen_calls.append((prefix_ids, draft_token_ids, kwargs))
        return [[101, 102], [201, 202]], [[], []], {"teacher_session_response_rid": "req-1:teacher:0:verify:4"}

    monkeypatch.setattr(zmq_draft_teacher_verify, "session_replay_topk", fake_session_replay_topk)

    channel = _Channel()
    state = {}
    await process_teacher_draft_request(
        ch=channel,
        client=object(),
        teacher_url="http://teacher",
        req_id="req-1",
        start_step=4,
        prefix_ids=[1, 2, 3],
        draft_token_ids=[11, 22],
        top_k=2,
        queued_at=0.0,
        teacher_session_state=state,
        teacher_session_mode="sglang-native",
    )

    assert seen_calls[0][0] == [1, 2, 3]
    assert seen_calls[0][1] == [11, 22]
    assert seen_calls[0][2]["session_id"] == "req-1:teacher:0"
    assert seen_calls[0][2]["last_rid"] is None
    assert state["req-1"] == "req-1:teacher:0"
    assert state["req-1:last_rid"] == "req-1:teacher:0:verify:4"
    assert state["req-1:expected_prefix_len"] == 5
    assert channel.exchanges[0][2] == [[101, 102], [201, 202]]
    assert channel.exchanges[0][4]["teacher_session_reset"] is False


@pytest.mark.asyncio
async def test_process_teacher_draft_request_does_not_commit_state_when_session_replay_fails(monkeypatch):
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    class _Channel:
        def __init__(self):
            self.exchanges = []

        def exchange_draft(self, req_id, start_step, topk_rows, logprob_rows, metrics):
            self.exchanges.append((req_id, start_step, topk_rows, logprob_rows, metrics))

    async def fail_session_replay_topk(*args, **kwargs):
        raise TimeoutError("teacher session replay timed out")

    monkeypatch.setattr(zmq_draft_teacher_verify, "session_replay_topk", fail_session_replay_topk)

    channel = _Channel()
    state = {}
    await process_teacher_draft_request(
        ch=channel,
        client=object(),
        teacher_url="http://teacher",
        req_id="req-1",
        start_step=4,
        prefix_ids=[1, 2, 3],
        draft_token_ids=[11, 22],
        top_k=2,
        queued_at=0.0,
        teacher_session_state=state,
        teacher_session_mode="sglang-native",
    )

    assert state == {}
    assert channel.exchanges[0][2] == []
    assert "TimeoutError: teacher session replay timed out" in channel.exchanges[0][4]["verifier_error"]


@pytest.mark.asyncio
async def test_process_teacher_draft_request_updates_error_stats_on_transport_error(monkeypatch):
    import httpx
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    class _Channel:
        def __init__(self):
            self.exchanges = []

        def exchange_draft(self, req_id, start_step, topk_rows, logprob_rows, metrics):
            self.exchanges.append((req_id, start_step, topk_rows, logprob_rows, metrics))

    async def fail_forced_replay_topk(*args, **kwargs):
        raise httpx.ConnectError("teacher refused")

    monkeypatch.setattr(zmq_draft_teacher_verify, "forced_replay_topk", fail_forced_replay_topk)

    stats = {"teacher_http_transport_errors": 0, "verifier_errors_total": 0}
    channel = _Channel()
    await process_teacher_draft_request(
        ch=channel,
        client=object(),
        teacher_url="http://teacher",
        req_id="req-1",
        start_step=4,
        prefix_ids=[1, 2, 3],
        draft_token_ids=[11, 22],
        top_k=16,
        queued_at=0.0,
        verifier_stats=stats,
    )

    assert stats["teacher_http_transport_errors"] == 1
    assert stats["verifier_errors_total"] == 1
    assert "ConnectError: teacher refused" in stats["teacher_http_last_error"]
    assert channel.exchanges[0][4]["teacher_http_transport_error"] is True
@pytest.mark.asyncio
async def test_process_teacher_draft_request_raises_on_fail_fast_transport_error(monkeypatch):
    import httpx
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    class _Channel:
        def __init__(self):
            self.exchanges = []

        def exchange_draft(self, req_id, start_step, topk_rows, logprob_rows, metrics):
            self.exchanges.append((req_id, start_step, topk_rows, logprob_rows, metrics))

    async def fail_forced_replay_topk(*args, **kwargs):
        raise httpx.ConnectError("teacher refused")

    monkeypatch.setattr(zmq_draft_teacher_verify, "forced_replay_topk", fail_forced_replay_topk)

    stats = {"teacher_http_transport_errors": 0, "verifier_errors_total": 0}
    channel = _Channel()
    with pytest.raises(httpx.ConnectError, match="teacher refused"):
        await process_teacher_draft_request(
            ch=channel,
            client=object(),
            teacher_url="http://teacher",
            req_id="req-1",
            start_step=4,
            prefix_ids=[1, 2, 3],
            draft_token_ids=[11, 22],
            top_k=16,
            queued_at=0.0,
            verifier_stats=stats,
            fail_fast_teacher_errors=True,
        )

    assert stats["teacher_http_transport_errors"] == 1
    assert stats["verifier_errors_total"] == 1
    assert channel.exchanges == []


@pytest.mark.asyncio
async def test_session_replay_topk_reopens_session_after_retry(monkeypatch):
    import httpx
    import relax.algorithms.tgsopd.zmq_draft_teacher_verify as module

    open_calls = []
    post_calls = []

    async def fake_open_teacher_native_session(client, teacher_url, *, session_id):
        open_calls.append((teacher_url, session_id))

    async def fake_post_teacher_generate(client, url, payload, *, return_parse_ms=False):
        post_calls.append(payload)
        if len(post_calls) == 1:
            raise httpx.ConnectError("temporary disconnect")
        response = {"meta_info": {"id": "sess-1:verify-0_0", "input_top_logprobs_token_ids": [[101], [201]]}}
        return (response, 0.5) if return_parse_ms else response

    monkeypatch.setattr(module, "open_teacher_native_session", fake_open_teacher_native_session)
    monkeypatch.setattr(module, "post_teacher_generate", fake_post_teacher_generate)

    topk_rows, _logprob_rows, metrics = await session_replay_topk(
        client=object(),
        teacher_url="http://teacher",
        prefix_ids=[1],
        draft_token_ids=[11],
        top_k=1,
        session_id="sess-1",
        rid="sess-1:verify-0",
    )

    assert open_calls == [("http://teacher", "sess-1")]
    assert len(post_calls) == 2
    assert topk_rows == [[201]]
    assert metrics["teacher_retry_count"] == 1


@pytest.mark.asyncio
async def test_session_replay_topk_requires_response_rid(monkeypatch):
    import relax.algorithms.tgsopd.zmq_draft_teacher_verify as module

    close_calls = []

    async def fake_post_teacher_generate(client, url, payload, *, return_parse_ms=False):
        response = {"meta_info": {"input_top_logprobs_token_ids": [[101], [201]]}}
        return (response, 0.5) if return_parse_ms else response

    async def fake_close_teacher_native_session(client, teacher_url, *, session_id):
        close_calls.append((teacher_url, session_id))

    async def fake_open_teacher_native_session(client, teacher_url, *, session_id):
        pass

    monkeypatch.setattr(module, "post_teacher_generate", fake_post_teacher_generate)
    monkeypatch.setattr(module, "close_teacher_native_session", fake_close_teacher_native_session)
    monkeypatch.setattr(module, "open_teacher_native_session", fake_open_teacher_native_session)

    with pytest.raises(RuntimeError, match="response missing meta_info.id"):
        await session_replay_topk(
            client=object(),
            teacher_url="http://teacher",
            prefix_ids=[1],
            draft_token_ids=[11],
            top_k=1,
            session_id="sess-1",
            rid="sess-1:verify-1",
        )

    assert close_calls == [("http://teacher", "sess-1")]


@pytest.mark.asyncio
async def test_process_teacher_draft_request_sends_error_reply_when_replay_fails(monkeypatch):
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    class _Channel:
        def __init__(self):
            self.exchanges = []

        def exchange_draft(self, req_id, start_step, topk_rows, logprob_rows, metrics):
            self.exchanges.append((req_id, start_step, topk_rows, logprob_rows, metrics))

    async def fail_forced_replay_topk(*args, **kwargs):
        raise TimeoutError("teacher replay timed out")

    monkeypatch.setattr(zmq_draft_teacher_verify, "forced_replay_topk", fail_forced_replay_topk)

    channel = _Channel()
    await process_teacher_draft_request(
        ch=channel,
        client=object(),
        teacher_url="http://teacher",
        req_id="req-1",
        start_step=4,
        prefix_ids=[1, 2, 3],
        draft_token_ids=[11, 22],
        top_k=16,
        queued_at=0.0,
    )

    assert channel.exchanges == [
        (
            "req-1",
            4,
            [],
            [],
            {
                "verifier_error": "TimeoutError: teacher replay timed out",
                "verifier_queue_ms": pytest.approx(channel.exchanges[0][4]["verifier_queue_ms"]),
                "verifier_total_ms": pytest.approx(channel.exchanges[0][4]["verifier_total_ms"]),
            },
        )
    ]
