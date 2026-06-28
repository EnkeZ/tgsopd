# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.algorithms.tgsopd.zmq_draft_teacher_verify import (
    build_teacher_http_limits_kwargs,
    build_teacher_http_timeout,
    build_teacher_replay_payload,
    build_verifier_draft_event_message,
    build_verifier_startup_message,
    extract_topk_rows_from_teacher_response,
    forced_replay_topk,
    forced_replay_topk_with_consistency_check,
    process_teacher_draft_request,
)


def test_build_verifier_startup_message_includes_topology_and_flush():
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


def test_build_verifier_draft_event_message_includes_request_shape_and_flush():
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


def test_extract_topk_rows_from_teacher_response_uses_last_draft_positions():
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
    assert metrics["teacher_fallback_input_top_logprobs_present"] is False
    assert metrics["teacher_input_top_rows"] == 3
    assert metrics["teacher_input_top_last_row_len"] == 2
    assert metrics["teacher_output_top_logprobs_present"] is True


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
