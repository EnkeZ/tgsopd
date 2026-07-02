# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import copy
import time
from argparse import ArgumentParser, Namespace

import pytest

from relax.algorithms.tgsopd.channel import (
    MSG_ABORT,
    MSG_BYE,
    MSG_DRAFT_TOPK,
    MSG_EOS_ACK,
    MSG_FORCED,
    MSG_STUDENT_DRAFT,
    MSG_TEACHER_DRAFT,
    MSG_TOP_K,
    DraftSubmitHandle,
    DraftTopKPayload,
    StudentChannel,
    TeacherChannel,
    TGSOPDDraftAbortedError,
    _packb,
    decode_msg,
    encode_abort,
    encode_draft_topk_reply,
    encode_eos,
    encode_student_draft,
    encode_teacher_draft,
)
from relax.algorithms.tgsopd.coordinator import TGSOPDCoordinator
from relax.algorithms.tgsopd.zmq_draft_teacher_verify import (
    build_teacher_replay_payload,
    extract_topk_rows_from_teacher_response,
    forced_replay_topk,
    pull_student_draft_with_retry,
)
from relax.algorithms.tgsopd import zmq_draft_verify_generate
from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments
from relax.algorithms.tgsopd.stateful_session import TgsopdStatefulSessionClient
from relax.algorithms.tgsopd.zmq_draft_verify_generate import (
    StudentDraftGenerateRoute,
    apply_risk_cap_to_draft_len,
    build_and_submit_student_draft,
    build_student_draft_headers,
    build_student_draft_payload,
    build_student_draft_rid,
    build_student_recovery_payload,
    build_teacher_topk_rank_diagnostic_message,
    compute_accept_prefix_len,
    compute_cost_aware_draft_signals,
    compute_latency_aware_draft_signals,
    compute_teacher_topk_ranks,
    estimate_draft_risk,
    extract_candidate_logprobs,
    extract_sglang_cache_metrics,
    extract_single_output_token,
    extract_student_token_logprobs,
    finalize_zmq_draft_stats,
    format_tgsopd_attribution_log_fields,
    generate_zmq_draft_verify_tgsopd,
    init_risk_scheduler_stats,
    init_zmq_draft_stats,
    is_student_draft_direct_worker_enabled,
    maybe_log_student_recovery_diagnostic,
    record_adaptive_draft_state,
    record_student_http_timing,
    record_student_request_metadata,
    record_student_runtime_attribution,
    record_zmq_draft_chunk,
    record_zmq_draft_latency,
    reset_student_session_after_reject,
    resolve_native_chunk_paired_config,
    resolve_student_draft_generate_route,
    resolve_two_speed_scheduler_decision,
    resolve_student_draft_generate_url,
    resolve_student_draft_stateful_session,
    resolve_zmq_adaptive_draft_policy,
    resolve_zmq_adaptive_draft_strategy,
    resolve_zmq_draft_prefetch_full_accept_streak,
    resolve_zmq_latency_aware_draft_config,
    select_recovery_token,
    select_sticky_worker_url,
    should_keep_one_step_prefetch_for_risk_decision,
    should_submit_gated_one_step_prefetch,
    summarize_student_confidence,
    update_adaptive_draft_len,
    update_adaptive_draft_len_with_state,
    update_gated_prefetch_full_accept_streak,
    update_prefetch_cap_invariant_stats,
    update_risk_attribution_stats,
    update_risk_scheduler_stats,
)
from relax.utils.types import Sample


def test_compute_teacher_topk_ranks_marks_misses_and_zero_based_ranks():
    ranks = compute_teacher_topk_ranks([11, 22, 33], [[9, 11], [22, 23], [44, 45]])

    assert ranks == [1, 0, -1]


def test_build_teacher_topk_rank_diagnostic_message_reports_rank_context():
    message = build_teacher_topk_rank_diagnostic_message(
        req_id="req-1",
        start_step=7,
        prefix_len=10,
        draft_token_ids=[11, 22, 33],
        topk_rows=[[9, 11], [22, 23], [44, 45]],
        accept_len=2,
        effective_accept_len=2,
        ids_only_field="input_top_logprobs_token_ids",
        max_positions=2,
    )

    assert "[TGSOPD][zmq-draft-topk-rank]" in message
    assert "req=req-1" in message
    assert "start_step=7" in message
    assert "prefix_len=10" in message
    assert "draft_len=3" in message
    assert "accept_len=2" in message
    assert "effective_accept_len=2" in message
    assert "ids_only_field=input_top_logprobs_token_ids" in message
    assert "first_mismatch_offset=2" in message
    assert "first_mismatch_global_step=9" in message
    assert "student_rejected_token=33" in message
    assert "discarded_after_mismatch=0" in message
    assert "draft_tokens=[11, 22]" in message
    assert "ranks=[1, 0]" in message
    assert "first_topk=[[9, 11]]" in message
    assert "mismatch_topk=[44, 45]" in message


    msg = decode_msg(encode_student_draft("req-1", start_step=7, draft_token_ids=[11, 22, 33]))

    assert msg == {"t": MSG_STUDENT_DRAFT, "r": "req-1", "s": 7, "d": [11, 22, 33]}


def test_teacher_draft_message_round_trips():
    msg = decode_msg(
        encode_teacher_draft(
            "req-1",
            start_step=7,
            topk_rows=[[1, 2], [3, 4]],
            logprob_rows=[[-0.1, -0.2], [-0.3, -0.4]],
        )
    )

    assert msg == {
        "t": MSG_TEACHER_DRAFT,
        "r": "req-1",
        "s": 7,
        "i": [[1, 2], [3, 4]],
        "p": [[-0.1, -0.2], [-0.3, -0.4]],
    }


def test_draft_topk_reply_round_trips():
    msg = decode_msg(
        encode_draft_topk_reply(
            "req-1",
            start_step=7,
            topk_rows=[[1, 2], [3, 4]],
            logprob_rows=[[-0.1, -0.2], [-0.3, -0.4]],
        )
    )

    assert msg == {
        "t": MSG_DRAFT_TOPK,
        "r": "req-1",
        "s": 7,
        "i": [[1, 2], [3, 4]],
        "p": [[-0.1, -0.2], [-0.3, -0.4]],
    }


def test_draft_topk_reply_round_trips_with_metrics():
    msg = decode_msg(
        encode_draft_topk_reply(
            "req-1",
            start_step=7,
            topk_rows=[[1, 2]],
            logprob_rows=[[-0.1, -0.2]],
            metrics={"cached_tokens": 9, "prompt_tokens": 12},
        )
    )

    assert msg["m"] == {"cached_tokens": 9, "prompt_tokens": 12}


def test_student_channel_decodes_draft_topk_reply():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student")
    reply = {
        "t": MSG_DRAFT_TOPK,
        "r": "req-1",
        "s": 3,
        "i": [[5, 6], [7, 8]],
        "p": [[-0.5, -0.6], [-0.7, -0.8]],
    }

    payload = channel._decode_draft_topk_reply("req-1", reply)

    assert payload == DraftTopKPayload(
        top_k_ids_rows=[[5, 6], [7, 8]],
        top_k_log_probs_rows=[[-0.5, -0.6], [-0.7, -0.8]],
        metrics={},
    )


def test_teacher_channel_decodes_student_draft_reply():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher")
    reply = {"t": MSG_STUDENT_DRAFT, "r": "req-1", "s": 3, "d": [10, 20, 30]}

    draft_tokens, is_abort = channel._decode_student_draft_reply("req-1", reply)

    assert draft_tokens == [10, 20, 30]
    assert is_abort is False


def test_teacher_channel_exchanges_draft_without_waiting_for_student_draft_reply():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher")
    channel._ctx = object()
    channel._sock = object()
    sent = []

    class _Slot:
        pass

    def fake_send_nowait(payload):
        sent.append(decode_msg(payload))

    def fail_wait_slot(req_id, slot):
        raise AssertionError("teacher draft exchange should not wait for a STU_DRAFT reply")

    channel._send_nowait = fake_send_nowait
    channel._wait_slot = fail_wait_slot

    draft_tokens, is_abort = channel.exchange_draft(
        "req-1",
        start_step=4,
        topk_rows=[[1, 2], [3, 4]],
        logprob_rows=[[-0.1, -0.2], [-0.3, -0.4]],
    )

    assert sent == [
        {
            "t": MSG_TEACHER_DRAFT,
            "r": "req-1",
            "s": 4,
            "i": [[1, 2], [3, 4]],
            "p": [[-0.1, -0.2], [-0.3, -0.4]],
        }
    ]
    assert draft_tokens == []
    assert is_abort is False


def test_teacher_channel_routes_abort_to_step_keyed_forced_slots():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher")

    class _FakeSocket:
        def send(self, payload):
            pass

    channel._sock = _FakeSocket()
    slot0 = channel._send_async_with_key(("req-1", MSG_FORCED, 1), "req-1", b"step1")
    slot1 = channel._send_async_with_key(("req-1", MSG_FORCED, 2), "req-1", b"step2")
    slot_other = channel._send_async_with_key(("req-2", MSG_FORCED, 1), "req-2", b"other")

    abort = decode_msg(encode_abort("req-1"))
    slots = channel._pop_pending_slots_for_abort("req-1")
    for slot in slots:
        slot.reply = abort
        slot.event.set()

    assert slot0.event.is_set()
    assert slot1.event.is_set()
    assert not slot_other.event.is_set()
    assert channel._pending == {("req-2", MSG_FORCED, 1): slot_other}
    assert channel._decode_forced_reply("req-1", slot0.reply) == (-1, True, False)
    assert channel._decode_forced_reply("req-1", slot1.reply) == (-1, True, False)


def test_student_channel_submit_draft_sends_without_waiting():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker")
    captured = {}

    def fake_send_async_with_key(key, req_id, payload):
        captured["key"] = key
        captured["req_id"] = req_id
        captured["payload"] = decode_msg(payload)
        return object()

    def fail_wait_slot(*args, **kwargs):
        raise AssertionError("submit_draft should not wait for teacher reply")

    channel._send_async_with_key = fake_send_async_with_key
    channel._wait_slot = fail_wait_slot

    handle = channel.submit_draft("req-1", 4, [11, 21], prefix_ids=[1, 2, 3])

    assert handle.req_id == "req-1"
    assert handle.start_step == 4
    assert handle.key == ("req-1", MSG_DRAFT_TOPK, 4)
    assert captured["key"] == ("req-1", MSG_DRAFT_TOPK, 4)
    assert captured["req_id"] == "req-1"
    assert captured["payload"] == {
        "t": MSG_STUDENT_DRAFT,
        "r": "req-1",
        "s": 4,
        "d": [11, 21],
        "x": [1, 2, 3],
    }


def test_student_channel_wait_draft_decodes_submitted_handle():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker")
    handle = DraftSubmitHandle(req_id="req-1", start_step=4, key=("req-1", MSG_DRAFT_TOPK, 4), slot=object())
    captured = {}

    def fake_wait_slot(key, slot, req_id=None):
        captured["wait_key"] = key
        captured["wait_slot"] = slot
        captured["wait_req_id"] = req_id
        return {
            "t": MSG_DRAFT_TOPK,
            "r": "req-1",
            "s": 4,
            "i": [[11, 12], [21, 22]],
            "p": [[-0.1, -0.2], [-0.3, -0.4]],
        }

    channel._wait_slot = fake_wait_slot

    result = channel.wait_draft(handle)

    assert captured["wait_key"] == ("req-1", MSG_DRAFT_TOPK, 4)
    assert captured["wait_slot"] is handle.slot
    assert captured["wait_req_id"] == "req-1"
    assert result == DraftTopKPayload(
        top_k_ids_rows=[[11, 12], [21, 22]],
        top_k_log_probs_rows=[[-0.1, -0.2], [-0.3, -0.4]],
        metrics={},
    )


def test_student_channel_exchange_draft_uses_submit_wait_wrapper():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker")
    submitted = object()
    expected = DraftTopKPayload(top_k_ids_rows=[[1]], top_k_log_probs_rows=[[-0.1]], metrics={})
    captured = {}

    def fake_submit_draft(req_id, start_step, draft_token_ids, prefix_ids=None):
        captured["submit"] = (req_id, start_step, list(draft_token_ids), list(prefix_ids or []))
        return submitted

    def fake_wait_draft(handle):
        captured["wait"] = handle
        return expected

    channel.submit_draft = fake_submit_draft
    channel.wait_draft = fake_wait_draft

    result = channel.exchange_draft("req-1", 4, [11, 21], prefix_ids=[1, 2, 3])

    assert captured["submit"] == ("req-1", 4, [11, 21], [1, 2, 3])
    assert captured["wait"] is submitted
    assert result is expected


def test_student_channel_exchange_draft_waits_on_draft_topk_route_key():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker")
    captured = {}

    def fake_send_async_with_key(key, req_id, payload):
        captured["key"] = key
        captured["req_id"] = req_id
        captured["payload"] = decode_msg(payload)
        return object()

    def fake_wait_slot(key, slot, req_id=None):
        captured["wait_key"] = key
        captured["wait_req_id"] = req_id
        return {
            "t": MSG_DRAFT_TOPK,
            "r": "req-1",
            "s": 4,
            "i": [[11, 12], [21, 22]],
            "p": [[-0.1, -0.2], [-0.3, -0.4]],
        }

    channel._send_async_with_key = fake_send_async_with_key
    channel._wait_slot = fake_wait_slot

    result = channel.exchange_draft("req-1", 4, [11, 21], prefix_ids=[1, 2, 3])

    assert captured["key"] == ("req-1", MSG_DRAFT_TOPK, 4)
    assert captured["req_id"] == "req-1"
    assert captured["payload"] == {
        "t": MSG_STUDENT_DRAFT,
        "r": "req-1",
        "s": 4,
        "d": [11, 21],
        "x": [1, 2, 3],
    }
    assert captured["wait_key"] == ("req-1", MSG_DRAFT_TOPK, 4)
    assert captured["wait_req_id"] == "req-1"
    assert result == DraftTopKPayload(
        top_k_ids_rows=[[11, 12], [21, 22]],
        top_k_log_probs_rows=[[-0.1, -0.2], [-0.3, -0.4]],
        metrics={},
    )


def test_teacher_channel_pull_student_draft_waits_on_student_draft_route_key():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="teacher-worker")
    captured = {}

    def fake_send_async_with_key(key, req_id, payload):
        captured["key"] = key
        captured["req_id"] = req_id
        captured["payload"] = decode_msg(payload)
        return object()

    def fake_wait_slot(key, slot, req_id=None):
        captured["wait_key"] = key
        captured["wait_req_id"] = req_id
        return {
            "t": MSG_STUDENT_DRAFT,
            "r": "teacher-worker",
            "q": "req-1",
            "s": 4,
            "x": [1, 2, 3],
            "d": [11, 22],
        }

    channel._send_async_with_key = fake_send_async_with_key
    channel._wait_slot = fake_wait_slot

    result = channel.pull_student_draft()

    assert captured["key"] == ("teacher-worker", MSG_STUDENT_DRAFT)
    assert captured["req_id"] == "teacher-worker"
    assert captured["payload"] == {"t": "TCH_DRAFT_PULL", "r": "teacher-worker"}
    assert captured["wait_key"] == ("teacher-worker", MSG_STUDENT_DRAFT)
    assert captured["wait_req_id"] == "teacher-worker"
    assert result == ("req-1", 4, [1, 2, 3], [11, 22], False)


def test_teacher_channel_pull_student_draft_consumes_late_unmatched_reply_before_new_pull():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="teacher-worker")
    sent = []
    late_reply = {
        "t": MSG_STUDENT_DRAFT,
        "r": "teacher-worker",
        "q": "req-prefetched",
        "s": 0,
        "x": [1],
        "d": [11],
    }

    def fake_send_async_with_key(key, req_id, payload):
        sent.append(decode_msg(payload))
        return object()

    def fail_wait_slot(key, slot, req_id=None):
        raise AssertionError("late student draft reply should be consumed before sending a new pull")

    channel._send_async_with_key = fake_send_async_with_key
    channel._wait_slot = fail_wait_slot

    assert channel._buffer_unmatched_reply(late_reply) is True

    result = channel.pull_student_draft()

    assert result == ("req-prefetched", 0, [1], [11], False)
    assert sent == []


def test_student_channel_exchange_draft_raises_on_early_unmatched_abort_before_send():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker")
    sent = []

    def fake_send(payload):
        sent.append(decode_msg(payload))

    def fail_wait_slot(key, slot, req_id=None):
        raise AssertionError("early abort should be consumed before waiting on draft top-k")

    channel._sock = type("_FakeSocket", (), {"send": staticmethod(fake_send)})()
    channel._wait_slot = fail_wait_slot

    assert channel._buffer_unmatched_reply({"t": "ABORT", "r": "req-aborted"}) is True

    with pytest.raises(TGSOPDDraftAbortedError, match="req-aborted"):
        channel.exchange_draft("req-aborted", 0, [11, 22], prefix_ids=[1, 2, 3])

    assert sent == []


def test_student_channel_wait_draft_raises_on_abort_reply():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker")
    handle = DraftSubmitHandle(req_id="req-aborted", start_step=4, key=("req-aborted", MSG_DRAFT_TOPK, 4), slot=object())

    def fake_wait_slot(key, slot, req_id=None):
        return {"t": "ABORT", "r": "req-aborted"}

    channel._wait_slot = fake_wait_slot

    with pytest.raises(TGSOPDDraftAbortedError, match="req-aborted"):
        channel.wait_draft(handle)


def test_student_channel_wait_slot_consumes_abort_buffered_after_slot_registration():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)
    channel._sock = type("_FakeSocket", (), {"send": staticmethod(lambda payload: None)})()
    key = ("req-race", MSG_DRAFT_TOPK, 0)
    slot = channel._send_async_with_key(key, "req-race", encode_student_draft("req-race", 0, [11]))

    assert channel._buffer_unmatched_reply({"t": "ABORT", "r": "req-race"}) is True

    reply = channel._wait_slot(key, slot, req_id="req-race")

    assert reply == {"t": "ABORT", "r": "req-race"}


def test_student_channel_wait_slot_polls_abort_buffered_without_event_wakeup():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=200)
    channel._sock = type("_FakeSocket", (), {"send": staticmethod(lambda payload: None)})()
    key = ("req-race", MSG_DRAFT_TOPK, 0)
    slot = channel._send_async_with_key(key, "req-race", encode_student_draft("req-race", 0, [11]))

    channel._unmatched["req-race"] = [{"t": "ABORT", "r": "req-race"}]

    reply = channel._wait_slot(key, slot, req_id="req-race")

    assert reply == {"t": "ABORT", "r": "req-race"}


def test_student_channel_wait_slot_handles_abort_racing_with_timeout_cleanup():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)
    channel._sock = type("_FakeSocket", (), {"send": staticmethod(lambda payload: None)})()
    key = ("req-race", MSG_DRAFT_TOPK, 0)
    slot = channel._send_async_with_key(key, "req-race", encode_student_draft("req-race", 0, [11]))

    def timeout_after_abort(timeout):
        slot.reply = {"t": "ABORT", "r": "req-race"}
        slot.event.set()
        return False

    slot.event.wait = timeout_after_abort

    reply = channel._wait_slot(key, slot, req_id="req-race")

    assert reply == {"t": "ABORT", "r": "req-race"}


def test_student_channel_wait_slot_consumes_abort_buffered_between_timeout_check_and_cleanup():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)
    channel._sock = type("_FakeSocket", (), {"send": staticmethod(lambda payload: None)})()
    key = ("req-race", MSG_DRAFT_TOPK, 0)
    slot = channel._send_async_with_key(key, "req-race", encode_student_draft("req-race", 0, [11]))
    original_pop_buffered_reply_for_key = channel._pop_buffered_reply_for_key
    calls = {"count": 0}

    def pop_buffered_reply_after_timeout(key_arg):
        calls["count"] += 1
        if calls["count"] == 2:
            assert channel._buffer_unmatched_reply({"t": "ABORT", "r": "req-race"}) is True
            return None
        return original_pop_buffered_reply_for_key(key_arg)

    channel._pop_buffered_reply_for_key = pop_buffered_reply_after_timeout

    reply = channel._wait_slot(key, slot, req_id="req-race")

    assert reply == {"t": "ABORT", "r": "req-race"}


def test_student_channel_buffer_unmatched_abort_wakes_matching_pending_draft_slot():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)
    channel._sock = type("_FakeSocket", (), {"send": staticmethod(lambda payload: None)})()
    key = ("req-race", MSG_DRAFT_TOPK, 0)
    slot = channel._send_async_with_key(key, "req-race", encode_student_draft("req-race", 0, [11]))

    assert channel._buffer_unmatched_reply({"t": "ABORT", "r": "req-race"}) is True

    assert slot.event.is_set()
    assert slot.reply == {"t": "ABORT", "r": "req-race"}
    assert key not in channel._pending


class _RecordingCoordinator(TGSOPDCoordinator):
    def __init__(self):
        super().__init__("tcp://127.0.0.1:1")
        self.sent = []

    def _send(self, identity: bytes, payload: bytes):
        self.sent.append((identity, decode_msg(payload)))


def test_coordinator_eos_aborts_waiting_teacher_and_acks_notifier():
    coord = _RecordingCoordinator()

    coord._handle_teacher(b"teacher", {"r": "req-1", "s": 0, "i": [11, 12], "p": [-0.1, -0.2]})
    coord._handle_eos(b"eos-notifier", {"r": "req-1"})

    assert coord.sent == [
        (b"teacher", {"t": "ABORT", "r": "req-1"}),
        (b"eos-notifier", {"t": MSG_EOS_ACK, "r": "req-1"}),
    ]
    assert coord.stats()["aborts"] == 1
    assert coord.stats()["active_requests"] == 0


def test_student_channel_notify_eos_waits_for_ack():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)
    calls = []

    def fake_send_wait_with_key(key, req_id, payload):
        calls.append((key, req_id, decode_msg(payload)))
        return {"t": MSG_EOS_ACK, "r": "req-1"}

    channel._send_wait_with_key = fake_send_wait_with_key

    channel.notify_eos_and_wait("req-1")

    assert calls == [(("req-1", MSG_EOS_ACK), "req-1", {"t": "EOS", "r": "req-1"})]


def test_student_channel_buffers_single_unmatched_eos_ack_for_later_wait():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)
    channel._sock = type("_FakeSocket", (), {"send": staticmethod(lambda payload: None)})()

    assert channel._buffer_unmatched_reply({"t": MSG_EOS_ACK, "r": "req-early"}) is True

    channel.notify_eos_and_wait("req-early")

    assert ("req-early", MSG_EOS_ACK) not in channel._unmatched


def test_student_channel_bounds_duplicate_unmatched_eos_ack_per_request():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)
    key = ("req-dup", MSG_EOS_ACK)

    assert channel._buffer_unmatched_reply({"t": MSG_EOS_ACK, "r": "req-dup"}) is True
    assert channel._buffer_unmatched_reply({"t": MSG_EOS_ACK, "r": "req-dup"}) is True
    assert channel._buffer_unmatched_reply({"t": MSG_EOS_ACK, "r": "req-dup"}) is True

    assert len(channel._unmatched[key]) == 1
    assert channel._unmatched_dropped_total == 2


def test_student_channel_unmatched_eos_ack_does_not_wake_other_request():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)
    channel._sock = type("_FakeSocket", (), {"send": staticmethod(lambda payload: None)})()
    key = ("req-other", MSG_EOS_ACK)
    slot = channel._send_async_with_key(key, "req-other", encode_eos("req-other"))

    assert channel._buffer_unmatched_reply({"t": MSG_EOS_ACK, "r": "req-early"}) is True

    with pytest.raises(TimeoutError):
        channel._wait_slot(key, slot, req_id="req-other")

    assert channel._unmatched[("req-early", MSG_EOS_ACK)] == [{"t": MSG_EOS_ACK, "r": "req-early"}]


def test_student_channel_samples_unmatched_eos_ack_logs():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="student-worker", timeout_ms=1)

    assert [channel._should_log_unmatched_reply({"t": MSG_EOS_ACK, "r": "req-1"}) for _ in range(4)] == [
        True,
        True,
        True,
        False,
    ]
    assert channel._should_log_unmatched_reply({"t": MSG_ABORT, "r": "req-1"}) is True


def test_coordinator_aborts_late_teacher_step_after_student_eos_without_reactivating_request():
    coord = _RecordingCoordinator()

    coord._handle_teacher(b"teacher", {"r": "req-1", "s": 0, "i": [11, 12], "p": [-0.1, -0.2]})
    coord._handle_eos(b"eos-notifier", {"r": "req-1"})
    coord.sent.clear()

    coord._handle_teacher(b"teacher", {"r": "req-1", "s": 1, "i": [13, 14], "p": [-0.3, -0.4]})

    assert coord.sent == [(b"teacher", {"t": "ABORT", "r": "req-1"})]
    assert coord.stats()["active_requests"] == 0
    assert "req-1" not in coord._reqs


def test_coordinator_replays_topk_for_duplicate_student_step_without_overwriting_pending():
    coord = _RecordingCoordinator()

    coord._handle_teacher(b"teacher", {"r": "req-1", "s": 0, "i": [11, 12], "p": [-0.1, -0.2]})
    coord._handle_student(b"student", {"r": "req-1", "s": 0, "l": -1})
    coord._handle_student(b"student", {"r": "req-1", "s": 0, "l": -1})

    assert coord.sent == [
        (b"student", {"t": MSG_TOP_K, "r": "req-1", "i": [11, 12], "p": [-0.1, -0.2], "s": 0}),
        (b"student", {"t": MSG_TOP_K, "r": "req-1", "i": [11, 12], "p": [-0.1, -0.2], "s": 0}),
    ]
    assert coord._reqs["req-1"].pending_student is None


def test_coordinator_matches_student_draft_then_teacher_draft():
    coord = _RecordingCoordinator()

    coord._handle_student_draft(b"student", {"r": "req-1", "s": 4, "d": [11, 22]})
    assert coord.sent == []

    coord._handle_teacher_draft(
        b"teacher",
        {
            "r": "req-1",
            "s": 4,
            "i": [[1, 11], [2, 22]],
            "p": [[-0.1, -0.2], [-0.3, -0.4]],
        },
    )

    assert coord.sent == [
        (
            b"student",
            {
                "t": MSG_DRAFT_TOPK,
                "r": "req-1",
                "s": 4,
                "i": [[1, 11], [2, 22]],
                "p": [[-0.1, -0.2], [-0.3, -0.4]],
            },
        ),
    ]


def test_coordinator_matches_teacher_draft_then_student_draft():
    coord = _RecordingCoordinator()

    coord._handle_teacher_draft(
        b"teacher",
        {
            "r": "req-1",
            "s": 4,
            "i": [[1, 11], [2, 22]],
            "p": [[-0.1, -0.2], [-0.3, -0.4]],
        },
    )
    assert coord.sent == []

    coord._handle_student_draft(b"student", {"r": "req-1", "s": 4, "d": [11, 22]})

    assert coord.sent == [
        (
            b"student",
            {
                "t": MSG_DRAFT_TOPK,
                "r": "req-1",
                "s": 4,
                "i": [[1, 11], [2, 22]],
                "p": [[-0.1, -0.2], [-0.3, -0.4]],
            },
        ),
    ]


def test_coordinator_aborts_student_draft_after_student_eos():
    coord = _RecordingCoordinator()

    coord._handle_student_draft(b"student-old", {"r": "req-1", "s": 0, "d": [1]})
    coord._handle_eos(b"student-old", {"r": "req-1"})
    coord.sent.clear()
    coord._handle_student_draft(b"student-new", {"r": "req-1", "s": 4, "d": [11, 22]})

    assert coord.sent == [(b"student-new", {"t": "ABORT", "r": "req-1"})]
    assert coord._reqs["req-1"].pending_student_drafts == {}
    assert coord._pending_draft_order == []


def test_coordinator_cleans_pending_teacher_draft_pull_on_bye():
    coord = _RecordingCoordinator()

    coord._handle_teacher_draft_pull(b"teacher", {"r": "teacher-worker"})
    assert coord.stats()["pending_teacher_draft_pulls"] == 1

    coord._dispatch(b"teacher", _packb({"t": MSG_BYE, "r": "teacher-worker"}))

    assert coord.stats()["pending_teacher_draft_pulls"] == 0
    assert "teacher-worker" not in coord._reqs


def test_coordinator_does_not_count_idle_teacher_pull_as_active_request():
    coord = _RecordingCoordinator()

    coord._handle_teacher_draft_pull(b"teacher", {"r": "teacher-worker"})

    assert coord.stats()["pending_teacher_draft_pulls"] == 1
    assert coord.stats()["active_requests"] == 0


def test_coordinator_does_not_count_student_eos_as_active_request():
    coord = _RecordingCoordinator()

    coord._handle_student_draft(b"student", {"r": "req-1", "s": 0, "d": [1]})
    coord._handle_eos(b"student", {"r": "req-1"})

    assert coord.stats()["active_requests"] == 0


def test_coordinator_ignores_late_teacher_draft_after_student_eos():
    coord = _RecordingCoordinator()

    coord._handle_student_draft(b"student", {"r": "req-1", "s": 0, "d": [1]})
    coord._handle_eos(b"student", {"r": "req-1"})
    coord.sent.clear()
    coord._handle_teacher_draft(b"teacher", {"r": "req-1", "s": 0, "i": [[1]], "p": [[-0.1]]})

    assert coord.sent == [(b"teacher", {"t": "ABORT", "r": "req-1"})]
    assert coord.stats()["active_requests"] == 0


def test_coordinator_routes_teacher_draft_pull_reply_by_worker_id():
    coord = _RecordingCoordinator()

    coord._handle_student_draft(b"student", {"r": "req-1", "s": 4, "d": [11, 22]})
    coord._handle_teacher_draft_pull(b"teacher", {"r": "teacher-worker"})

    assert coord.sent == [
        (
            b"teacher",
            {"t": MSG_STUDENT_DRAFT, "r": "teacher-worker", "q": "req-1", "s": 4, "d": [11, 22]},
        )
    ]


def test_coordinator_stats_exposes_draft_pull_pairing_state():
    coord = _RecordingCoordinator()

    coord._handle_teacher_draft_pull(b"teacher", {"r": "teacher-worker"})
    stats = coord.stats()

    assert stats["pending_teacher_draft_pulls"] == 1
    assert stats["pending_student_drafts"] == 0
    assert stats["inflight_student_drafts"] == 0
    assert stats["pending_draft_order"] == []

    coord._handle_student_draft(b"student", {"r": "req-1", "s": 4, "d": [11, 22]})
    stats = coord.stats()

    assert stats["pending_teacher_draft_pulls"] == 0
    assert stats["pending_student_drafts"] == 0
    assert stats["inflight_student_drafts"] == 1
    assert stats["pending_draft_order"] == []


def test_coordinator_clears_satisfied_teacher_draft_pull_before_next_student_draft():
    coord = _RecordingCoordinator()

    coord._handle_student_draft(b"student-1", {"r": "req-1", "s": 4, "d": [11, 22]})
    coord._handle_teacher_draft_pull(b"teacher", {"r": "teacher-worker"})
    coord.sent.clear()

    coord._handle_teacher_draft(
        b"teacher",
        {
            "r": "req-1",
            "s": 4,
            "i": [[1, 11], [2, 22]],
            "p": [[-0.1, -0.2], [-0.3, -0.4]],
        },
    )
    coord.sent.clear()

    coord._handle_student_draft(b"student-2", {"r": "req-2", "s": 0, "d": [33]})

    assert coord.sent == []


def test_coordinator_includes_prefix_ids_when_teacher_pull_consumes_pending_draft():
    coord = _RecordingCoordinator()

    coord._handle_student_draft(b"student", {"r": "req-1", "s": 4, "d": [11, 22], "x": [1, 2, 3]})
    coord._handle_teacher_draft_pull(b"teacher", {"r": "teacher-worker"})

    assert coord.sent == [
        (
            b"teacher",
            {
                "t": MSG_STUDENT_DRAFT,
                "r": "teacher-worker",
                "q": "req-1",
                "s": 4,
                "d": [11, 22],
                "x": [1, 2, 3],
            },
        )
    ]


def test_build_teacher_replay_payload_uses_prefix_and_draft_positions():
    payload = build_teacher_replay_payload(prefix_ids=[10, 11, 12], draft_token_ids=[20, 21], top_k=16)

    assert payload["input_ids"] == [10, 11, 12, 20, 21]
    assert payload["sampling_params"]["max_new_tokens"] == 1
    assert payload["sampling_params"]["temperature"] == 0.0
    assert payload["sampling_params"]["top_p"] == 1.0
    assert "return_input_top_logprobs_token_ids_only" not in payload["sampling_params"]
    assert payload["return_logprob"] is True
    assert payload["logprob_start_len"] == 2
    assert payload["top_logprobs_num"] == 16


@pytest.mark.asyncio
async def test_forced_replay_topk_uses_local_http_client(monkeypatch):
    from relax.algorithms.tgsopd import zmq_draft_teacher_verify

    captured = {}

    async def fake_post_teacher_generate(client, url, payload):
        captured["client"] = client
        captured["url"] = url
        captured["payload"] = payload
        return {
            "meta_info": {
                "input_top_logprobs": [
                    [(-0.1, 11), (-0.2, 12)],
                    [(-0.3, 21), (-0.4, 22)],
                ]
            }
        }

    monkeypatch.setattr(zmq_draft_teacher_verify, "post_teacher_generate", fake_post_teacher_generate, raising=False)

    client = object()
    topk_rows, logprob_rows, metrics = await forced_replay_topk(
        client,
        "http://teacher",
        prefix_ids=[1, 2, 3],
        draft_token_ids=[11, 21],
        top_k=2,
    )

    assert captured["client"] is client
    assert captured["url"] == "http://teacher/generate"
    assert captured["payload"]["input_ids"] == [1, 2, 3, 11, 21]
    assert topk_rows == [[11, 12], [21, 22]]
    assert logprob_rows == [[-0.1, -0.2], [-0.3, -0.4]]
    assert metrics["cached_tokens"] == 0
    assert metrics["prompt_tokens"] == 0
    assert metrics["completion_tokens"] == 0
    assert metrics["teacher_http_ms"] >= 0.0


class _TimeoutThenDraftChannel:
    def __init__(self):
        self.calls = 0
        self.worker_id = "timeout-worker"

    def pull_student_draft(self):
        self.calls += 1
        if self.calls == 1:
            raise TimeoutError("temporary empty draft queue")
        return "req-1", 4, [1, 2, 3], [11, 22], False


def test_pull_student_draft_with_retry_keeps_waiting_after_timeout():
    channel = _TimeoutThenDraftChannel()

    result = pull_student_draft_with_retry(channel, retry_sleep_s=0.0)

    assert result == ("req-1", 4, [1, 2, 3], [11, 22], False)
    assert channel.calls == 2


def test_pull_student_draft_with_retry_logs_timeout(capsys):
    channel = _TimeoutThenDraftChannel()

    result = pull_student_draft_with_retry(channel, retry_sleep_s=0.0, log_timeout=True)

    captured = capsys.readouterr()
    assert result == ("req-1", 4, [1, 2, 3], [11, 22], False)
    assert "event=pull_timeout" in captured.out
    assert "worker=timeout-worker" in captured.out


def test_resolve_two_speed_scheduler_decision_blocks_prefetch_for_red():
    decision = resolve_two_speed_scheduler_decision(
        {"risk_level": "red", "risk_reason": "low_conf_tail"},
        base_prefetch_enabled=True,
    )

    assert decision == {
        "risk_mode": "guarded",
        "prefetch_allowed": False,
        "verify_priority": "high",
        "verify_batch_deadline_ms": 0.0,
    }


def test_resolve_two_speed_scheduler_decision_allows_prefetch_for_green_when_base_enabled():
    decision = resolve_two_speed_scheduler_decision(
        {"risk_level": "green", "risk_reason": "stable_full_accept"},
        base_prefetch_enabled=True,
    )

    assert decision == {
        "risk_mode": "fast",
        "prefetch_allowed": True,
        "verify_priority": "normal",
        "verify_batch_deadline_ms": 1.0,
    }


def test_resolve_two_speed_scheduler_decision_keeps_prefetch_disabled_when_base_disabled():
    decision = resolve_two_speed_scheduler_decision(
        {"risk_level": "green", "risk_reason": "stable_full_accept"},
        base_prefetch_enabled=False,
    )

    assert decision["risk_mode"] == "fast"
    assert decision["prefetch_allowed"] is False


def test_guarded_two_speed_decision_drops_pending_or_completed_prefetch():
    stats = init_zmq_draft_stats(draft_len=4)
    decision = {
        "risk_mode": "guarded",
        "prefetch_allowed": False,
        "verify_priority": "high",
        "verify_batch_deadline_ms": 0.0,
    }

    keep = should_keep_one_step_prefetch_for_risk_decision(
        stats,
        prefetch_task_present=True,
        prefetched={"candidate_token_ids": [1, 2], "start_step": 8},
        risk_scheduler_mode="two_speed",
        risk_scheduler_decision=decision,
    )

    assert keep is False
    assert stats["pipeline_prefetch_discarded_chunks"] == 1
    assert stats["pipeline_prefetch_cancelled_chunks"] == 1
    assert stats["risk_prefetch_blocked"] == 1

def test_update_risk_scheduler_stats_counts_levels_and_caps():
    stats = init_risk_scheduler_stats(attribution_enabled=True, scheduler_mode="cap")
    risk = {"risk_level": "red", "risk_score": 3.0, "risk_reason": "recovery", "risk_cap": 28}

    update_risk_scheduler_stats(stats, risk, cap_applied=True)

    assert stats["risk_level_last"] == "red"
    assert stats["risk_reason_last"] == "recovery"
    assert stats["risk_score_last"] == pytest.approx(3.0)
    assert stats["risk_cap_last"] == 28
    assert stats["risk_cap_applied"] == 1
    assert stats["risk_red_chunks"] == 1
    assert stats["risk_yellow_chunks"] == 0
    assert stats["risk_green_chunks"] == 0


def test_update_prefetch_cap_invariant_stats_discards_over_cap_prefetch():
    stats = init_zmq_draft_stats(draft_len=4)

    keep = update_prefetch_cap_invariant_stats(
        stats,
        prefetched={"candidate_token_ids": [1, 2, 3, 4]},
        capped_next_draft_len=3,
        risk_scheduler_mode="cap",
    )

    assert keep is False
    assert stats["pipeline_prefetch_discarded_chunks"] == 1
    assert stats["risk_prefetch_cap_discarded_chunks"] == 1


def test_extract_topk_rows_from_teacher_response_uses_last_draft_positions():
    response = {
        "meta_info": {
            "input_top_logprobs": [
                None,
                [("ignored", 100)],
                [(-0.1, 11), (-0.2, 12)],
                [(-0.3, 21), (-0.4, 22)],
            ]
        }
    }

    topk_rows, logprob_rows = extract_topk_rows_from_teacher_response(response, draft_len=2, top_k=2)

    assert topk_rows == [[11, 12], [21, 22]]
    assert logprob_rows == [[-0.1, -0.2], [-0.3, -0.4]]


def test_select_sticky_worker_url_is_stable_per_request():
    workers = ["http://worker-a", "http://worker-b", "http://worker-c"]

    first = select_sticky_worker_url(workers, "req-1")
    second = select_sticky_worker_url(workers, "req-1")

    assert first == second
    assert first in workers


def test_resolve_student_draft_generate_url_defaults_to_router_generate():
    class _Args:
        sglang_router_ip = "127.0.0.1"
        sglang_router_port = 30000

    assert resolve_student_draft_generate_url(_Args()) == "http://127.0.0.1:30000/generate"


def test_student_draft_direct_worker_is_disabled_by_default():
    args = Namespace(sglang_router_ip="127.0.0.1", sglang_router_port=30000)

    assert is_student_draft_direct_worker_enabled(args) is False
    assert resolve_student_draft_generate_url(args) == "http://127.0.0.1:30000/generate"


def test_resolve_native_chunk_paired_config_defaults_do_not_force_existing_path():
    stats = init_zmq_draft_stats(draft_len=32)

    config = resolve_native_chunk_paired_config(Namespace(), stats)

    assert config["enabled"] is False
    assert config["student_session"] == "off"
    assert config["session_fallback"] == "stateless"
    assert config["reset_on_reject"] is False
    assert config["direct_worker_forced"] is False
    assert stats["native_chunk_paired_enabled"] is False
    assert stats["native_chunk_direct_worker_forced"] is False
    assert stats["native_chunk_session_fallback_chunks"] == 0
    assert stats["native_chunk_session_fallback_reasons"] == ""


def test_resolve_native_chunk_paired_config_stateful_forces_direct_worker_and_legacy_stateful():
    stats = init_zmq_draft_stats(draft_len=32)
    args = Namespace(
        tgsopd_native_chunk_paired=True,
        tgsopd_native_chunk_student_session="stateful",
        tgsopd_native_chunk_session_fallback="fail-fast",
        tgsopd_native_chunk_reset_on_reject=True,
        tgsopd_zmq_draft_direct_worker=False,
        tgsopd_zmq_draft_stateful_session=False,
    )

    config = resolve_native_chunk_paired_config(args, stats)

    assert config["enabled"] is True
    assert config["student_session"] == "stateful"
    assert config["session_fallback"] == "fail-fast"
    assert config["reset_on_reject"] is True
    assert config["direct_worker_forced"] is True
    assert args.tgsopd_zmq_draft_direct_worker is True
    assert args.tgsopd_zmq_draft_stateful_session is True
    assert stats["native_chunk_paired_enabled"] is True
    assert stats["native_chunk_student_session"] == "stateful"
    assert stats["native_chunk_session_fallback"] == "fail-fast"
    assert stats["native_chunk_reset_on_reject"] is True
    assert stats["native_chunk_direct_worker_forced"] is True


def test_resolve_native_chunk_paired_config_sglang_native_enables_native_session():
    stats = init_zmq_draft_stats(draft_len=32)
    args = Namespace(
        tgsopd_native_chunk_paired=True,
        tgsopd_native_chunk_student_session="sglang-native",
        tgsopd_native_chunk_session_fallback="stateless",
        tgsopd_native_chunk_reset_on_reject=False,
    )

    config = resolve_native_chunk_paired_config(args, stats)

    assert config["student_session"] == "sglang-native"
    assert config["requested_student_session"] == "sglang-native"
    assert args.tgsopd_zmq_draft_direct_worker is True
    assert args.tgsopd_zmq_draft_stateful_session is False
    assert args.tgsopd_native_session is True
    assert stats["native_chunk_student_session"] == "sglang-native"
    assert stats["native_chunk_effective_student_session"] == "sglang-native"
    assert stats["native_chunk_session_fallback_reasons"] == ""


def test_build_zmq_draft_verify_req_id_uses_metadata_base_with_unique_suffix():
    sample = Sample(metadata={"tgsopd_req_id": "req-base"})

    req_id = zmq_draft_verify_generate.build_zmq_draft_verify_req_id(sample)

    assert req_id.startswith("req-base:zmq-draft:")


@pytest.mark.asyncio
async def test_resolve_student_draft_generate_route_direct_worker_uses_list_workers_for_slime_router():
    calls = []

    async def fake_get(url):
        calls.append(url)
        return {"urls": ["http://worker-a:30000", "http://worker-b:30000"]}

    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        use_slime_router=True,
        tgsopd_zmq_draft_direct_worker=True,
    )
    stats = init_zmq_draft_stats(draft_len=32)

    route = await resolve_student_draft_generate_route(args, "req-1", fake_get, stats=stats)

    expected_worker = select_sticky_worker_url(["http://worker-a:30000", "http://worker-b:30000"], "req-1")
    assert calls == ["http://127.0.0.1:30000/list_workers"]
    assert route.url == f"{expected_worker}/generate"
    assert route.mode == "direct_worker"
    assert route.worker_url == expected_worker
    assert stats["student_direct_worker_discovery_attempts"] == 1
    assert stats["student_direct_worker_count"] == 2


@pytest.mark.asyncio
async def test_resolve_student_draft_generate_route_direct_worker_uses_workers_endpoint(monkeypatch):
    calls = []

    async def fake_get(url):
        calls.append(url)
        return {"workers": [{"url": "http://worker-a:30000"}, {"url": "http://worker-b:30000"}]}

    monkeypatch.setattr("sglang_router.__version__", "0.3.0")
    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        use_slime_router=False,
        tgsopd_zmq_draft_direct_worker=True,
    )
    stats = init_zmq_draft_stats(draft_len=32)

    route = await resolve_student_draft_generate_route(args, "req-2", fake_get, stats=stats)

    expected_worker = select_sticky_worker_url(["http://worker-a:30000", "http://worker-b:30000"], "req-2")
    assert calls == ["http://127.0.0.1:30000/workers"]
    assert route.url == f"{expected_worker}/generate"
    assert route.mode == "direct_worker"
    assert stats["student_direct_worker_count"] == 2


@pytest.mark.asyncio
async def test_resolve_student_draft_generate_route_falls_back_to_router_on_discovery_error():
    async def fake_get(url):
        raise RuntimeError("router unavailable")

    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        use_slime_router=True,
        tgsopd_zmq_draft_direct_worker=True,
    )
    stats = init_zmq_draft_stats(draft_len=32)

    route = await resolve_student_draft_generate_route(args, "req-1", fake_get, stats=stats)

    assert route.url == "http://127.0.0.1:30000/generate"
    assert route.mode == "router_fallback"
    assert route.fallback_reason == "RuntimeError"
    assert stats["student_direct_worker_discovery_attempts"] == 1
    assert stats["student_direct_worker_discovery_errors"] == 1


@pytest.mark.asyncio
async def test_resolve_student_draft_generate_route_falls_back_to_router_on_empty_workers():
    async def fake_get(url):
        return {"urls": []}

    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        use_slime_router=True,
        tgsopd_zmq_draft_direct_worker=True,
    )
    stats = init_zmq_draft_stats(draft_len=32)

    route = await resolve_student_draft_generate_route(args, "req-1", fake_get, stats=stats)

    assert route.url == "http://127.0.0.1:30000/generate"
    assert route.mode == "router_fallback"
    assert route.fallback_reason == "empty_workers"
    assert stats["student_direct_worker_empty_discovery"] == 1


@pytest.mark.asyncio
async def test_resolve_student_draft_generate_route_raises_on_native_chunk_discovery_error():
    async def fake_get(url):
        raise RuntimeError("router unavailable")

    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        use_slime_router=True,
        tgsopd_zmq_draft_direct_worker=True,
    )
    stats = init_zmq_draft_stats(draft_len=32)
    stats["native_chunk_paired_enabled"] = True

    with pytest.raises(RuntimeError, match="requires direct worker discovery"):
        await resolve_student_draft_generate_route(args, "req-1", fake_get, stats=stats)

    assert stats["student_direct_worker_discovery_attempts"] == 1
    assert stats["student_direct_worker_discovery_errors"] == 1
    assert stats["native_chunk_session_fallback_reasons"] == "RuntimeError"


@pytest.mark.asyncio
async def test_resolve_student_draft_generate_route_raises_on_native_chunk_empty_workers():
    async def fake_get(url):
        return {"urls": []}

    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        use_slime_router=True,
        tgsopd_zmq_draft_direct_worker=True,
    )
    stats = init_zmq_draft_stats(draft_len=32)
    stats["native_chunk_paired_enabled"] = True

    with pytest.raises(RuntimeError, match="requires at least one direct worker"):
        await resolve_student_draft_generate_route(args, "req-1", fake_get, stats=stats)

    assert stats["student_direct_worker_empty_discovery"] == 1
    assert stats["native_chunk_session_fallback_reasons"] == "empty_workers"


@pytest.mark.asyncio
async def test_post_student_draft_generate_does_not_router_fallback_for_native_chunk_direct_post_error():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(url)
        raise RuntimeError("direct worker unavailable")

    stats = init_zmq_draft_stats(draft_len=32)
    stats["native_chunk_paired_enabled"] = True

    with pytest.raises(RuntimeError, match="direct worker unavailable"):
        await zmq_draft_verify_generate.post_student_draft_generate(
            Namespace(tgsopd_step_timeout_ms=10000),
            fake_post,
            stats,
            "http://worker-a:30000/generate",
            {"input_ids": [1], "sampling_params": {}},
            None,
            "req-1",
            0,
            10000,
            fallback_url="http://router:30000/generate",
            route_mode="direct_worker",
        )

    assert calls == ["http://worker-a:30000/generate"]
    assert stats["student_direct_worker_post_errors"] == 1
    assert stats["student_direct_worker_fallback_posts"] == 0


@pytest.mark.asyncio
async def test_post_student_draft_generate_keeps_legacy_router_fallback_for_direct_post_error():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(url)
        if url == "http://router:30000/generate":
            return {"output_ids": [21], "meta_info": {}}
        raise RuntimeError("direct worker unavailable")

    stats = init_zmq_draft_stats(draft_len=32)

    result = await zmq_draft_verify_generate.post_student_draft_generate(
        Namespace(tgsopd_step_timeout_ms=10000),
        fake_post,
        stats,
        "http://worker-a:30000/generate",
        {"input_ids": [1], "sampling_params": {}},
        None,
        "req-1",
        0,
        10000,
        fallback_url="http://router:30000/generate",
        route_mode="direct_worker",
    )

    assert result == {"output_ids": [21], "meta_info": {}}
    assert calls == ["http://worker-a:30000/generate", "http://router:30000/generate"]
    assert stats["student_direct_worker_post_errors"] == 1
    assert stats["student_direct_worker_fallback_posts"] == 1


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_default_off_skips_probe_create():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {}

    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    client = await resolve_student_draft_stateful_session(Namespace(), route, "req-1", fake_post, stats)

    assert client is None
    assert calls == []
    assert stats["student_stateful_session_requested"] is False
    assert stats["student_stateful_session_enabled"] is False
    assert stats["student_stateful_session_probe_attempts"] == 0
    assert stats["student_stateful_session_create_attempts"] == 0


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_requires_direct_worker_route():
    async def fake_post(url, payload, headers=None):
        raise AssertionError("stateful resolver should not probe non-direct-worker routes")

    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(url="http://router:30000/generate", mode="router")

    client = await resolve_student_draft_stateful_session(
        Namespace(tgsopd_zmq_draft_stateful_session=True),
        route,
        "req-1",
        fake_post,
        stats,
    )

    assert client is None
    assert stats["student_stateful_session_requested"] is True
    assert stats["student_stateful_session_enabled"] is False
    assert stats["student_stateful_session_mode"] == "direct_worker_required"
    assert stats["student_stateful_session_fallback_reason"] == "direct_worker_required"


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_records_probe_unavailable():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"available": False, "mode": "phase1_disabled", "reasons": ["missing_api", "disabled"]}

    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    client = await resolve_student_draft_stateful_session(
        Namespace(tgsopd_zmq_draft_stateful_session=True),
        route,
        "req-1",
        fake_post,
        stats,
    )

    assert client is None
    assert calls == [("http://worker-a:30000/tgsopd/direct_worker/probe", {}, None)]
    assert stats["student_stateful_session_probe_attempts"] == 1
    assert stats["student_stateful_session_create_attempts"] == 0
    assert stats["student_stateful_session_mode"] == "phase1_disabled"
    assert stats["student_stateful_session_fallback_reason"] == "missing_api,disabled"


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_creates_client_after_available_probe():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/tgsopd/direct_worker/probe"):
            return {"available": True, "mode": "phase1_session", "reasons": []}
        if url.endswith("/tgsopd_session_create"):
            return {"success": True, "session_id": payload["session_id"], "mode": "phase1_session"}
        raise AssertionError(f"unexpected url {url}")

    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000/",
    )

    client = await resolve_student_draft_stateful_session(
        Namespace(tgsopd_zmq_draft_stateful_session=True),
        route,
        "req-1",
        fake_post,
        stats,
    )

    assert client == TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000",
        session_id="req-1",
        mode="phase1_session",
    )
    assert calls == [
        ("http://worker-a:30000/tgsopd/direct_worker/probe", {}, None),
        ("http://worker-a:30000/tgsopd_session_create", {"session_id": "req-1", "fallback_to_generate": True}, None),
    ]
    assert stats["student_stateful_session_enabled"] is True
    assert stats["student_stateful_session_mode"] == "phase1_session"
    assert stats["student_stateful_session_probe_attempts"] == 1
    assert stats["student_stateful_session_create_attempts"] == 1


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_records_probe_exception():
    async def fake_post(url, payload, headers=None):
        raise TimeoutError("probe timed out")

    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    client = await resolve_student_draft_stateful_session(
        Namespace(tgsopd_zmq_draft_stateful_session=True),
        route,
        "req-1",
        fake_post,
        stats,
    )

    assert client is None
    assert stats["student_stateful_session_probe_attempts"] == 1
    assert stats["student_stateful_session_probe_errors"] == 1
    assert stats["student_stateful_session_create_errors"] == 0
    assert stats["student_stateful_session_fallback_reason"] == "TimeoutError"


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_records_create_exception():
    async def fake_post(url, payload, headers=None):
        if url.endswith("/tgsopd/direct_worker/probe"):
            return {"available": True, "mode": "phase1_session", "reasons": []}
        raise RuntimeError("create failed")

    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    client = await resolve_student_draft_stateful_session(
        Namespace(tgsopd_zmq_draft_stateful_session=True),
        route,
        "req-1",
        fake_post,
        stats,
    )

    assert client is None
    assert stats["student_stateful_session_probe_attempts"] == 1
    assert stats["student_stateful_session_create_attempts"] == 1
    assert stats["student_stateful_session_create_errors"] == 1
    assert stats["student_stateful_session_fallback_reason"] == "RuntimeError"


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_uses_stateful_session_generate_without_stateless_post():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/generate"):
            raise AssertionError("stateful success path should not call stateless /generate")
        return {
            "success": True,
            "output": {
                "output_ids": [11, 12],
                "meta_info": {"output_token_logprobs": [(-0.1, 11), (-0.2, 12)]},
            },
        }

    class _Channel:
        def __init__(self):
            self.submitted = []

        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            self.submitted.append((req_id, start_step, list(draft_token_ids), list(prefix_ids)))
            return "handle-1"

    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )
    client = TgsopdStatefulSessionClient("http://worker-a:30000", "req-1", "phase1_session")
    ch = _Channel()

    result = await build_and_submit_student_draft(
        args=Namespace(tgsopd_step_timeout_ms=10000),
        post_fn=fake_post,
        ch=ch,
        stats=stats,
        student_url=route.url,
        router_student_url="http://router:30000/generate",
        student_route=route,
        student_headers={"X-SMG-Routing-Key": "req-1"},
        req_id="req-1",
        start_step=0,
        prefix_ids=[1, 2],
        current_draft_len=2,
        sampling_params={"temperature": 0.7, "top_p": 1.0, "top_k": -1},
        stateful_session=client,
    )

    assert calls == [
        (
            "http://worker-a:30000/tgsopd_session_generate",
            {
                "session_id": "req-1",
                "input_ids": [1, 2],
                "sampling_params": {"max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
                "fallback_to_generate": True,
                "return_logprob": True,
            },
            {"X-SMG-Routing-Key": "req-1"},
        )
    ]
    assert result["candidate_token_ids"] == [11, 12]
    assert result["candidate_logprobs"] == [-0.1, -0.2]
    assert result["handle"] == "handle-1"
    assert ch.submitted == [("req-1", 0, [11, 12], [1, 2])]
    assert stats["student_stateful_session_generate_chunks"] == 1
    assert stats["student_stateful_session_generate_errors"] == 0
    assert stats["student_stateful_session_fallback_chunks"] == 0


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_falls_back_to_stateless_generate_on_session_error():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/tgsopd_session_generate"):
            raise RuntimeError("session unavailable")
        if url.endswith("/generate"):
            return {"output_ids": [21], "meta_info": {"output_token_logprobs": [(-0.3, 21)]}}
        raise AssertionError(f"unexpected url {url}")

    class _Channel:
        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return "handle-2"

    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )
    client = TgsopdStatefulSessionClient("http://worker-a:30000", "req-1", "phase1_session")

    result = await build_and_submit_student_draft(
        args=Namespace(tgsopd_step_timeout_ms=10000),
        post_fn=fake_post,
        ch=_Channel(),
        stats=stats,
        student_url=route.url,
        router_student_url="http://router:30000/generate",
        student_route=route,
        student_headers=None,
        req_id="req-1",
        start_step=0,
        prefix_ids=[1, 2],
        current_draft_len=2,
        sampling_params={"temperature": 0.7, "top_p": 1.0, "top_k": -1},
        stateful_session=client,
    )

    assert [call[0] for call in calls] == [
        "http://worker-a:30000/tgsopd_session_generate",
        "http://worker-a:30000/generate",
    ]
    assert result["candidate_token_ids"] == [21]
    assert stats["student_stateful_session_generate_errors"] == 1
    assert stats["student_stateful_session_fallback_chunks"] == 1
    assert stats["student_stateful_session_fallback_reason"] == "RuntimeError"
    assert stats["student_direct_worker_post_errors"] == 0
    assert stats["student_direct_worker_fallback_posts"] == 0


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_uses_sglang_native_session_generate():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/open_session"):
            return {"success": True, "session_id": payload["session_id"]}
        if url.endswith("/generate"):
            return {"output_ids": [11, 12], "meta_info": {"id": "rid-1", "output_token_logprobs": [(-0.1, 11), (-0.2, 12)]}}
        raise AssertionError(f"unexpected url {url}")

    class _Channel:
        def __init__(self):
            self.submitted = []

        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            self.submitted.append((req_id, start_step, list(draft_token_ids), list(prefix_ids)))
            return "handle-native"

    stats = init_zmq_draft_stats(draft_len=32)
    args = Namespace(
        tgsopd_step_timeout_ms=10000,
        tgsopd_native_chunk_paired=True,
        tgsopd_native_chunk_student_session="sglang-native",
        tgsopd_native_chunk_session_fallback="stateless",
    )
    resolve_native_chunk_paired_config(args, stats)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )
    ch = _Channel()

    result = await build_and_submit_student_draft(
        args=args,
        post_fn=fake_post,
        ch=ch,
        stats=stats,
        student_url=route.url,
        router_student_url="http://router:30000/generate",
        student_route=route,
        student_headers={"X-SMG-Routing-Key": "req-1"},
        req_id="req-1",
        start_step=0,
        prefix_ids=[1, 2],
        current_draft_len=2,
        sampling_params={"temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert calls[0] == ("http://worker-a:30000/open_session", {"session_id": "req-1", "capacity_of_str_len": 8192}, None)
    assert calls[1][0] == "http://worker-a:30000/generate"
    payload = calls[1][1]
    assert payload["session_params"] == {"id": "req-1", "replace": False}
    assert payload["input_ids"] == [1, 2]
    assert payload["return_logprob"] is True
    assert result["candidate_token_ids"] == [11, 12]
    assert result["candidate_logprobs"] == [-0.1, -0.2]
    assert result["handle"] == "handle-native"
    assert ch.submitted == [("req-1", 0, [11, 12], [1, 2])]
    assert stats["student_native_session_last_rid"] == "rid-1"
    assert stats["student_native_session_opened"] is True
    assert stats["student_stateful_session_generate_chunks"] == 1


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_appends_sglang_native_session_rid():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/generate"):
            return [{"output_ids": [21], "meta_info": {"id": "rid-2", "output_token_logprobs": [(-0.3, 21)]}}]
        raise AssertionError(f"unexpected url {url}")

    class _Channel:
        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return "handle-native-append"

    stats = init_zmq_draft_stats(draft_len=32)
    stats["student_native_session_last_rid"] = "rid-prev"
    stats["student_native_session_opened"] = True
    args = Namespace(
        tgsopd_step_timeout_ms=10000,
        tgsopd_native_chunk_paired=True,
        tgsopd_native_chunk_student_session="sglang-native",
        tgsopd_native_chunk_session_fallback="stateless",
    )
    resolve_native_chunk_paired_config(args, stats)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    result = await build_and_submit_student_draft(
        args=args,
        post_fn=fake_post,
        ch=_Channel(),
        stats=stats,
        student_url=route.url,
        router_student_url="http://router:30000/generate",
        student_route=route,
        student_headers=None,
        req_id="req-1",
        start_step=2,
        prefix_ids=[1, 2, 11, 12],
        current_draft_len=1,
        sampling_params={"temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert [call[0] for call in calls] == ["http://worker-a:30000/generate"]
    payload = calls[0][1]
    assert payload["session_params"] == {"id": "req-1", "replace": False, "rid": "rid-prev"}
    assert payload["input_ids"] == [[]]
    assert result["candidate_token_ids"] == [21]
    assert stats["student_native_session_last_rid"] == "rid-2"


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_falls_back_to_stateless_on_sglang_native_error():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/open_session"):
            return {"success": True, "session_id": payload["session_id"]}
        if url.endswith("/close_session"):
            return {"success": True}
        if url.endswith("/generate") and "session_params" in payload:
            raise RuntimeError("native unavailable")
        if url.endswith("/generate"):
            return {"output_ids": [31], "meta_info": {"output_token_logprobs": [(-0.4, 31)]}}
        raise AssertionError(f"unexpected url {url}")

    class _Channel:
        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return "handle-native-fallback"

    stats = init_zmq_draft_stats(draft_len=32)
    args = Namespace(
        tgsopd_step_timeout_ms=10000,
        tgsopd_native_chunk_paired=True,
        tgsopd_native_chunk_student_session="sglang-native",
        tgsopd_native_chunk_session_fallback="stateless",
    )
    resolve_native_chunk_paired_config(args, stats)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    result = await build_and_submit_student_draft(
        args=args,
        post_fn=fake_post,
        ch=_Channel(),
        stats=stats,
        student_url=route.url,
        router_student_url="http://router:30000/generate",
        student_route=route,
        student_headers=None,
        req_id="req-1",
        start_step=0,
        prefix_ids=[1, 2],
        current_draft_len=1,
        sampling_params={"temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert [call[0] for call in calls] == [
        "http://worker-a:30000/open_session",
        "http://worker-a:30000/generate",
        "http://worker-a:30000/close_session",
        "http://worker-a:30000/generate",
    ]
    assert "session_params" not in calls[-1][1]
    assert result["candidate_token_ids"] == [31]
    assert stats["student_stateful_session_generate_errors"] == 1
    assert stats["student_stateful_session_fallback_chunks"] == 1
    assert stats["student_stateful_session_fallback_reason"] == "RuntimeError"
    assert stats["native_chunk_session_fallback_reasons"] == "RuntimeError"
    assert "student_native_session_last_rid" not in stats
    assert "student_native_session_opened" not in stats


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_raises_on_fail_fast_sglang_native_error():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/open_session"):
            return {"success": True, "session_id": payload["session_id"]}
        if url.endswith("/close_session"):
            return {"success": True}
        if url.endswith("/generate"):
            raise RuntimeError("native unavailable")
        raise AssertionError(f"unexpected url {url}")

    class _Channel:
        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return "handle-native-fail-fast"

    stats = init_zmq_draft_stats(draft_len=32)
    args = Namespace(
        tgsopd_step_timeout_ms=10000,
        tgsopd_native_chunk_paired=True,
        tgsopd_native_chunk_student_session="sglang-native",
        tgsopd_native_chunk_session_fallback="fail-fast",
    )
    resolve_native_chunk_paired_config(args, stats)
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    with pytest.raises(RuntimeError, match="native unavailable"):
        await build_and_submit_student_draft(
            args=args,
            post_fn=fake_post,
            ch=_Channel(),
            stats=stats,
            student_url=route.url,
            router_student_url="http://router:30000/generate",
            student_route=route,
            student_headers=None,
            req_id="req-1",
            start_step=0,
            prefix_ids=[1, 2],
            current_draft_len=1,
            sampling_params={"temperature": 0.7, "top_p": 1.0, "top_k": -1},
        )

    assert [call[0] for call in calls] == [
        "http://worker-a:30000/open_session",
        "http://worker-a:30000/generate",
        "http://worker-a:30000/close_session",
    ]
    assert stats["student_stateful_session_generate_errors"] == 1
    assert stats["student_stateful_session_fallback_chunks"] == 1


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_preserves_probe_unavailable_reason_on_fail_fast():
    async def fake_post(url, payload, headers=None):
        return {"available": False, "mode": "phase1_disabled", "reasons": ["missing_api", "disabled"]}

    stats = init_zmq_draft_stats(draft_len=32)
    resolve_native_chunk_paired_config(
        Namespace(
            tgsopd_native_chunk_paired=True,
            tgsopd_native_chunk_student_session="stateful",
            tgsopd_native_chunk_session_fallback="fail-fast",
        ),
        stats,
    )
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    with pytest.raises(RuntimeError, match="missing_api,disabled"):
        await resolve_student_draft_stateful_session(
            Namespace(tgsopd_zmq_draft_stateful_session=True),
            route,
            "req-1",
            fake_post,
            stats,
        )

    assert stats["student_stateful_session_probe_errors"] == 1
    assert stats["student_stateful_session_fallback_reason"] == "missing_api,disabled"
    assert stats["native_chunk_session_fallback_reasons"] == "missing_api,disabled"


@pytest.mark.asyncio
async def test_resolve_student_draft_stateful_session_raises_on_native_chunk_fail_fast_create_error():
    async def fake_post(url, payload, headers=None):
        if url.endswith("/tgsopd/direct_worker/probe"):
            return {"available": True, "mode": "phase1_session", "reasons": []}
        raise RuntimeError("create failed")

    stats = init_zmq_draft_stats(draft_len=32)
    resolve_native_chunk_paired_config(
        Namespace(
            tgsopd_native_chunk_paired=True,
            tgsopd_native_chunk_student_session="stateful",
            tgsopd_native_chunk_session_fallback="fail-fast",
        ),
        stats,
    )
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )

    with pytest.raises(RuntimeError, match="create failed"):
        await resolve_student_draft_stateful_session(
            Namespace(tgsopd_zmq_draft_stateful_session=True),
            route,
            "req-1",
            fake_post,
            stats,
        )

    assert stats["student_stateful_session_create_errors"] == 1
    assert stats["student_stateful_session_fallback_reason"] == "RuntimeError"


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_raises_on_native_chunk_fail_fast_session_generate_error():
    async def fake_post(url, payload, headers=None):
        if url.endswith("/tgsopd_session_generate"):
            raise RuntimeError("session unavailable")
        raise AssertionError("fail-fast should not fall back to stateless /generate")

    class _Channel:
        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return "handle-2"

    stats = init_zmq_draft_stats(draft_len=32)
    resolve_native_chunk_paired_config(
        Namespace(
            tgsopd_native_chunk_paired=True,
            tgsopd_native_chunk_student_session="stateful",
            tgsopd_native_chunk_session_fallback="fail-fast",
        ),
        stats,
    )
    route = StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
    )
    client = TgsopdStatefulSessionClient("http://worker-a:30000", "req-1", "phase1_session")

    with pytest.raises(RuntimeError, match="session unavailable"):
        await build_and_submit_student_draft(
            args=Namespace(tgsopd_step_timeout_ms=10000),
            post_fn=fake_post,
            ch=_Channel(),
            stats=stats,
            student_url=route.url,
            router_student_url="http://router:30000/generate",
            student_route=route,
            student_headers=None,
            req_id="req-1",
            start_step=0,
            prefix_ids=[1, 2],
            current_draft_len=2,
            sampling_params={"temperature": 0.7, "top_p": 1.0, "top_k": -1},
            stateful_session=client,
        )

    assert stats["student_stateful_session_generate_errors"] == 1
    assert stats["student_stateful_session_fallback_chunks"] == 1
    assert stats["student_stateful_session_fallback_reason"] == "RuntimeError"


@pytest.mark.asyncio
async def test_reset_student_session_after_reject_respects_disabled_flag(monkeypatch):
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"success": True}

    stats = init_zmq_draft_stats(draft_len=32)
    stats["native_chunk_reset_on_reject"] = False
    client = TgsopdStatefulSessionClient("http://worker-a:30000", "req-1", "phase1_session")

    await reset_student_session_after_reject(
        args=Namespace(),
        post_fn=fake_post,
        stats=stats,
        req_id="req-1",
        student_url="http://worker-a:30000/generate",
        stateful_session=client,
    )

    assert calls == []
    assert stats["student_stateful_session_reset_attempts"] == 0


@pytest.mark.asyncio
async def test_reset_student_session_after_reject_resets_stateful_session_when_enabled():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"success": True}

    stats = init_zmq_draft_stats(draft_len=32)
    stats["native_chunk_reset_on_reject"] = True
    client = TgsopdStatefulSessionClient("http://worker-a:30000", "req-1", "phase1_session")

    await reset_student_session_after_reject(
        args=Namespace(),
        post_fn=fake_post,
        stats=stats,
        req_id="req-1",
        student_url="http://worker-a:30000/generate",
        stateful_session=client,
    )

    assert calls == [("http://worker-a:30000/tgsopd_session_reset", {"session_id": "req-1"}, None)]
    assert stats["student_stateful_session_reset_attempts"] == 1
    assert stats["student_stateful_session_reset_errors"] == 0


@pytest.mark.asyncio
async def test_reset_student_session_after_reject_records_stateless_fallback_on_reset_failure():
    async def fake_post(url, payload, headers=None):
        return {"success": False}

    stats = init_zmq_draft_stats(draft_len=32)
    resolve_native_chunk_paired_config(
        Namespace(
            tgsopd_native_chunk_paired=True,
            tgsopd_native_chunk_student_session="stateful",
            tgsopd_native_chunk_session_fallback="stateless",
            tgsopd_native_chunk_reset_on_reject=True,
        ),
        stats,
    )
    client = TgsopdStatefulSessionClient("http://worker-a:30000", "req-1", "phase1_session")

    await reset_student_session_after_reject(
        args=Namespace(),
        post_fn=fake_post,
        stats=stats,
        req_id="req-1",
        student_url="http://worker-a:30000/generate",
        stateful_session=client,
    )

    assert stats["student_stateful_session_reset_attempts"] == 1
    assert stats["student_stateful_session_reset_errors"] == 1
    assert stats["student_stateful_session_fallback_reason"] == "reset_failed"
    assert stats["native_chunk_session_fallback_reasons"] == "reset_failed"


@pytest.mark.asyncio
async def test_reset_student_session_after_reject_raises_on_fail_fast_reset_failure():
    async def fake_post(url, payload, headers=None):
        return {"success": False}

    stats = init_zmq_draft_stats(draft_len=32)
    resolve_native_chunk_paired_config(
        Namespace(
            tgsopd_native_chunk_paired=True,
            tgsopd_native_chunk_student_session="stateful",
            tgsopd_native_chunk_session_fallback="fail-fast",
            tgsopd_native_chunk_reset_on_reject=True,
        ),
        stats,
    )
    client = TgsopdStatefulSessionClient("http://worker-a:30000", "req-1", "phase1_session")

    with pytest.raises(RuntimeError, match="stateful session reset failed"):
        await reset_student_session_after_reject(
            args=Namespace(),
            post_fn=fake_post,
            stats=stats,
            req_id="req-1",
            student_url="http://worker-a:30000/generate",
            stateful_session=client,
        )

    assert stats["student_stateful_session_reset_attempts"] == 1
    assert stats["student_stateful_session_reset_errors"] == 2
    assert stats["student_stateful_session_fallback_reason"] == "RuntimeError"


@pytest.mark.asyncio
async def test_reset_student_session_after_reject_closes_native_session_for_recreate(monkeypatch):
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"success": True}

    monkeypatch.setenv("TGSOPD_NATIVE_SESSION", "1")
    stats = init_zmq_draft_stats(draft_len=32)
    stats["native_chunk_reset_on_reject"] = True
    stats["student_native_session_last_rid"] = "req-1:chunk-0"
    stats["student_native_session_opened"] = True

    await reset_student_session_after_reject(
        args=Namespace(tgsopd_native_chunk_paired=True, tgsopd_native_chunk_student_session="sglang-native"),
        post_fn=fake_post,
        stats=stats,
        req_id="req-1",
        student_url="http://worker-a:30000/generate",
        stateful_session=None,
    )

    assert calls == [("http://worker-a:30000/close_session", {"session_id": "req-1"}, None)]
    assert stats["student_stateful_session_reset_attempts"] == 1
    assert "student_native_session_last_rid" not in stats
    assert "student_native_session_opened" not in stats


def test_build_student_draft_headers_uses_session_id_for_consistent_hashing():
    args = Namespace(sglang_router_policy="consistent_hashing")
    sample = Sample(session_id="session-a")

    assert build_student_draft_headers(args, sample, "req-1") == {"X-SMG-Routing-Key": "session-a"}


def test_build_student_draft_headers_falls_back_to_req_id_for_consistent_hashing():
    args = Namespace(sglang_router_policy="consistent_hashing")
    sample = Sample()

    assert build_student_draft_headers(args, sample, "req-1") == {"X-SMG-Routing-Key": "req-1"}


def test_build_student_draft_headers_disabled_for_other_router_policies():
    args = Namespace(sglang_router_policy="round_robin")
    sample = Sample(session_id="session-a")

    assert build_student_draft_headers(args, sample, "req-1") is None


def test_compute_accept_prefix_len_accepts_full_draft():
    assert compute_accept_prefix_len([11, 22], [[11, 12], [22, 23]]) == 2


def test_maybe_log_student_recovery_diagnostic_reports_recovery_source(monkeypatch):
    stats = init_zmq_draft_stats(draft_len=12)
    messages = []
    monkeypatch.setenv("TGSOPD_ZMQ_DRAFT_TOPK_RANK_DEBUG", "1")
    monkeypatch.setenv("TGSOPD_ZMQ_DRAFT_TOPK_RANK_DEBUG_LIMIT", "1")
    monkeypatch.setattr(
        zmq_draft_verify_generate.logger,
        "info",
        lambda message, *args: messages.append(message % args if args else message),
    )

    maybe_log_student_recovery_diagnostic(
        stats,
        req_id="req-1",
        start_step=32,
        accept_len=7,
        recovery_topk=[2055, 99],
        recovery_token=2055,
        recovery_source="student_constrained_sample",
    )

    assert len(messages) == 1
    message = messages[0]
    assert "[TGSOPD][zmq-draft-recovery]" in message
    assert "req=req-1" in message
    assert "mismatch_offset=7" in message
    assert "mismatch_global_step=39" in message
    assert "recovery_source=student_constrained_sample" in message
    assert "recovery_token=2055" in message
    assert "recovery_rank=0" in message
    assert "recovery_topk=[2055, 99]" in message
    assert stats["teacher_topk_rank_debug_logged"] == 1


def test_select_recovery_token_falls_back_to_teacher_top1_only_when_student_recovery_is_unavailable():
    assert select_recovery_token([99, 12, 13], eos_token_id=151643) == 99


def test_select_recovery_token_falls_back_to_eos_for_empty_teacher_topk():
    assert select_recovery_token([], eos_token_id=151643) == 151643


def test_build_student_recovery_payload_masks_to_teacher_topk_for_student_sampling():
    payload = build_student_recovery_payload(
        prefix_ids=[1, 2, 3],
        sampling_params={"temperature": 0.7, "top_p": 0.95, "top_k": 20},
        req_id="req-1",
        recovery_topk=[99, 12, 13],
        eos_token_id=151643,
    )

    assert payload["input_ids"] == [1, 2, 3]
    assert payload["sampling_params"]["max_new_tokens"] == 1
    assert payload["sampling_params"]["top_k"] == -1
    assert payload["sampling_params"]["temperature"] == 0.7
    assert payload["sampling_params"]["top_p"] == 0.95
    assert payload["sampling_params"]["custom_params"]["tgsopd_req_id"] == "req-1"
    assert payload["sampling_params"]["custom_params"]["tgsopd_allowed_token_ids"] == [99, 12, 13]
    assert payload["sampling_params"]["custom_params"]["eos_token_id"] == 151643
    assert payload["return_logprob"] is True
    assert isinstance(payload["custom_logit_processor"], str)
    assert len(payload["custom_logit_processor"]) > 0
    assert "rid" in payload


def test_extract_single_output_token_returns_student_sampled_recovery_token_and_logprob():
    response = {"output_ids": [12], "meta_info": {"output_token_logprobs": [[-0.25, 12]]}}

    token_id, logprob = extract_single_output_token(response)

    assert token_id == 12
    assert logprob == pytest.approx(-0.25)


def test_record_zmq_draft_chunk_tracks_acceptance_and_recovery():
    stats = init_zmq_draft_stats(draft_len=12)

    record_zmq_draft_chunk(stats, drafted=12, accepted=5, recovered=True)
    record_zmq_draft_chunk(stats, drafted=4, accepted=4, recovered=False)

    assert stats["draft_len"] == 12
    assert stats["chunks"] == 2
    assert stats["drafted_tokens"] == 16
    assert stats["accepted_tokens"] == 9
    assert stats["recovery_tokens"] == 1
    assert stats["full_accept_chunks"] == 1
    assert stats["acceptance_ratio"] == 9 / 16
    assert stats["avg_accept_len"] == 4.5


def test_record_zmq_draft_chunk_counts_effective_eos_acceptance():
    stats = init_zmq_draft_stats(draft_len=12)

    record_zmq_draft_chunk(stats, drafted=4, accepted=4, recovered=False, effective_accepted=2, eos_after_accept=True)

    assert stats["chunks"] == 1
    assert stats["drafted_tokens"] == 4
    assert stats["accepted_tokens"] == 2
    assert stats["rejected_tokens"] == 2
    assert stats["full_accept_chunks"] == 0
    assert stats["acceptance_ratio"] == pytest.approx(0.5)
    assert stats["avg_accept_len"] == pytest.approx(2.0)
    assert stats["pipeline_eos_after_accept_chunks"] == 1


def test_finalize_zmq_draft_stats_recomputes_acceptance_ratios_after_late_draft_updates():
    stats = init_zmq_draft_stats(draft_len=12)
    record_zmq_draft_chunk(stats, drafted=8, accepted=8, recovered=False)
    stats["outer_student_http_calls"] += 1
    stats["drafted_tokens"] += 4
    stats["rejected_tokens"] += 4

    finalize_zmq_draft_stats(stats)

    assert stats["acceptance_ratio"] == pytest.approx(8 / 12)
    assert stats["rejected_ratio"] == pytest.approx(4 / 12)
    assert stats["avg_accept_len"] == pytest.approx(8.0)
    assert stats["avg_draft_len"] == pytest.approx(8.0)
    assert stats["accepted_tokens_per_student_http_call"] == pytest.approx(4.0)


def test_finalize_zmq_draft_stats_derives_native_chunk_session_aliases():
    stats = init_zmq_draft_stats(draft_len=12)
    stats["student_stateful_session_enabled"] = True
    stats["student_stateful_session_generate_chunks"] = 3
    stats["student_stateful_session_reset_attempts"] = 2
    stats["student_stateful_session_fallback_chunks"] = 1
    stats["student_stateful_session_fallback_reason"] = "RuntimeError"

    record_zmq_draft_chunk(stats, drafted=12, accepted=5, recovered=True)
    record_zmq_draft_chunk(stats, drafted=4, accepted=4, recovered=False)
    finalize_zmq_draft_stats(stats)

    assert stats["student_session_enabled"] is True
    assert stats["student_session_generate_chunks"] == 3
    assert stats["student_session_reset_chunks"] == 2
    assert stats["student_session_fallback_chunks"] == 1
    assert stats["student_session_fallback_reasons"] == "RuntimeError"
    assert stats["native_chunk_session_fallback_chunks"] == 1
    assert stats["native_chunk_session_fallback_reasons"] == "RuntimeError"
    assert stats["accepted_tokens_per_teacher_call"] == pytest.approx(4.5)


def test_finalize_zmq_draft_stats_prefers_teacher_replay_chunks_for_teacher_call_average():
    stats = init_zmq_draft_stats(draft_len=12)
    stats["accepted_tokens"] = 12
    stats["chunks"] = 4
    stats["teacher_replay_chunks"] = 3

    finalize_zmq_draft_stats(stats)

    assert stats["accepted_tokens_per_teacher_call"] == pytest.approx(4.0)


def test_finalize_zmq_draft_stats_keeps_teacher_call_average_zero_without_calls():
    stats = init_zmq_draft_stats(draft_len=12)
    stats["accepted_tokens"] = 12

    finalize_zmq_draft_stats(stats)

    assert stats["accepted_tokens_per_teacher_call"] == 0.0


def test_finalize_zmq_draft_stats_merges_fallback_reasons_alias_list():
    stats = init_zmq_draft_stats(draft_len=12)
    stats["student_session_fallback_reasons"] = ["TimeoutError", "RuntimeError"]
    stats["student_stateful_session_fallback_reason"] = "RuntimeError"

    finalize_zmq_draft_stats(stats)

    assert stats["student_session_fallback_reasons"] == "RuntimeError,TimeoutError"


def test_init_zmq_draft_stats_includes_native_chunk_session_aliases():
    stats = init_zmq_draft_stats(draft_len=12)

    assert stats["student_session_enabled"] is False
    assert stats["student_session_generate_chunks"] == 0
    assert stats["student_session_reset_chunks"] == 0
    assert stats["student_session_fallback_chunks"] == 0
    assert stats["student_session_fallback_reasons"] == ""
    assert stats["native_chunk_paired_enabled"] is False
    assert stats["native_chunk_student_session"] == "off"
    assert stats["native_chunk_session_fallback"] == "stateless"
    assert stats["native_chunk_reset_on_reject"] is False
    assert stats["native_chunk_direct_worker_forced"] is False
    assert stats["native_chunk_session_fallback_chunks"] == 0
    assert stats["native_chunk_session_fallback_reasons"] == ""
    assert stats["accepted_tokens_per_teacher_call"] == 0.0


def test_init_zmq_draft_stats_includes_pipeline_overlap_metrics():
    stats = init_zmq_draft_stats(draft_len=12)

    assert stats["pipeline_potential_overlap_ms_sum"] == 0.0
    assert stats["pipeline_potential_overlap_ms_max"] == 0.0
    assert stats["pipeline_teacher_wait_ms_sum"] == 0.0
    assert stats["pipeline_teacher_wait_ms_max"] == 0.0
    assert stats["pipeline_student_draft_ms_per_chunk"] == 0.0
    assert stats["pipeline_full_accept_prefetch_eligible_chunks"] == 0
    assert stats["pipeline_non_full_accept_chunks"] == 0
    assert stats["pipeline_eos_after_accept_chunks"] == 0
    assert stats["pipeline_overlap_opportunity_ratio"] == 0.0


def test_record_zmq_draft_latency_tracks_pipeline_overlap_metrics():
    stats = init_zmq_draft_stats(draft_len=12)

    record_zmq_draft_latency(stats, student_draft_ms=15.0, student_http_ms=10.0, teacher_replay_ms=4.0)
    record_zmq_draft_latency(stats, student_draft_ms=9.0, student_http_ms=3.0, teacher_replay_ms=8.0)
    finalize_zmq_draft_stats(stats)

    assert stats["pipeline_potential_overlap_ms_sum"] == pytest.approx(7.0)
    assert stats["pipeline_potential_overlap_ms_max"] == pytest.approx(4.0)
    assert stats["pipeline_teacher_wait_ms_sum"] == pytest.approx(12.0)
    assert stats["pipeline_teacher_wait_ms_max"] == pytest.approx(8.0)
    assert stats["pipeline_overlap_opportunity_ratio"] == pytest.approx(7.0 / 36.0)


def test_record_zmq_draft_chunk_tracks_prefetch_eligible_full_accept_chunks():
    stats = init_zmq_draft_stats(draft_len=12)

    record_zmq_draft_chunk(
        stats,
        drafted=12,
        accepted=12,
        recovered=False,
        eos_after_accept=False,
        has_remaining_after_accept=True,
    )

    assert stats["pipeline_full_accept_prefetch_eligible_chunks"] == 1
    assert stats["pipeline_non_full_accept_chunks"] == 0
    assert stats["pipeline_eos_after_accept_chunks"] == 0


def test_record_zmq_draft_chunk_tracks_non_full_accept_chunks():
    stats = init_zmq_draft_stats(draft_len=12)

    record_zmq_draft_chunk(stats, drafted=12, accepted=5, recovered=True)

    assert stats["pipeline_full_accept_prefetch_eligible_chunks"] == 0
    assert stats["pipeline_non_full_accept_chunks"] == 1
    assert stats["pipeline_eos_after_accept_chunks"] == 0


def test_record_zmq_draft_chunk_tracks_eos_after_accept_chunks():
    stats = init_zmq_draft_stats(draft_len=12)

    record_zmq_draft_chunk(
        stats,
        drafted=12,
        accepted=12,
        recovered=False,
        eos_after_accept=True,
        has_remaining_after_accept=False,
    )

    assert stats["pipeline_full_accept_prefetch_eligible_chunks"] == 0
    assert stats["pipeline_non_full_accept_chunks"] == 0
    assert stats["pipeline_eos_after_accept_chunks"] == 1


def test_record_zmq_draft_latency_tracks_phase_sums_and_cache_metrics():
    stats = init_zmq_draft_stats(draft_len=8)

    record_zmq_draft_latency(
        stats,
        student_draft_ms=11.5,
        student_http_ms=8.0,
        student_parse_ms=2.0,
        student_logprob_parse_ms=1.5,
        teacher_replay_ms=22.0,
        recovery_ms=3.25,
        cache_metrics={
            "cached_tokens": 7,
            "prompt_tokens": 10,
            "completion_tokens": 1,
            "teacher_ids_only_requested": True,
            "teacher_ids_only_field_present": True,
            "teacher_ids_only_missed": False,
            "teacher_ids_only_field_name": "input_top_logprobs_token_ids",
            "teacher_fallback_input_top_logprobs_present": False,
            "teacher_input_top_rows": 33,
            "teacher_input_top_last_row_len": 16,
            "teacher_output_top_logprobs_present": True,
        },
    )
    record_zmq_draft_latency(
        stats,
        student_draft_ms=1.5,
        student_http_ms=1.0,
        student_parse_ms=0.25,
        student_logprob_parse_ms=0.25,
        teacher_replay_ms=2.0,
    )

    assert stats["student_draft_ms_sum"] == 13.0
    assert stats["student_draft_ms_max"] == 11.5
    assert stats["student_http_ms_sum"] == 9.0
    assert stats["student_http_ms_max"] == 8.0
    assert stats["student_parse_ms_sum"] == 2.25
    assert stats["student_parse_ms_max"] == 2.0
    assert stats["student_logprob_parse_ms_sum"] == 1.75
    assert stats["student_logprob_parse_ms_max"] == 1.5
    assert stats["teacher_replay_ms_sum"] == 24.0
    assert stats["teacher_replay_ms_max"] == 22.0
    assert stats["recovery_ms_sum"] == 3.25
    assert stats["recovery_ms_max"] == 3.25
    assert stats["teacher_replay_chunks"] == 2
    assert stats["teacher_cached_tokens"] == 7
    assert stats["teacher_prompt_tokens"] == 10
    assert stats["teacher_completion_tokens"] == 1
    assert stats["teacher_metrics_chunks"] == 1
    assert stats["teacher_ids_only_requested_chunks"] == 1
    assert stats["teacher_ids_only_field_present_chunks"] == 1
    assert stats["teacher_ids_only_missed_chunks"] == 0
    assert stats["teacher_ids_only_field_name"] == "input_top_logprobs_token_ids"
    assert stats["teacher_fallback_input_top_logprobs_present_chunks"] == 0
    assert stats["teacher_input_top_rows_sum"] == 33
    assert stats["teacher_input_top_last_row_len_max"] == 16
    assert stats["teacher_output_top_logprobs_present_chunks"] == 1


def test_extract_sglang_cache_metrics_accepts_common_meta_keys():
    meta = {
        "cached_tokens": 12,
        "prompt_tokens": 20,
        "completion_tokens": 1,
    }

    assert extract_sglang_cache_metrics(meta) == {
        "cached_tokens": 12,
        "prompt_tokens": 20,
        "completion_tokens": 1,
    }


def test_build_student_draft_rid_is_stable_and_chunk_unique():
    assert build_student_draft_rid("req-1", 0) == "req-1:draft:0"
    assert build_student_draft_rid("req-1", 32) == "req-1:draft:32"
    assert build_student_draft_rid("req-1", 0) != build_student_draft_rid("req-1", 32)


def test_build_student_draft_payload_preserves_outer_http_generate_contract():
    payload = build_student_draft_payload(
        prefix_ids=[1, 2, 3],
        current_draft_len=32,
        sampling_params={"temperature": 0.7, "top_p": 0.95, "top_k": 20},
    )

    assert payload == {
        "input_ids": [1, 2, 3],
        "sampling_params": {
            "max_new_tokens": 32,
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
        },
        "return_logprob": True,
    }


def test_build_student_draft_payload_includes_optional_rid_without_changing_sampling_contract():
    payload = build_student_draft_payload(
        prefix_ids=[1, 2, 3],
        current_draft_len=32,
        sampling_params={"temperature": 0.7, "top_p": 0.95, "top_k": 20},
        rid="req-1:draft:0",
    )

    assert payload == {
        "input_ids": [1, 2, 3],
        "sampling_params": {
            "max_new_tokens": 32,
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
        },
        "return_logprob": True,
        "rid": "req-1:draft:0",
    }


def test_build_student_draft_payload_can_disable_logprob_for_speed_ablation():
    payload = build_student_draft_payload(
        prefix_ids=[1, 2, 3],
        current_draft_len=16,
        sampling_params={},
        return_logprob=False,
    )

    assert payload["return_logprob"] is False


def test_extract_candidate_logprobs_accepts_tuple_dict_and_missing_entries():
    meta_info = {
        "output_token_logprobs": [
            (-0.1, 11),
            {"logprob": -0.2},
            None,
        ]
    }

    assert extract_candidate_logprobs(meta_info, candidate_count=4) == [-0.1, -0.2, 0.0, 0.0]


def test_update_risk_attribution_stats_records_last_confidence_values():
    stats = init_risk_scheduler_stats(attribution_enabled=True, scheduler_mode="off")
    summary = summarize_student_confidence([-0.2, -6.0, -0.5], low_conf_threshold=-5.0, tail_tokens=2)

    update_risk_attribution_stats(stats, summary)

    assert stats["risk_attribution_enabled"] is True
    assert stats["risk_scheduler_mode"] == "off"
    assert stats["risk_confidence_chunks"] == 1
    assert stats["risk_confidence_min_last"] == pytest.approx(-6.0)
    assert stats["risk_confidence_tail_min_last"] == pytest.approx(-6.0)
    assert stats["risk_low_conf_count_last"] == 1
    assert stats["risk_tail_low_conf_count_last"] == 1
    assert stats["risk_first_low_conf_pos_last"] == 1


def test_summarize_student_confidence_tracks_tail_and_low_confidence():
    summary = summarize_student_confidence(
        [-0.2, -0.5, -6.0, -1.0, -7.0],
        low_conf_threshold=-5.0,
        tail_tokens=3,
    )

    assert summary["has_confidence"] is True
    assert summary["confidence_min"] == pytest.approx(-7.0)
    assert summary["confidence_avg"] == pytest.approx((-0.2 - 0.5 - 6.0 - 1.0 - 7.0) / 5)
    assert summary["confidence_tail_min"] == pytest.approx(-7.0)
    assert summary["confidence_tail_avg"] == pytest.approx((-6.0 - 1.0 - 7.0) / 3)
    assert summary["low_conf_count"] == 2
    assert summary["tail_low_conf_count"] == 2
    assert summary["first_low_conf_pos"] == 2


def test_summarize_student_confidence_handles_missing_logprobs_neutrally():
    summary = summarize_student_confidence([], low_conf_threshold=-5.0, tail_tokens=8)

    assert summary == {
        "has_confidence": False,
        "confidence_min": 0.0,
        "confidence_avg": 0.0,
        "confidence_tail_min": 0.0,
        "confidence_tail_avg": 0.0,
        "low_conf_count": 0,
        "tail_low_conf_count": 0,
        "first_low_conf_pos": -1,
    }


def test_extract_student_token_logprobs_reads_flat_meta_list():
    meta_info = {"output_token_logprobs": [-0.1, -0.2, -0.3]}

    assert extract_student_token_logprobs(meta_info, [10, 11, 12]) == pytest.approx([-0.1, -0.2, -0.3])


def test_extract_student_token_logprobs_reads_pair_rows():
    meta_info = {"output_token_logprobs": [[-0.1, 10], [-0.2, 11], [-0.3, 12]]}

    assert extract_student_token_logprobs(meta_info, [10, 11, 12]) == pytest.approx([-0.1, -0.2, -0.3])


def test_extract_student_token_logprobs_preserves_zero_logprob_dict_rows():
    meta_info = {"output_token_logprobs": [{"logprob": 0.0}, {"logprob": -0.2}]}

    assert extract_student_token_logprobs(meta_info, [10, 11]) == pytest.approx([0.0, -0.2])


def test_record_zmq_draft_chunk_handles_empty_drafts():
    stats = init_zmq_draft_stats(draft_len=8)

    record_zmq_draft_chunk(stats, drafted=0, accepted=0, recovered=False)

    assert stats["chunks"] == 1
    assert stats["outer_student_http_calls"] == 1
    assert stats["acceptance_ratio"] == 0.0
    assert stats["avg_accept_len"] == 0.0


def test_record_student_request_metadata_tracks_rid_and_sticky_header():
    stats = init_zmq_draft_stats(draft_len=32)

    record_student_request_metadata(stats, {"X-SMG-Routing-Key": "session-a"}, "req-1:draft:0")
    record_student_request_metadata(stats, None, "req-1:draft:32")

    assert stats["student_rid_chunks"] == 2
    assert stats["student_sticky_header_chunks"] == 1


def test_update_adaptive_draft_len_clamps_between_24_and_48():
    assert update_adaptive_draft_len(48, drafted=48, accepted=48, recovered=False) == 48
    assert update_adaptive_draft_len(24, drafted=24, accepted=1, recovered=True) == 24


def test_update_adaptive_draft_len_increases_on_high_acceptance():
    assert update_adaptive_draft_len(32, drafted=32, accepted=32, recovered=False) == 36


def test_update_adaptive_draft_len_decreases_on_low_acceptance():
    assert update_adaptive_draft_len(32, drafted=32, accepted=8, recovered=True) == 28
    assert update_adaptive_draft_len(32, drafted=32, accepted=16, recovered=False) == 28


def test_update_adaptive_draft_len_does_not_decrease_on_high_acceptance_recovery():
    assert update_adaptive_draft_len(40, drafted=48, accepted=47, recovered=True) == 44


def test_update_adaptive_draft_len_with_state_requires_two_high_accept_chunks_to_increase():
    state = {}

    first = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
    )
    second = update_adaptive_draft_len_with_state(
        first,
        drafted=32,
        accepted=31,
        recovered=False,
        state=state,
    )

    assert first == 32
    assert second == 36
    assert state["high_accept_streak"] == 0
    assert state["last_adjustment"] == "increase"


def test_update_adaptive_draft_len_with_state_decreases_immediately_on_low_acceptance():
    state = {}

    next_len = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=12,
        recovered=True,
        state=state,
    )

    assert next_len == 28
    assert state["low_accept_streak"] == 0
    assert state["last_adjustment"] == "decrease"


def test_update_adaptive_draft_len_with_state_respects_cooldown_after_adjustment():
    state = {}

    next_len = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=12,
        recovered=True,
        state=state,
    )
    cooldown_len = update_adaptive_draft_len_with_state(
        next_len,
        drafted=28,
        accepted=28,
        recovered=False,
        state=state,
        high_accept_streak_required=1,
    )

    assert next_len == 28
    assert cooldown_len == 28
    assert state["draft_len_cooldown"] == 0
    assert state["last_adjustment"] == "cooldown"


def test_update_adaptive_draft_len_with_state_clamps_bounds():
    low_state = {}
    high_state = {}

    assert (
        update_adaptive_draft_len_with_state(
            24,
            drafted=24,
            accepted=1,
            recovered=True,
            state=low_state,
        )
        == 24
    )
    update_adaptive_draft_len_with_state(48, drafted=48, accepted=48, recovered=False, state=high_state)
    assert update_adaptive_draft_len_with_state(48, drafted=48, accepted=48, recovered=False, state=high_state) == 48


def test_update_adaptive_draft_len_with_state_accepted_per_call_increases_after_target_full_accept_streak():
    state = {}

    first = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="accepted_per_call",
        target_accepted_per_call=28,
        student_http_ms=400.0,
        latency_backoff_ms=800.0,
    )
    second = update_adaptive_draft_len_with_state(
        first,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="accepted_per_call",
        target_accepted_per_call=28,
        student_http_ms=500.0,
        latency_backoff_ms=800.0,
    )

    assert first == 32
    assert second == 36
    assert state["last_adjustment"] == "increase"
    assert state["last_effective_adjustment"] == "increase"


def test_update_adaptive_draft_len_with_state_accepted_per_call_decreases_below_target_floor():
    state = {}

    next_len = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=16,
        recovered=False,
        state=state,
        adaptive_policy="accepted_per_call",
        target_accepted_per_call=28,
        student_http_ms=300.0,
        latency_backoff_ms=800.0,
    )

    assert next_len == 28
    assert state["last_adjustment"] == "decrease"
    assert state["last_effective_adjustment"] == "decrease"


def test_update_adaptive_draft_len_with_state_accepted_per_call_recovery_above_target_does_not_decrease():
    state = {}

    next_len = update_adaptive_draft_len_with_state(
        40,
        drafted=40,
        accepted=32,
        recovered=True,
        state=state,
        adaptive_policy="accepted_per_call",
        target_accepted_per_call=28,
        student_http_ms=300.0,
        latency_backoff_ms=800.0,
    )

    assert next_len == 40
    assert state["last_adjustment"] == "none"
    assert state["last_effective_adjustment"] == "none"


def test_update_adaptive_draft_len_with_state_accepted_per_call_latency_backoff_blocks_increase():
    state = {}

    first = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="accepted_per_call",
        target_accepted_per_call=28,
        student_http_ms=900.0,
        latency_backoff_ms=800.0,
    )
    second = update_adaptive_draft_len_with_state(
        first,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="accepted_per_call",
        target_accepted_per_call=28,
        student_http_ms=950.0,
        latency_backoff_ms=800.0,
    )

    assert first == 32
    assert second == 32
    assert state["last_adjustment"] == "latency_backoff"
    assert state["last_effective_adjustment"] == "none"


def test_compute_cost_aware_draft_signals_tracks_recent_p75_and_waste():
    state = {"accepted_len_window": [20, 24, 28]}

    signals = compute_cost_aware_draft_signals(
        drafted=32,
        accepted=16,
        recovered=True,
        state=state,
        min_len=24,
        max_len=48,
        step=4,
        target_accepted_per_call=28,
        student_http_ms=300.0,
        latency_backoff_ms=800.0,
    )

    assert signals["accepted_p75"] == 24
    assert signals["cost_target"] == 28
    assert signals["recovery_backoff_target"] == 28
    assert signals["waste_ratio"] == pytest.approx(0.5)
    assert signals["low_accept"] is True
    assert signals["reason"] == "recovery_backoff"


def test_update_adaptive_draft_len_with_state_cost_aware_decreases_to_recovery_target():
    state = {}

    next_len = update_adaptive_draft_len_with_state(
        40,
        drafted=40,
        accepted=22,
        recovered=True,
        state=state,
        adaptive_policy="cost_aware",
        target_accepted_per_call=28,
        student_http_ms=450.0,
        latency_backoff_ms=800.0,
    )

    assert next_len == 36
    assert state["last_adjustment"] == "decrease"
    assert state["last_effective_adjustment"] == "decrease"
    assert state["last_latency_scheduler_reason"] == "recovery_backoff"
    assert state["last_waste_ratio"] == pytest.approx(18 / 40)


def test_update_adaptive_draft_len_with_state_cost_aware_increases_after_full_accept_streak():
    state = {}

    first = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="cost_aware",
        target_accepted_per_call=28,
        student_http_ms=400.0,
        latency_backoff_ms=800.0,
    )
    second = update_adaptive_draft_len_with_state(
        first,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="cost_aware",
        target_accepted_per_call=28,
        student_http_ms=420.0,
        latency_backoff_ms=800.0,
    )

    assert first == 32
    assert second == 36
    assert state["last_adjustment"] == "increase"
    assert state["last_effective_adjustment"] == "increase"
    assert state["last_cost_aware_p75"] == 32
    assert state["last_cost_aware_target"] == 36


def test_update_adaptive_draft_len_with_state_cost_aware_uses_recent_p75_to_limit_waste():
    state = {"accepted_len_window": [20, 22, 24, 24]}

    next_len = update_adaptive_draft_len_with_state(
        40,
        drafted=40,
        accepted=24,
        recovered=False,
        state=state,
        adaptive_policy="cost_aware",
        target_accepted_per_call=36,
        student_http_ms=500.0,
        latency_backoff_ms=800.0,
    )

    assert next_len == 28
    assert state["last_adjustment"] == "decrease"
    assert state["last_latency_scheduler_reason"] == "waste_backoff"
    assert state["last_cost_aware_p75"] == 24
    assert state["last_cost_aware_target"] == 28


def test_update_adaptive_draft_len_with_state_cost_aware_adopted_prefetch_holds_high_accept_ratio():
    state = {"accepted_len_window": [32, 36, 40, 40]}

    next_len = update_adaptive_draft_len_with_state(
        44,
        drafted=44,
        accepted=40,
        recovered=False,
        state=state,
        adaptive_policy="cost_aware",
        target_accepted_per_call=56,
        student_http_ms=500.0,
        latency_backoff_ms=800.0,
        prefetch_adopted=True,
    )

    assert next_len == 44
    assert state["last_adjustment"] == "none"
    assert state["last_effective_adjustment"] == "none"
    assert state["last_latency_scheduler_reason"] == "hold"
    assert state["last_accept_ratio"] == pytest.approx(40 / 44)


def test_update_adaptive_draft_len_with_state_cost_aware_adopted_prefetch_still_backs_off_low_accept_ratio():
    state = {"accepted_len_window": [24, 24, 28, 28]}

    next_len = update_adaptive_draft_len_with_state(
        44,
        drafted=44,
        accepted=20,
        recovered=False,
        state=state,
        adaptive_policy="cost_aware",
        target_accepted_per_call=56,
        student_http_ms=500.0,
        latency_backoff_ms=800.0,
        prefetch_adopted=True,
    )

    assert next_len < 44
    assert state["last_adjustment"] == "decrease"
    assert state["last_latency_scheduler_reason"] == "waste_backoff"


def test_update_adaptive_draft_len_with_state_cost_aware_latency_backoff_blocks_increase():
    state = {}

    next_len = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="cost_aware",
        target_accepted_per_call=28,
        student_http_ms=900.0,
        latency_backoff_ms=800.0,
    )

    assert next_len == 32
    assert state["last_adjustment"] == "latency_backoff"
    assert state["last_effective_adjustment"] == "none"
    assert state["last_latency_too_high"] is True


def test_compute_latency_aware_draft_signals_combines_acceptance_and_latency():
    signals = compute_latency_aware_draft_signals(
        drafted=32,
        accepted=32,
        recovered=False,
        target_accepted_per_call=24,
        student_http_ms=700.0,
        target_latency_ms=600.0,
        latency_backoff_ms=900.0,
    )

    assert signals["accept_ratio"] == pytest.approx(1.0)
    assert signals["good_accept"] is True
    assert signals["bad_accept"] is False
    assert signals["latency_over_target"] is True
    assert signals["latency_too_high"] is False
    assert signals["latency_high"] is True
    assert signals["reason"] == "latency_over_target"


def test_update_adaptive_draft_len_with_state_latency_aware_increases_below_latency_target():
    state = {}

    first = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="latency_aware",
        target_accepted_per_call=24,
        student_http_ms=500.0,
        target_latency_ms=600.0,
        latency_backoff_ms=900.0,
    )
    second = update_adaptive_draft_len_with_state(
        first,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="latency_aware",
        target_accepted_per_call=24,
        student_http_ms=550.0,
        target_latency_ms=600.0,
        latency_backoff_ms=900.0,
    )

    assert first == 32
    assert second == 36
    assert state["last_adjustment"] == "increase"
    assert state["last_latency_scheduler_reason"] == "good_accept"


def test_update_adaptive_draft_len_with_state_latency_aware_blocks_increase_on_single_latency_high():
    state = {}

    next_len = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="latency_aware",
        target_accepted_per_call=24,
        student_http_ms=700.0,
        target_latency_ms=600.0,
        latency_backoff_ms=900.0,
    )

    assert next_len == 32
    assert state["last_adjustment"] == "latency_block_increase"
    assert state["last_latency_over_target"] is True
    assert state["last_latency_too_high"] is False
    assert state["latency_high_streak"] == 1


def test_update_adaptive_draft_len_with_state_latency_aware_decreases_on_persistent_latency_high():
    state = {}

    first = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="latency_aware",
        target_accepted_per_call=24,
        student_http_ms=700.0,
        target_latency_ms=600.0,
        latency_backoff_ms=900.0,
    )
    second = update_adaptive_draft_len_with_state(
        first,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="latency_aware",
        target_accepted_per_call=24,
        student_http_ms=720.0,
        target_latency_ms=600.0,
        latency_backoff_ms=900.0,
    )

    assert first == 32
    assert second == 28
    assert state["last_adjustment"] == "decrease"
    assert state["last_effective_adjustment"] == "decrease"
    assert state["last_latency_scheduler_reason"] == "latency_decrease"


def test_update_adaptive_draft_len_with_state_latency_aware_decreases_on_low_acceptance_low_latency():
    state = {}

    next_len = update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=12,
        recovered=True,
        state=state,
        adaptive_policy="latency_aware",
        target_accepted_per_call=24,
        student_http_ms=300.0,
        target_latency_ms=600.0,
        latency_backoff_ms=900.0,
    )

    assert next_len == 28
    assert state["last_adjustment"] == "decrease"
    assert state["last_latency_scheduler_reason"] == "low_accept"


def test_record_zmq_draft_chunk_tracks_rejections_and_recovery_chunks():
    stats = init_zmq_draft_stats(draft_len=32)

    record_zmq_draft_chunk(stats, drafted=32, accepted=20, recovered=True)
    record_zmq_draft_chunk(stats, drafted=16, accepted=16, recovered=False)

    assert stats["rejected_tokens"] == 12
    assert stats["recovery_chunks"] == 1
    assert stats["rejected_ratio"] == pytest.approx(12 / 48)


def test_record_adaptive_draft_state_tracks_streak_max_and_last_adjustment():
    stats = init_zmq_draft_stats(draft_len=32)
    state = {
        "low_accept_streak": 2,
        "high_accept_streak": 3,
        "draft_len_cooldown": 1,
        "last_adjustment": "increase",
    }

    record_adaptive_draft_state(stats, state)

    assert stats["draft_len_low_accept_streak_max"] == 2
    assert stats["draft_len_high_accept_streak_max"] == 3
    assert stats["draft_len_adjustment_cooldown_chunks"] == 1
    assert stats["draft_len_last_adjustment"] == "increase"


def test_record_adaptive_draft_state_records_last_policy_signals_for_attribution():
    stats = init_zmq_draft_stats(draft_len=32)
    state = {}

    update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="accepted_per_call",
        target_accepted_per_call=28,
        student_http_ms=900.0,
        latency_backoff_ms=800.0,
    )
    record_adaptive_draft_state(stats, state)

    assert stats["draft_len_last_accept_ratio"] == pytest.approx(1.0)
    assert stats["draft_len_last_accepted_per_call"] == 32
    assert stats["draft_len_last_student_http_ms"] == pytest.approx(900.0)
    assert stats["draft_len_last_latency_backoff_ms"] == pytest.approx(800.0)
    assert stats["draft_len_last_latency_too_high"] is True
    assert stats["draft_len_last_adjustment"] == "latency_backoff"


def test_record_adaptive_draft_state_records_latency_aware_signals_for_attribution():
    stats = init_zmq_draft_stats(draft_len=32)
    state = {}

    update_adaptive_draft_len_with_state(
        32,
        drafted=32,
        accepted=32,
        recovered=False,
        state=state,
        adaptive_policy="latency_aware",
        target_accepted_per_call=24,
        student_http_ms=700.0,
        target_latency_ms=600.0,
        latency_backoff_ms=900.0,
    )
    record_adaptive_draft_state(stats, state)

    assert stats["draft_len_last_target_latency_ms"] == pytest.approx(600.0)
    assert stats["draft_len_last_latency_over_target"] is True
    assert stats["draft_len_last_latency_too_high"] is False
    assert stats["draft_len_latency_high_streak_max"] == 1
    assert stats["draft_len_last_scheduler_reason"] == "latency_over_target"


def test_record_adaptive_draft_state_records_cost_aware_signals_for_attribution():
    stats = init_zmq_draft_stats(draft_len=32)
    state = {}

    update_adaptive_draft_len_with_state(
        40,
        drafted=40,
        accepted=24,
        recovered=True,
        state=state,
        adaptive_policy="cost_aware",
        target_accepted_per_call=28,
        student_http_ms=500.0,
        latency_backoff_ms=800.0,
    )
    record_adaptive_draft_state(stats, state)

    assert stats["draft_len_last_scheduler_reason"] == "recovery_backoff"
    assert stats["draft_len_last_cost_aware_p75"] == 24
    assert stats["draft_len_last_cost_aware_target"] == 28
    assert stats["draft_len_last_waste_ratio"] == pytest.approx(0.4)


def test_record_adaptive_draft_state_keeps_last_effective_adjustment_across_cooldown():
    stats = init_zmq_draft_stats(draft_len=32)

    record_adaptive_draft_state(
        stats,
        {
            "last_adjustment": "decrease",
            "last_effective_adjustment": "decrease",
            "draft_len_increase_total": 0,
            "draft_len_decrease_total": 1,
            "draft_len_cooldown_total": 0,
            "draft_len_clamped_total": 0,
        },
    )
    record_adaptive_draft_state(
        stats,
        {
            "last_adjustment": "cooldown",
            "last_effective_adjustment": "decrease",
            "draft_len_increase_total": 0,
            "draft_len_decrease_total": 1,
            "draft_len_cooldown_total": 1,
            "draft_len_clamped_total": 0,
        },
    )

    assert stats["draft_len_last_adjustment"] == "cooldown"
    assert stats["draft_len_last_effective_adjustment"] == "decrease"
    assert stats["draft_len_increase_total"] == 0
    assert stats["draft_len_decrease_total"] == 1
    assert stats["draft_len_cooldown_total"] == 1
    assert stats["draft_len_clamped_total"] == 0


def test_update_adaptive_draft_len_with_state_counts_effective_adjustments_and_clamps():
    state = {}

    decreased = update_adaptive_draft_len_with_state(32, drafted=32, accepted=8, recovered=True, state=state)
    cooldown = update_adaptive_draft_len_with_state(decreased, drafted=28, accepted=28, recovered=False, state=state)
    clamped = update_adaptive_draft_len_with_state(24, drafted=24, accepted=1, recovered=True, state=state)

    assert decreased == 28
    assert cooldown == 28
    assert clamped == 24
    assert state["draft_len_decrease_total"] == 1
    assert state["draft_len_cooldown_total"] == 1
    assert state["draft_len_clamped_total"] == 1
    assert state["last_adjustment"] == "clamped"
    assert state["last_effective_adjustment"] == "decrease"


def test_finalize_zmq_draft_stats_adds_per_chunk_and_per_call_metrics():
    stats = init_zmq_draft_stats(draft_len=32)
    record_zmq_draft_chunk(stats, drafted=32, accepted=20, recovered=True)
    record_zmq_draft_latency(
        stats,
        student_http_ms=64.0,
        teacher_replay_ms=32.0,
        cache_metrics={"verifier_queue_ms": 8.0, "verifier_total_ms": 16.0},
    )

    finalize_zmq_draft_stats(stats)

    assert stats["student_http_ms_per_chunk"] == pytest.approx(64.0)
    assert stats["teacher_replay_ms_per_chunk"] == pytest.approx(32.0)
    assert stats["verifier_queue_ms_per_chunk"] == pytest.approx(8.0)
    assert stats["accepted_tokens_per_student_http_call"] == pytest.approx(20.0)
    assert stats["rejected_ratio"] == pytest.approx(12 / 32)


def test_init_zmq_draft_stats_records_configured_adaptive_bounds():
    stats = init_zmq_draft_stats(draft_len=32, draft_len_min=16, draft_len_max=32)

    assert stats["draft_len_min"] == 16
    assert stats["draft_len_max"] == 32


def test_resolve_zmq_adaptive_draft_policy_preserves_default_bounds():
    class _Args:
        pass

    assert resolve_zmq_adaptive_draft_policy(_Args(), draft_len=32) == (32, 24, 48, 4)


def test_resolve_zmq_adaptive_draft_policy_sorts_bounds_and_clamps_step():
    class _Args:
        tgsopd_zmq_draft_adaptive_min_len = 40
        tgsopd_zmq_draft_adaptive_max_len = 16
        tgsopd_zmq_draft_adaptive_step = 0

    assert resolve_zmq_adaptive_draft_policy(_Args(), draft_len=64) == (40, 16, 40, 1)


def test_resolve_zmq_adaptive_draft_strategy_preserves_safe_defaults():
    class _Args:
        pass

    assert resolve_zmq_adaptive_draft_strategy(_Args()) == ("accept_ratio", 28, 800.0)


def test_resolve_zmq_adaptive_draft_strategy_reads_accepted_per_call_config():
    class _Args:
        tgsopd_zmq_draft_adaptive_policy = "accepted_per_call"
        tgsopd_zmq_draft_target_accepted_per_call = 32
        tgsopd_zmq_draft_latency_backoff_ms = 1200

    assert resolve_zmq_adaptive_draft_strategy(_Args()) == ("accepted_per_call", 32, 1200.0)


def test_resolve_zmq_adaptive_draft_strategy_accepts_latency_aware_policy():
    class _Args:
        tgsopd_zmq_draft_adaptive_policy = "latency_aware"
        tgsopd_zmq_draft_target_accepted_per_call = 24
        tgsopd_zmq_draft_latency_backoff_ms = 900

    assert resolve_zmq_adaptive_draft_strategy(_Args()) == ("latency_aware", 24, 900.0)


def test_resolve_zmq_adaptive_draft_strategy_accepts_cost_aware_policy():
    class _Args:
        tgsopd_zmq_draft_adaptive_policy = "cost_aware"
        tgsopd_zmq_draft_target_accepted_per_call = 30
        tgsopd_zmq_draft_latency_backoff_ms = 700

    assert resolve_zmq_adaptive_draft_strategy(_Args()) == ("cost_aware", 30, 700.0)


def test_resolve_zmq_latency_aware_draft_config_clamps_negative_and_reads_positive_values():
    class _DefaultArgs:
        pass

    class _NegativeArgs:
        tgsopd_zmq_draft_target_latency_ms = -1

    class _PositiveArgs:
        tgsopd_zmq_draft_target_latency_ms = 600

    assert resolve_zmq_latency_aware_draft_config(_DefaultArgs()) == 0.0
    assert resolve_zmq_latency_aware_draft_config(_NegativeArgs()) == 0.0
    assert resolve_zmq_latency_aware_draft_config(_PositiveArgs()) == 600.0


def test_tgsopd_latency_aware_adaptive_chunk_arguments_parse():
    parser = add_tgsopd_arguments(ArgumentParser())

    default_args = parser.parse_args([])
    enabled_args = parser.parse_args(
        [
            "--tgsopd-zmq-draft-adaptive-policy",
            "latency_aware",
            "--tgsopd-zmq-draft-target-latency-ms",
            "600",
        ]
    )
    cost_aware_args = parser.parse_args(["--tgsopd-zmq-draft-adaptive-policy", "cost_aware"])

    assert default_args.tgsopd_zmq_draft_adaptive_policy == "accept_ratio"
    assert default_args.tgsopd_zmq_draft_target_latency_ms == 0.0
    assert enabled_args.tgsopd_zmq_draft_adaptive_policy == "latency_aware"
    assert enabled_args.tgsopd_zmq_draft_target_latency_ms == 600.0
    assert cost_aware_args.tgsopd_zmq_draft_adaptive_policy == "cost_aware"


def test_tgsopd_one_step_prefetch_argument_defaults_off_and_can_enable():
    parser = add_tgsopd_arguments(ArgumentParser())

    default_args = parser.parse_args([])
    enabled_args = parser.parse_args(
        [
            "--tgsopd-zmq-draft-one-step-prefetch",
            "--tgsopd-zmq-draft-prefetch-full-accept-streak",
            "3",
        ]
    )

    assert default_args.tgsopd_zmq_draft_one_step_prefetch is False
    assert default_args.tgsopd_zmq_draft_prefetch_full_accept_streak == 2
    assert enabled_args.tgsopd_zmq_draft_one_step_prefetch is True
    assert enabled_args.tgsopd_zmq_draft_prefetch_full_accept_streak == 3


def test_resolve_zmq_draft_prefetch_full_accept_streak_reads_args_and_env(monkeypatch):
    class _Args:
        pass

    class _ConfiguredArgs:
        tgsopd_zmq_draft_prefetch_full_accept_streak = 4

    class _NegativeArgs:
        tgsopd_zmq_draft_prefetch_full_accept_streak = -1

    monkeypatch.delenv("TGSOPD_ZMQ_DRAFT_PREFETCH_FULL_ACCEPT_STREAK", raising=False)
    assert resolve_zmq_draft_prefetch_full_accept_streak(_Args()) == 2
    assert resolve_zmq_draft_prefetch_full_accept_streak(_ConfiguredArgs()) == 4
    assert resolve_zmq_draft_prefetch_full_accept_streak(_NegativeArgs()) == 0

    monkeypatch.setenv("TGSOPD_ZMQ_DRAFT_PREFETCH_FULL_ACCEPT_STREAK", "3")
    assert resolve_zmq_draft_prefetch_full_accept_streak(_Args()) == 3

    monkeypatch.setenv("TGSOPD_ZMQ_DRAFT_PREFETCH_FULL_ACCEPT_STREAK", "bad")
    assert resolve_zmq_draft_prefetch_full_accept_streak(_Args()) == 2


def test_should_submit_gated_one_step_prefetch_blocks_until_full_accept_streak():
    stats = init_zmq_draft_stats(draft_len=32)
    stats["pipeline_prefetch_full_accept_streak_required"] = 2

    assert not should_submit_gated_one_step_prefetch(
        enabled=True,
        stats=stats,
        candidate_token_ids=[10, 11],
        eos_token_id=None,
        optimistic_start_step=2,
        max_new_tokens=4,
    )
    assert stats["pipeline_prefetch_gate_blocked_chunks"] == 1

    stats["pipeline_prefetch_full_accept_streak"] = 2
    assert should_submit_gated_one_step_prefetch(
        enabled=True,
        stats=stats,
        candidate_token_ids=[10, 11],
        eos_token_id=None,
        optimistic_start_step=2,
        max_new_tokens=4,
    )
    assert stats["pipeline_prefetch_gate_blocked_chunks"] == 1


def test_should_submit_gated_one_step_prefetch_rejects_disabled_eos_and_finished_cases():
    stats = init_zmq_draft_stats(draft_len=32)
    stats["pipeline_prefetch_full_accept_streak"] = 2
    stats["pipeline_prefetch_full_accept_streak_required"] = 2

    assert not should_submit_gated_one_step_prefetch(
        enabled=False,
        stats=stats,
        candidate_token_ids=[10],
        eos_token_id=None,
        optimistic_start_step=1,
        max_new_tokens=2,
    )
    assert not should_submit_gated_one_step_prefetch(
        enabled=True,
        stats=stats,
        candidate_token_ids=[10],
        eos_token_id=10,
        optimistic_start_step=1,
        max_new_tokens=2,
    )
    assert not should_submit_gated_one_step_prefetch(
        enabled=True,
        stats=stats,
        candidate_token_ids=[10],
        eos_token_id=None,
        optimistic_start_step=2,
        max_new_tokens=2,
    )
    assert stats["pipeline_prefetch_gate_blocked_chunks"] == 0


def test_update_gated_prefetch_full_accept_streak_tracks_accepts_and_resets_on_recovery():
    stats = init_zmq_draft_stats(draft_len=32)

    update_gated_prefetch_full_accept_streak(
        stats,
        drafted=32,
        accepted=32,
        recovered=False,
        eos_after_accept=False,
        has_remaining_after_accept=True,
    )
    update_gated_prefetch_full_accept_streak(
        stats,
        drafted=32,
        accepted=32,
        recovered=False,
        eos_after_accept=False,
        has_remaining_after_accept=True,
    )
    assert stats["pipeline_prefetch_full_accept_streak"] == 2

    update_gated_prefetch_full_accept_streak(
        stats,
        drafted=32,
        accepted=20,
        recovered=True,
        eos_after_accept=False,
        has_remaining_after_accept=True,
    )
    assert stats["pipeline_prefetch_full_accept_streak"] == 0
    assert stats["pipeline_prefetch_recovery_reset_chunks"] == 1


@pytest.mark.asyncio
async def test_zmq_draft_verify_uses_consistent_hashing_header_for_student_draft(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _AcceptAllStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            self.notified = False
            self.closed = False

        def connect(self):
            pass

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return type(
                "_Payload",
                (),
                {
                    "top_k_ids_rows": [[token_id, token_id + 100] for token_id in draft_token_ids],
                    "metrics": {},
                },
            )()

        def notify_eos(self, req_id):
            self.notified = True

        def close(self):
            self.closed = True

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((headers, payload.get("rid")))
        return {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}}

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _AcceptAllStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(
        prompt="p",
        tokens=[1, 2],
        rollout_tokens=[1, 2],
        session_id="session-a",
        metadata={"tgsopd_req_id": "req-1"},
    )

    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
        ),
        sample,
        {"max_new_tokens": 1, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.tokens == [1, 2, 10]
    assert len(calls) == 1
    headers, rid = calls[0]
    assert headers == {"X-SMG-Routing-Key": "session-a"}
    assert rid.startswith("req-1:zmq-draft:")
    assert rid.endswith(":draft:0")
    assert rid != "req-1:draft:0"
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["student_rid_chunks"] == 1
    assert stats["student_sticky_header_chunks"] == 1


@pytest.mark.asyncio
async def test_zmq_draft_verify_one_step_prefetch_starts_during_teacher_wait(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    events = []

    class _OptimisticPrefetchStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            self.submitted = []

        def connect(self):
            pass

        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            events.append(("submit_draft", start_step, list(draft_token_ids), list(prefix_ids)))
            self.submitted.append((start_step, list(draft_token_ids), list(prefix_ids)))
            return type("_Handle", (), {"req_id": req_id, "start_step": start_step})()

        def wait_draft(self, handle):
            events.append(("wait_start", handle.start_step))
            if handle.start_step == 0:
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    if any(event[0] == "student_http_start" and event[1] == 1 for event in events):
                        break
                    time.sleep(0.01)
                assert any(
                    event[0] == "student_http_start" and event[1] == 1 for event in events
                ), "optimistic prefetch should start next student HTTP before teacher wait returns"
                assert not any(
                    event[0] == "submit_draft" and event[1] == 1 for event in events
                ), "optimistic prefetch must not submit next draft to teacher before current verify passes"
            events.append(("wait_end", handle.start_step))
            token_id = 10 if handle.start_step == 0 else 20
            return DraftTopKPayload(top_k_ids_rows=[[token_id, token_id + 100]], top_k_log_probs_rows=[[-0.1]], metrics={})

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            raise AssertionError("one-step prefetch should split submit_draft and wait_draft")

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    channel_holder = {}

    def make_channel(endpoint, worker_id, timeout_ms):
        channel = _OptimisticPrefetchStudentChannel(endpoint, worker_id, timeout_ms)
        channel_holder["channel"] = channel
        return channel

    async def fake_post(url, payload, headers=None):
        start_step = int(str(payload["rid"]).rsplit(":", 1)[-1])
        events.append(("student_http_start", start_step, list(payload["input_ids"])))
        await asyncio.sleep(0)
        output_id = 10 if start_step == 0 else 20
        events.append(("student_http_end", start_step))
        return {"output_ids": [output_id], "meta_info": {"output_token_logprobs": [(-0.1, output_id)]}}

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", make_channel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
            tgsopd_zmq_draft_one_step_prefetch=True,
            tgsopd_zmq_draft_prefetch_full_accept_streak=0,
        ),
        sample,
        {"max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.tokens == [1, 2, 10, 20]
    assert channel_holder["channel"].submitted == [
        (0, [10], [1, 2]),
        (1, [20], [1, 2, 10]),
    ]
    assert events.index(("student_http_start", 1, [1, 2, 10])) < events.index(("wait_end", 0))
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["pipeline_one_step_prefetch_enabled"] is True
    assert stats["pipeline_prefetch_submitted_chunks"] == 1
    assert stats["pipeline_prefetch_adopted_chunks"] == 1
    assert stats["pipeline_prefetch_discarded_chunks"] == 0


@pytest.mark.asyncio
async def test_zmq_draft_verify_one_step_prefetch_waits_pending_match_and_adopts(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _AcceptAllStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            self.submitted = []

        def connect(self):
            pass

        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            self.submitted.append((start_step, list(draft_token_ids), list(prefix_ids)))
            return type("_Handle", (), {"req_id": req_id, "start_step": start_step})()

        def wait_draft(self, handle):
            token_id = 10 if handle.start_step == 0 else 20
            return DraftTopKPayload(top_k_ids_rows=[[token_id, token_id + 100]], top_k_log_probs_rows=[[-0.1]], metrics={})

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            raise AssertionError("one-step prefetch should split submit_draft and wait_draft")

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    channel_holder = {}

    def make_channel(endpoint, worker_id, timeout_ms):
        channel = _AcceptAllStudentChannel(endpoint, worker_id, timeout_ms)
        channel_holder["channel"] = channel
        return channel

    calls = []
    prefetch_started = asyncio.Event()
    allow_prefetch_finish = asyncio.Event()
    prefetch_completed = asyncio.Event()

    async def fake_post(url, payload, headers=None):
        calls.append(copy.deepcopy(payload))
        input_ids = payload["input_ids"]
        if input_ids == [1, 2]:
            return {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}}
        if input_ids == [1, 2, 10]:
            prefetch_started.set()
            await allow_prefetch_finish.wait()
            prefetch_completed.set()
            return {"output_ids": [20], "meta_info": {"output_token_logprobs": [(-0.1, 20)]}}
        raise AssertionError(f"unexpected input_ids: {input_ids}")

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", make_channel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    async def release_prefetch_after_it_starts():
        await prefetch_started.wait()
        await asyncio.sleep(0.02)
        allow_prefetch_finish.set()

    release_task = asyncio.create_task(release_prefetch_after_it_starts())
    try:
        sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
        result = await generate_zmq_draft_verify_tgsopd(
            Namespace(
                load="/tmp/model",
                model_path=None,
                sglang_router_ip="127.0.0.1",
                sglang_router_port=30000,
                sglang_router_policy="consistent_hashing",
                tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
                tgsopd_zmq_draft_len=1,
                tgsopd_step_timeout_ms=10000,
                tgsopd_zmq_draft_one_step_prefetch=True,
                tgsopd_zmq_draft_prefetch_full_accept_streak=0,
            ),
            sample,
            {"max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
        )
    finally:
        allow_prefetch_finish.set()
        await release_task

    assert result.tokens == [1, 2, 10, 20]
    assert prefetch_completed.is_set()
    assert [payload["input_ids"] for payload in calls] == [[1, 2], [1, 2, 10]]
    assert channel_holder["channel"].submitted == [
        (0, [10], [1, 2]),
        (1, [20], [1, 2, 10]),
    ]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["pipeline_prefetch_submitted_chunks"] == 1
    assert stats["pipeline_prefetch_adopted_chunks"] == 1
    assert stats["pipeline_prefetch_discarded_chunks"] == 0
    assert stats["pipeline_prefetch_cancelled_chunks"] == 0
    assert stats["pipeline_prefetch_wait_ms_sum"] > 0.0


@pytest.mark.asyncio
async def test_zmq_draft_verify_one_step_prefetch_adopts_full_accept_next_draft(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _PrefetchStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            self.submitted = []
            self.waited = []

        def connect(self):
            pass

        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            self.submitted.append(
                {
                    "req_id": req_id,
                    "start_step": start_step,
                    "draft_token_ids": list(draft_token_ids),
                    "prefix_ids": list(prefix_ids),
                }
            )
            return type("_Handle", (), {"req_id": req_id, "start_step": start_step})()

        def wait_draft(self, handle):
            self.waited.append(handle.start_step)
            token_id = 10 if handle.start_step == 0 else 20
            return DraftTopKPayload(top_k_ids_rows=[[token_id, token_id + 100]], top_k_log_probs_rows=[[-0.1]], metrics={})

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            raise AssertionError("one-step prefetch should split submit_draft and wait_draft")

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    channel_holder = {}

    def make_channel(endpoint, worker_id, timeout_ms):
        channel = _PrefetchStudentChannel(endpoint, worker_id, timeout_ms)
        channel_holder["channel"] = channel
        return channel

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"url": url, "payload": copy.deepcopy(payload), "headers": copy.deepcopy(headers)})
        output_id = 10 if len(calls) == 1 else 20
        return {"output_ids": [output_id], "meta_info": {"output_token_logprobs": [(-0.1, output_id)]}}

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", make_channel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
            tgsopd_zmq_draft_one_step_prefetch=True,
            tgsopd_zmq_draft_prefetch_full_accept_streak=0,
        ),
        sample,
        {"max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.tokens == [1, 2, 10, 20]
    assert [call["payload"]["input_ids"] for call in calls] == [[1, 2], [1, 2, 10]]
    req_id = channel_holder["channel"].submitted[0]["req_id"]
    assert req_id.startswith("req-1:zmq-draft:")
    assert [call["payload"]["rid"] for call in calls] == [f"{req_id}:draft:0", f"{req_id}:draft:1"]
    assert channel_holder["channel"].submitted == [
        {"req_id": req_id, "start_step": 0, "draft_token_ids": [10], "prefix_ids": [1, 2]},
        {"req_id": req_id, "start_step": 1, "draft_token_ids": [20], "prefix_ids": [1, 2, 10]},
    ]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["pipeline_one_step_prefetch_enabled"] is True
    assert stats["pipeline_prefetch_submitted_chunks"] == 1
    assert stats["pipeline_prefetch_adopted_chunks"] == 1
    assert stats["pipeline_prefetch_discarded_chunks"] == 0


@pytest.mark.asyncio
async def test_zmq_draft_verify_optimistic_prefetch_discards_after_rejection(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _RejectFirstStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            self.submitted = []

        def connect(self):
            pass

        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            self.submitted.append((start_step, list(draft_token_ids), list(prefix_ids)))
            return type("_Handle", (), {"req_id": req_id, "start_step": start_step})()

        def wait_draft(self, handle):
            if handle.start_step == 0:
                return DraftTopKPayload(top_k_ids_rows=[[99, 100]], top_k_log_probs_rows=[[-0.1, -0.2]], metrics={})
            return DraftTopKPayload(top_k_ids_rows=[[30, 130]], top_k_log_probs_rows=[[-0.1, -0.2]], metrics={})

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            raise AssertionError("draft path should use submit_draft + wait_draft")

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(copy.deepcopy(payload))
        input_ids = payload["input_ids"]
        if input_ids == [1, 2] and "custom_logit_processor" not in payload:
            return {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}}
        if input_ids == [1, 2] and "custom_logit_processor" in payload:
            return {"output_ids": [100], "meta_info": {"output_token_logprobs": [(-0.2, 100)]}}
        if input_ids == [1, 2, 10]:
            return {"output_ids": [20], "meta_info": {"output_token_logprobs": [(-0.1, 20)]}}
        if input_ids == [1, 2, 100]:
            return {"output_ids": [30], "meta_info": {"output_token_logprobs": [(-0.1, 30)]}}
        raise AssertionError(f"unexpected input_ids: {input_ids}")

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _RejectFirstStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
            tgsopd_zmq_draft_one_step_prefetch=True,
            tgsopd_zmq_draft_prefetch_full_accept_streak=0,
        ),
        sample,
        {"max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.tokens == [1, 2, 100, 30]
    assert [payload["input_ids"] for payload in calls] == [[1, 2], [1, 2, 10], [1, 2], [1, 2, 100]]
    assert calls[1]["rid"] != calls[2]["rid"]
    assert calls[2]["sampling_params"]["max_new_tokens"] == 1
    assert calls[2]["sampling_params"]["custom_params"]["tgsopd_allowed_token_ids"] == [99, 100]
    assert "custom_logit_processor" in calls[2]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["recovery_student_sampling_chunks"] == 1
    assert stats["recovery_teacher_top1_fallback_chunks"] == 0
    assert stats["recovery_empty_topk_chunks"] == 0
    assert stats["recovery_rank_sum"] == 1
    assert stats["pipeline_prefetch_submitted_chunks"] == 1
    assert stats["pipeline_prefetch_adopted_chunks"] == 0
    assert stats["pipeline_prefetch_discarded_chunks"] == 1


@pytest.mark.asyncio
async def test_zmq_draft_verify_falls_back_to_teacher_top1_when_student_recovery_returns_no_token(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _RejectFirstStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            pass

        def connect(self):
            pass

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            if start_step == 0:
                return DraftTopKPayload(top_k_ids_rows=[[99, 100]], top_k_log_probs_rows=[[-0.1, -0.2]], metrics={})
            return DraftTopKPayload(top_k_ids_rows=[[30, 130]], top_k_log_probs_rows=[[-0.1, -0.2]], metrics={})

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(copy.deepcopy(payload))
        input_ids = payload["input_ids"]
        if input_ids == [1, 2] and "custom_logit_processor" not in payload:
            return {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}}
        if input_ids == [1, 2] and "custom_logit_processor" in payload:
            return {"output_ids": [], "meta_info": {"output_token_logprobs": []}}
        if input_ids == [1, 2, 99]:
            return {"output_ids": [30], "meta_info": {"output_token_logprobs": [(-0.1, 30)]}}
        raise AssertionError(f"unexpected input_ids: {input_ids}")

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _RejectFirstStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
        ),
        sample,
        {"max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.tokens == [1, 2, 99, 30]
    assert [payload["input_ids"] for payload in calls] == [[1, 2], [1, 2], [1, 2, 99]]
    assert calls[1]["sampling_params"]["custom_params"]["tgsopd_allowed_token_ids"] == [99, 100]
    assert "custom_logit_processor" in calls[1]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["recovery_student_sampling_chunks"] == 0
    assert stats["recovery_teacher_top1_fallback_chunks"] == 1
    assert stats["recovery_empty_topk_chunks"] == 0
    assert stats["recovery_rank_sum"] == 0


@pytest.mark.asyncio
async def test_zmq_draft_verify_optimistic_prefetch_cancels_pending_after_rejection(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _RejectFirstStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            pass

        def connect(self):
            pass

        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return type("_Handle", (), {"req_id": req_id, "start_step": start_step})()

        def wait_draft(self, handle):
            if handle.start_step == 0:
                return DraftTopKPayload(top_k_ids_rows=[[99, 100]], top_k_log_probs_rows=[[-0.1, -0.2]], metrics={})
            return DraftTopKPayload(top_k_ids_rows=[[30, 130]], top_k_log_probs_rows=[[-0.1, -0.2]], metrics={})

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            raise AssertionError("draft path should use submit_draft + wait_draft")

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    calls = []
    prefetch_started = asyncio.Event()
    prefetch_cancelled = asyncio.Event()

    async def fake_post(url, payload, headers=None):
        calls.append(copy.deepcopy(payload))
        input_ids = payload["input_ids"]
        if input_ids == [1, 2] and "custom_logit_processor" not in payload:
            return {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}}
        if input_ids == [1, 2] and "custom_logit_processor" in payload:
            return {"output_ids": [100], "meta_info": {"output_token_logprobs": [(-0.2, 100)]}}
        if input_ids == [1, 2, 10]:
            prefetch_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                prefetch_cancelled.set()
                raise
        if input_ids == [1, 2, 100]:
            return {"output_ids": [30], "meta_info": {"output_token_logprobs": [(-0.1, 30)]}}
        raise AssertionError(f"unexpected input_ids: {input_ids}")

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _RejectFirstStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
    result = await asyncio.wait_for(
        generate_zmq_draft_verify_tgsopd(
            Namespace(
                load="/tmp/model",
                model_path=None,
                sglang_router_ip="127.0.0.1",
                sglang_router_port=30000,
                sglang_router_policy="consistent_hashing",
                tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
                tgsopd_zmq_draft_len=1,
                tgsopd_step_timeout_ms=10000,
                tgsopd_zmq_draft_one_step_prefetch=True,
                tgsopd_zmq_draft_prefetch_full_accept_streak=0,
            ),
            sample,
            {"max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
        ),
        timeout=1.0,
    )

    assert result.tokens == [1, 2, 100, 30]
    assert prefetch_started.is_set()
    assert prefetch_cancelled.is_set()
    assert [payload["input_ids"] for payload in calls] == [[1, 2], [1, 2, 10], [1, 2], [1, 2, 100]]
    assert calls[2]["sampling_params"]["custom_params"]["tgsopd_allowed_token_ids"] == [99, 100]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["recovery_student_sampling_chunks"] == 1
    assert stats["recovery_teacher_top1_fallback_chunks"] == 0
    assert stats["recovery_empty_topk_chunks"] == 0
    assert stats["pipeline_prefetch_submitted_chunks"] == 1
    assert stats["pipeline_prefetch_adopted_chunks"] == 0
    assert stats["pipeline_prefetch_cancelled_chunks"] == 1


@pytest.mark.asyncio
async def test_zmq_draft_verify_optimistic_prefetch_error_falls_back_to_normal_draft(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _AcceptAllStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            pass

        def connect(self):
            pass

        def submit_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return type(
                "_Handle",
                (),
                {"req_id": req_id, "start_step": start_step, "draft_token_ids": list(draft_token_ids)},
            )()

        def wait_draft(self, handle):
            token_id = handle.draft_token_ids[0]
            return DraftTopKPayload(top_k_ids_rows=[[token_id, token_id + 100]], top_k_log_probs_rows=[[-0.1, -0.2]], metrics={})

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            raise AssertionError("draft path should use submit_draft + wait_draft")

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append(copy.deepcopy(payload))
        input_ids = payload["input_ids"]
        if input_ids == [1, 2]:
            return {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}}
        if input_ids == [1, 2, 10] and len(calls) == 2:
            raise RuntimeError("speculative student request failed")
        if input_ids == [1, 2, 10]:
            return {"output_ids": [20], "meta_info": {"output_token_logprobs": [(-0.1, 20)]}}
        raise AssertionError(f"unexpected input_ids: {input_ids}")

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _AcceptAllStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
            tgsopd_zmq_draft_one_step_prefetch=True,
            tgsopd_zmq_draft_prefetch_full_accept_streak=0,
        ),
        sample,
        {"max_new_tokens": 2, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.tokens == [1, 2, 10, 20]
    assert [payload["input_ids"] for payload in calls] == [[1, 2], [1, 2, 10], [1, 2, 10]]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["pipeline_prefetch_adopted_chunks"] == 0
    assert stats["pipeline_prefetch_discarded_chunks"] == 1
    assert stats["pipeline_prefetch_errors"] == 1


@pytest.mark.asyncio
async def test_zmq_draft_verify_uses_student_coalescer_when_enabled(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _AcceptAllStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            pass

        def connect(self):
            pass

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return type(
                "_Payload",
                (),
                {
                    "top_k_ids_rows": [[token_id, token_id + 100] for token_id in draft_token_ids],
                    "metrics": {},
                },
            )()

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    class _FakeCoalescer:
        def __init__(self):
            self.calls = []

        async def submit(self, url, payload, headers, req_id, start_step, routing_key=None, timeout_ms=None):
            self.calls.append(
                {
                    "url": url,
                    "payload": payload,
                    "headers": headers,
                    "req_id": req_id,
                    "start_step": start_step,
                    "routing_key": routing_key,
                    "timeout_ms": timeout_ms,
                }
            )
            return type(
                "_Result",
                (),
                {
                    "response": {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}},
                    "queue_wait_ms": 3.0,
                    "http_ms": 7.0,
                    "flush_size": 2,
                    "mode": "single",
                    "physical_http_calls": 1.0,
                },
            )()

    async def fake_post(url, payload, headers=None):
        raise AssertionError("direct post should not be used when coalescer is enabled")

    coalescer = _FakeCoalescer()
    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _AcceptAllStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)
    monkeypatch.setattr(zmq_draft_verify_generate, "get_student_draft_coalescer", lambda args, post_fn=None: coalescer)

    sample = Sample(
        prompt="p",
        tokens=[1, 2],
        rollout_tokens=[1, 2],
        session_id="session-a",
        metadata={"tgsopd_req_id": "req-1"},
    )
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
            tgsopd_zmq_draft_coalesce_student=True,
            tgsopd_zmq_draft_coalesce_window_ms=5,
            tgsopd_zmq_draft_coalesce_max_batch_size=8,
            tgsopd_zmq_draft_coalesce_max_inflight=4,
            tgsopd_zmq_draft_coalesce_mode="single",
        ),
        sample,
        {"max_new_tokens": 1, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.tokens == [1, 2, 10]
    assert len(coalescer.calls) == 1
    call = coalescer.calls[0]
    req_id = call["req_id"]
    assert req_id.startswith("req-1:zmq-draft:")
    assert call == {
        "url": "http://127.0.0.1:30000/generate",
        "payload": {
            "input_ids": [1, 2],
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
            "return_logprob": True,
            "rid": f"{req_id}:draft:0",
        },
        "headers": {"X-SMG-Routing-Key": "session-a"},
        "req_id": req_id,
        "start_step": 0,
        "routing_key": "session-a",
        "timeout_ms": 10000,
    }
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["student_coalescer_enabled"] is True
    assert stats["student_coalescer_mode"] == "single"
    assert stats["student_coalescer_queue_ms_sum"] == pytest.approx(3.0)
    assert stats["student_coalescer_flush_size_sum"] == 2
    assert stats["student_coalescer_flush_size_max"] == 2
    assert stats["student_coalescer_physical_http_calls"] == 1


def test_record_student_coalescer_result_uses_fractional_physical_call_for_batch_result():
    stats = init_zmq_draft_stats(32)
    result = type(
        "_Result",
        (),
        {
            "queue_wait_ms": 2.0,
            "flush_size": 4,
            "mode": "batch",
            "physical_http_calls": 0.25,
        },
    )()

    zmq_draft_verify_generate.record_student_coalescer_result(stats, result)

    assert stats["student_coalescer_mode"] == "batch"
    assert stats["student_coalescer_queue_ms_sum"] == pytest.approx(2.0)
    assert stats["student_coalescer_flush_size_sum"] == 4
    assert stats["student_coalescer_flush_size_max"] == 4
    assert stats["student_coalescer_physical_http_calls"] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_zmq_draft_verify_direct_worker_posts_same_payload_rid_and_headers(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _AcceptAllStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            pass

        def connect(self):
            pass

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return type(
                "_Payload",
                (),
                {
                    "top_k_ids_rows": [[token_id, token_id + 100] for token_id in draft_token_ids],
                    "metrics": {},
                },
            )()

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    async def fake_get(url):
        return {"urls": ["http://worker-a:30000", "http://worker-b:30000"]}

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"url": url, "payload": copy.deepcopy(payload), "headers": copy.deepcopy(headers)})
        return {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}}

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _AcceptAllStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.get", fake_get)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(
        prompt="p",
        tokens=[1, 2],
        rollout_tokens=[1, 2],
        session_id="session-a",
        metadata={"tgsopd_req_id": "req-1"},
    )
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            use_slime_router=True,
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
            tgsopd_zmq_draft_direct_worker=True,
        ),
        sample,
        {"max_new_tokens": 1, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    expected_worker = select_sticky_worker_url(["http://worker-a:30000", "http://worker-b:30000"], calls[0]["payload"]["rid"].rsplit(":draft:", 1)[0])
    assert result.tokens == [1, 2, 10]
    assert len(calls) == 1
    req_id = calls[0]["payload"]["rid"].rsplit(":draft:", 1)[0]
    assert req_id.startswith("req-1:zmq-draft:")
    assert calls == [
        {
            "url": f"{expected_worker}/generate",
            "payload": {
                "input_ids": [1, 2],
                "sampling_params": {"max_new_tokens": 1, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
                "return_logprob": True,
                "rid": f"{req_id}:draft:0",
            },
            "headers": {"X-SMG-Routing-Key": "session-a"},
        }
    ]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["student_direct_worker_enabled"] is True
    assert stats["student_direct_worker_chunks"] == 1
    assert stats["student_router_chunks"] == 0
    assert stats["student_direct_worker_fallback_posts"] == 0
    assert stats["student_rid_chunks"] == 1
    assert stats["student_sticky_header_chunks"] == 1


@pytest.mark.asyncio
async def test_zmq_draft_verify_direct_worker_post_failure_falls_back_to_router(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _AcceptAllStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            pass

        def connect(self):
            pass

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return type("_Payload", (), {"top_k_ids_rows": [[10, 11]], "metrics": {}})()

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    async def fake_get(url):
        return {"urls": ["http://worker-a:30000", "http://worker-b:30000"]}

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append({"url": url, "payload": copy.deepcopy(payload), "headers": copy.deepcopy(headers)})
        if url.startswith("http://worker-"):
            raise RuntimeError("worker direct failed")
        return {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}}

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _AcceptAllStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.get", fake_get)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(
        prompt="p",
        tokens=[1, 2],
        rollout_tokens=[1, 2],
        session_id="session-a",
        metadata={"tgsopd_req_id": "req-1"},
    )
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            use_slime_router=True,
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
            tgsopd_zmq_draft_direct_worker=True,
        ),
        sample,
        {"max_new_tokens": 1, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    req_id = calls[0]["payload"]["rid"].rsplit(":draft:", 1)[0]
    expected_worker = select_sticky_worker_url(["http://worker-a:30000", "http://worker-b:30000"], req_id)
    assert result.tokens == [1, 2, 10]
    assert [call["url"] for call in calls] == [f"{expected_worker}/generate", "http://127.0.0.1:30000/generate"]
    assert calls[0]["payload"] == calls[1]["payload"]
    assert calls[0]["headers"] == calls[1]["headers"]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["student_direct_worker_post_errors"] == 1
    assert stats["student_direct_worker_fallback_posts"] == 1


@pytest.mark.asyncio
async def test_zmq_draft_verify_uses_student_coalescer_with_direct_worker_url(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _AcceptAllStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            pass

        def connect(self):
            pass

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            return type("_Payload", (), {"top_k_ids_rows": [[10, 110]], "metrics": {}})()

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    class _FakeCoalescer:
        def __init__(self):
            self.calls = []

        async def submit(self, url, payload, headers, req_id, start_step, routing_key=None, timeout_ms=None):
            self.calls.append(
                {
                    "url": url,
                    "payload": copy.deepcopy(payload),
                    "headers": copy.deepcopy(headers),
                    "req_id": req_id,
                    "start_step": start_step,
                    "routing_key": routing_key,
                    "timeout_ms": timeout_ms,
                }
            )
            return type(
                "_Result",
                (),
                {
                    "response": {"output_ids": [10], "meta_info": {"output_token_logprobs": [(-0.1, 10)]}},
                    "queue_wait_ms": 3.0,
                    "http_ms": 7.0,
                    "flush_size": 2,
                    "mode": "single",
                    "physical_http_calls": 1.0,
                },
            )()

    async def fake_get(url):
        return {"urls": ["http://worker-a:30000", "http://worker-b:30000"]}

    async def fake_post(url, payload, headers=None):
        raise AssertionError("direct post should not be used when coalescer is enabled")

    coalescer = _FakeCoalescer()
    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _AcceptAllStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.get", fake_get)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)
    monkeypatch.setattr(zmq_draft_verify_generate, "get_student_draft_coalescer", lambda args, post_fn=None: coalescer)

    sample = Sample(
        prompt="p",
        tokens=[1, 2],
        rollout_tokens=[1, 2],
        session_id="session-a",
        metadata={"tgsopd_req_id": "req-1"},
    )
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            sglang_router_policy="consistent_hashing",
            use_slime_router=True,
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=1,
            tgsopd_step_timeout_ms=10000,
            tgsopd_zmq_draft_direct_worker=True,
            tgsopd_zmq_draft_coalesce_student=True,
            tgsopd_zmq_draft_coalesce_window_ms=5,
            tgsopd_zmq_draft_coalesce_max_batch_size=8,
            tgsopd_zmq_draft_coalesce_max_inflight=4,
            tgsopd_zmq_draft_coalesce_mode="single",
        ),
        sample,
        {"max_new_tokens": 1, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.tokens == [1, 2, 10]
    assert len(coalescer.calls) == 1
    call = coalescer.calls[0]
    req_id = call["req_id"]
    expected_worker = select_sticky_worker_url(["http://worker-a:30000", "http://worker-b:30000"], req_id)
    assert req_id.startswith("req-1:zmq-draft:")
    assert call == {
        "url": f"{expected_worker}/generate",
        "payload": {
            "input_ids": [1, 2],
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
            "return_logprob": True,
            "rid": f"{req_id}:draft:0",
        },
        "headers": {"X-SMG-Routing-Key": "session-a"},
        "req_id": req_id,
        "start_step": 0,
        "routing_key": "session-a",
        "timeout_ms": 10000,
    }
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["student_coalescer_enabled"] is True
    assert stats["student_direct_worker_chunks"] == 1


@pytest.mark.asyncio
async def test_zmq_draft_verify_teacher_abort_does_not_return_empty_training_sample(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _AbortStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            self.notified = False
            self.closed = False

        def connect(self):
            pass

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            raise TGSOPDDraftAbortedError(f"TGSOPD student draft aborted for req={req_id}")

        def notify_eos(self, req_id):
            self.notified = True

        def close(self):
            self.closed = True

    async def fake_post(url, payload, headers=None):
        assert payload["input_ids"] == [1, 2]
        return {"output_ids": [10, 11], "meta_info": {"output_token_logprobs": [(-0.1, 10), (-0.2, 11)]}}

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _AbortStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=2,
            tgsopd_step_timeout_ms=10000,
        ),
        sample,
        {"max_new_tokens": 4, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.status == Sample.Status.ABORTED
    assert result.remove_sample is True
    assert result.tokens == [1, 2]
    assert result.rollout_tokens == [1, 2]
    assert result.response_length == 0
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["aborted"] is True
    assert stats["abort_phase"] == "teacher_draft_abort"
    assert stats["error_type"] == "TGSOPDDraftAbortedError"
    log_fields = format_tgsopd_attribution_log_fields(stats)
    assert "aborted=1" in log_fields
    assert "abort_phase=teacher_draft_abort" in log_fields
    assert "error_type=TGSOPDDraftAbortedError" in log_fields
    assert stats["generated_tokens"] == 0


def test_record_student_runtime_attribution_extracts_optional_sglang_timing_and_tolerates_missing_meta():
    stats = init_zmq_draft_stats(draft_len=32)
    route = StudentDraftGenerateRoute(url="http://router/generate", mode="router")

    record_student_runtime_attribution(
        stats,
        route=route,
        payload={"input_ids": [1, 2]},
        response={"output_ids": [3]},
        response_parse_ms=0.5,
        input_ids_len=2,
        draft_len=1,
        returned_tokens=1,
        return_logprob=True,
    )
    assert stats["student_sglang_timing_chunks"] == 0
    assert stats["student_sglang_queue_ms_sum"] == 0.0

    record_student_runtime_attribution(
        stats,
        route=route,
        payload={"input_ids": [1, 2]},
        response={
            "output_ids": [4],
            "meta_info": {
                "queue_time_ms": 1.0,
                "prefill_launch_latency_ms": 2.0,
                "decode_time_ms": 3.0,
                "e2e_latency_ms": 4.0,
            },
        },
        response_parse_ms=0.5,
        input_ids_len=2,
        draft_len=1,
        returned_tokens=1,
        return_logprob=True,
    )

    assert stats["student_sglang_timing_chunks"] == 1
    assert stats["student_sglang_queue_ms_sum"] == pytest.approx(1.0)
    assert stats["student_sglang_prefill_ms_sum"] == pytest.approx(2.0)
    assert stats["student_sglang_decode_ms_sum"] == pytest.approx(3.0)
    assert stats["student_sglang_total_ms_sum"] == pytest.approx(4.0)
    assert stats["student_sglang_total_ms_max"] == pytest.approx(4.0)


def test_record_student_http_timing_records_client_breakdown_and_missing_fields_as_zero():
    stats = init_zmq_draft_stats(draft_len=32)

    record_student_http_timing(
        stats,
        {"total_ms": 12.5, "body_read_ms": 1.5, "json_parse_ms": 2.5, "retry_count": 3},
    )
    record_student_http_timing(stats, {})

    assert stats["student_client_http_ms_sum"] == pytest.approx(12.5)
    assert stats["student_client_http_ms_max"] == pytest.approx(12.5)
    assert stats["student_response_body_read_ms_sum"] == pytest.approx(1.5)
    assert stats["student_response_body_read_ms_max"] == pytest.approx(1.5)
    assert stats["student_json_parse_ms_sum"] == pytest.approx(2.5)
    assert stats["student_json_parse_ms_max"] == pytest.approx(2.5)
    assert stats["student_http_retry_count_sum"] == 3
    assert stats["student_http_retry_count_max"] == 3


@pytest.mark.asyncio
async def test_zmq_draft_verify_timeout_returns_aborted_partial_sample(monkeypatch):
    class _Tokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return "|".join(str(x) for x in token_ids)

    class _TimeoutStudentChannel:
        def __init__(self, endpoint, worker_id, timeout_ms):
            self.notified = False
            self.closed = False

        def connect(self):
            pass

        def exchange_draft(self, req_id, start_step, draft_token_ids, prefix_ids):
            raise TimeoutError("TGSOPD channel RECV timeout (10000 ms) for role=student req=req-1")

        def notify_eos(self, req_id):
            self.notified = True

        def close(self):
            self.closed = True

    async def fake_post(url, payload, headers=None):
        assert payload["input_ids"] == [1, 2]
        return {"output_ids": [10, 11], "meta_info": {"output_token_logprobs": [(-0.1, 10), (-0.2, 11)]}}

    monkeypatch.setattr("sglang.srt.utils.hf_transformers_utils.get_tokenizer", lambda path: _Tokenizer())
    monkeypatch.setattr("relax.algorithms.tgsopd.channel.StudentChannel", _TimeoutStudentChannel)
    monkeypatch.setattr("relax.utils.http_utils.post", fake_post)
    monkeypatch.setattr("relax.utils.http_utils.post_with_timing", fake_post)

    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2], metadata={"tgsopd_req_id": "req-1"})
    result = await generate_zmq_draft_verify_tgsopd(
        Namespace(
            load="/tmp/model",
            model_path=None,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=30000,
            tgsopd_coord_endpoint="tcp://127.0.0.1:5555",
            tgsopd_zmq_draft_len=2,
            tgsopd_step_timeout_ms=10000,
        ),
        sample,
        {"max_new_tokens": 4, "temperature": 0.7, "top_p": 1.0, "top_k": -1},
    )

    assert result.status == Sample.Status.TRUNCATED
    assert result.tokens == [1, 2]
    assert result.rollout_tokens == [1, 2]
    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert stats["aborted"] is True
    assert stats["abort_phase"] == "teacher_draft_exchange"
    assert stats["error_type"] == "TimeoutError"
    assert "TGSOPD channel RECV timeout" in stats["error_message"]
    log_fields = format_tgsopd_attribution_log_fields(stats)
    assert "aborted=1" in log_fields
    assert "abort_phase=teacher_draft_exchange" in log_fields
    assert "error_type=TimeoutError" in log_fields
    assert "error_message=TGSOPD channel RECV timeout" in log_fields
    assert stats["generated_tokens"] == 0


def test_zmq_draft_timeout_status_does_not_enter_aborted_rollout_buffer_path():
    sample = Sample(prompt="p", tokens=[1, 2], rollout_tokens=[1, 2])
    sample.status = Sample.Status.TRUNCATED
    sample.metadata["tgsopd_zmq_draft_verify"] = {"aborted": True, "abort_phase": "teacher_draft_exchange"}

    assert sample.status != Sample.Status.ABORTED


def test_student_channel_close_joins_recv_thread_before_closing_socket():
    events = []

    class _FakeSocket:
        closed = False

        def send(self, payload):
            events.append("send")

        def close(self, linger=0):
            self.closed = True
            events.append("close")

    class _FakeThread:
        def __init__(self, sock):
            self.sock = sock

        def join(self, timeout=None):
            assert self.sock.closed is False
            events.append("join")

    sock = _FakeSocket()
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student")
    channel._connected = True
    channel._sock = sock
    channel._recv_thread = _FakeThread(sock)

    channel.close()

    assert events == ["send", "join", "close"]


def test_student_channel_batch_exchange_routes_duplicate_step_to_same_pending_slot():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student")
    sent = []

    class _FakeSocket:
        def send(self, payload):
            sent.append(payload)

    channel._sock = _FakeSocket()

    slots = []
    first = channel._send_async_with_key(("req-1", MSG_TOP_K, 0), "req-1", b"first")
    second = channel._send_async_with_key(("req-1", MSG_TOP_K, 0), "req-1", b"second")
    slots.extend([first, second])

    assert first is second
    assert len(channel._pending) == 1

    reply = {"t": MSG_TOP_K, "r": "req-1", "s": 0, "i": [11], "p": [-0.1]}
    key = channel._route_key(reply)
    slot = channel._pending.pop(key)
    slot.reply = reply
    slot.event.set()

    assert channel._wait_slot(key, second, req_id="req-1") == reply


def test_teacher_channel_routes_forced_replies_by_step_without_superseding_same_req():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher")
    sent = []

    class _FakeSocket:
        def send(self, payload):
            sent.append(payload)

    channel._sock = _FakeSocket()
    slot0 = channel._send_async_with_key(("req-1", MSG_FORCED, 0), "req-1", b"step0")
    slot1 = channel._send_async_with_key(("req-1", MSG_FORCED, 1), "req-1", b"step1")

    assert slot0 is not slot1
    assert len(channel._pending) == 2

    import os
    import subprocess

    cmd = "source examples/tgsopd/smoke_preset.sh && relax_tgsopd_apply_smoke_preset && echo ${TGSOPD_STEP_TIMEOUT_MS}"
    env = os.environ.copy()
    env["TGSOPD_SMOKE_PROFILE"] = "benchmark"
    env.pop("TGSOPD_STEP_TIMEOUT_MS", None)

    result = subprocess.run(
        ["bash", "-lc", cmd], cwd="/workspace/Relax", env=env, check=True, text=True, capture_output=True
    )

    assert int(result.stdout.strip().splitlines()[-1]) >= 10000
    import argparse

    from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments

    parser = argparse.ArgumentParser()
    add_tgsopd_arguments(parser)
    args = parser.parse_args(
        [
            "--tgsopd-zmq-draft-verify",
            "--tgsopd-zmq-draft-len",
            "12",
            "--tgsopd-zmq-draft-teacher-url",
            "http://127.0.0.1:30010",
            "--tgsopd-zmq-draft-adaptive-min-len",
            "16",
            "--tgsopd-zmq-draft-adaptive-max-len",
            "32",
            "--tgsopd-zmq-draft-adaptive-step",
            "8",
            "--tgsopd-zmq-draft-adaptive-policy",
            "accepted_per_call",
            "--tgsopd-zmq-draft-target-accepted-per-call",
            "28",
            "--tgsopd-zmq-draft-latency-backoff-ms",
            "800",
            "--tgsopd-zmq-draft-direct-worker",
            "--tgsopd-zmq-draft-stateful-session",
        ]
    )

    assert args.tgsopd_zmq_draft_verify is True
    assert args.tgsopd_zmq_draft_len == 12
    assert args.tgsopd_zmq_draft_teacher_url == "http://127.0.0.1:30010"
    assert args.tgsopd_zmq_draft_adaptive_min_len == 16
    assert args.tgsopd_zmq_draft_adaptive_max_len == 32
    assert args.tgsopd_zmq_draft_adaptive_step == 8
    assert args.tgsopd_zmq_draft_adaptive_policy == "accepted_per_call"
    assert args.tgsopd_zmq_draft_target_accepted_per_call == 28
    assert args.tgsopd_zmq_draft_latency_backoff_ms == 800
    assert args.tgsopd_zmq_draft_direct_worker is True
    assert args.tgsopd_zmq_draft_stateful_session is True

    default_args = parser.parse_args([])
    assert default_args.tgsopd_zmq_draft_adaptive_policy == "accept_ratio"
    assert default_args.tgsopd_zmq_draft_target_accepted_per_call == 28
    assert default_args.tgsopd_zmq_draft_latency_backoff_ms == 800
    assert default_args.tgsopd_zmq_draft_direct_worker is False
    assert default_args.tgsopd_zmq_draft_stateful_session is False


def test_estimate_draft_risk_classifies_recovery_as_red():
    confidence = summarize_student_confidence([-0.2, -0.3, -0.4], low_conf_threshold=-5.0, tail_tokens=3)

    risk = estimate_draft_risk(
        confidence,
        recovered=True,
        accept_ratio=0.9,
        full_accept_streak=0,
        student_http_ms=100.0,
        latency_backoff_ms=800.0,
        red_cap=28,
        yellow_cap=40,
    )

    assert risk["risk_level"] == "red"
    assert risk["risk_cap"] == 28
    assert "recovery" in risk["risk_reason"]


def test_estimate_draft_risk_classifies_low_conf_tail_as_red():
    confidence = summarize_student_confidence([-0.2, -0.3, -6.0, -7.0], low_conf_threshold=-5.0, tail_tokens=2)

    risk = estimate_draft_risk(
        confidence,
        recovered=False,
        accept_ratio=0.95,
        full_accept_streak=2,
        student_http_ms=100.0,
        latency_backoff_ms=800.0,
        red_cap=28,
        yellow_cap=40,
    )

    assert risk["risk_level"] == "red"
    assert risk["risk_cap"] == 28
    assert "low_conf_tail" in risk["risk_reason"]


def test_estimate_draft_risk_classifies_stable_full_accept_as_green():
    confidence = summarize_student_confidence([-0.2, -0.3, -0.4, -0.5], low_conf_threshold=-5.0, tail_tokens=2)

    risk = estimate_draft_risk(
        confidence,
        recovered=False,
        accept_ratio=1.0,
        full_accept_streak=3,
        student_http_ms=100.0,
        latency_backoff_ms=800.0,
        red_cap=28,
        yellow_cap=40,
    )

    assert risk["risk_level"] == "green"
    assert risk["risk_cap"] is None
    assert risk["risk_reason"] == "stable_full_accept"


def test_apply_risk_cap_never_increases_cost_aware_len():
    red = {"risk_level": "red", "risk_cap": 28}
    green = {"risk_level": "green", "risk_cap": None}

    assert apply_risk_cap_to_draft_len(44, red, min_len=24, max_len=48) == 28
    assert apply_risk_cap_to_draft_len(32, red, min_len=24, max_len=48) == 28
    assert apply_risk_cap_to_draft_len(24, red, min_len=24, max_len=48) == 24
    assert apply_risk_cap_to_draft_len(40, green, min_len=24, max_len=48) == 40
