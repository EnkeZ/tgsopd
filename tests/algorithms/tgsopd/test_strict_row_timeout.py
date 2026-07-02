# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import asyncio
import sys
import types

import pytest

try:
    import zmq as _zmq  # noqa: F401
except ImportError:
    _zmq = types.ModuleType("zmq")

    class _ZMQError(Exception):
        pass

    _zmq.Again = _ZMQError
    _zmq.ZMQError = _ZMQError
    _zmq.NOBLOCK = 1
    sys.modules["zmq"] = _zmq

from relax.algorithms.tgsopd.channel import (
    ForcedReply,
    MSG_FORCED,
    MSG_TOP_K,
    decode_msg,
    encode_student_step,
    encode_teacher_step,
    encode_topk_reply,
    StudentChannel,
    TeacherChannel,
    TopKPayload,
)
from relax.algorithms.tgsopd.coordinator import TGSOPDCoordinator
from relax.algorithms.tgsopd.tgsopd_utils import get_legacy_lp_step_timeout_ms


class _FakeSocket:
    def send(self, payload):
        pass


class _PollingFakeSocket:
    def __init__(self):
        self.sent = []
        self.inbound = []

    def send(self, payload):
        self.sent.append(payload)

    def recv(self, flags=0):
        if not self.inbound:
            raise _zmq.Again()
        return self.inbound.pop(0)


class _RecordingCoordinator(TGSOPDCoordinator):
    def __init__(self):
        super().__init__("tcp://127.0.0.1:1")
        self.sent = []

    def _send(self, identity, payload):
        self.sent.append((identity, decode_msg(payload)))


def _install_sglang_custom_logit_processor_stub(monkeypatch):
    class _CustomLogitProcessor:
        pass

    modules = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.sampling": types.ModuleType("sglang.srt.sampling"),
        "sglang.srt.sampling.custom_logit_processor": types.ModuleType(
            "sglang.srt.sampling.custom_logit_processor"
        ),
    }
    modules["sglang.srt.sampling.custom_logit_processor"].CustomLogitProcessor = _CustomLogitProcessor
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_student_batch_exchange_defaults_to_all_or_raise_timeout():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student", timeout_ms=1)
    channel._sock = _FakeSocket()
    items = [("req-ok", -1, 0), ("req-timeout", -1, 0)]
    original_send_async = channel._send_async_with_key

    def fake_send_async_with_key(key, req_id, payload):
        slot = original_send_async(key, req_id, payload)
        if req_id != "req-timeout":
            slot.reply = {"t": MSG_TOP_K, "r": req_id, "s": 0, "i": [11], "p": [-0.1]}
            slot.event.set()
        return slot

    channel._send_async_with_key = fake_send_async_with_key

    with pytest.raises(TimeoutError):
        channel.batch_exchange(items)


def test_student_batch_exchange_row_timeout_opt_in_converts_one_row_without_dropping_other_rows(monkeypatch):
    monkeypatch.setenv("TGSOPD_STRICT_ROW_TIMEOUT", "1")
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student", timeout_ms=1)
    channel._sock = _FakeSocket()
    items = [("req-ok-a", -1, 0), ("req-timeout", -1, 0), ("req-ok-c", -1, 0)]
    original_send_async = channel._send_async_with_key
    slots = {}

    def fake_send_async_with_key(key, req_id, payload):
        slot = original_send_async(key, req_id, payload)
        slots[key] = slot
        if req_id != "req-timeout":
            slot.reply = {"t": MSG_TOP_K, "r": req_id, "s": 0, "i": [11], "p": [-0.1]}
            slot.event.set()
        return slot

    channel._send_async_with_key = fake_send_async_with_key

    replies = channel.batch_exchange(items)

    assert replies[0] == TopKPayload(top_k_ids=[11], top_k_log_probs=[-0.1])
    assert replies[1].top_k_ids == []
    assert replies[1].is_timeout is True
    assert replies[2] == TopKPayload(top_k_ids=[11], top_k_log_probs=[-0.1])
    assert ("req-timeout", MSG_TOP_K, 0) in channel._recent_timeout_keys
    assert ("req-ok-a", MSG_TOP_K, 0) not in channel._recent_timeout_keys


def test_teacher_batch_exchange_defaults_to_all_or_raise_timeout():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher", timeout_ms=1)
    channel._sock = _FakeSocket()
    items = [("req-ok", [11], [-0.1], 0), ("req-timeout", [12], [-0.2], 0)]
    original_send_async = channel._send_async_with_key

    def fake_send_async_with_key(key, req_id, payload):
        slot = original_send_async(key, req_id, payload)
        if req_id != "req-timeout":
            slot.reply = {"t": MSG_FORCED, "r": req_id, "s": 0, "f": 151667}
            slot.event.set()
        return slot

    channel._send_async_with_key = fake_send_async_with_key

    with pytest.raises(TimeoutError):
        channel.batch_exchange(items)


def test_teacher_batch_exchange_row_timeout_opt_in_converts_one_row_without_dropping_other_rows(monkeypatch):
    monkeypatch.setenv("TGSOPD_STRICT_ROW_TIMEOUT", "1")
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher", timeout_ms=1)
    channel._sock = _FakeSocket()
    items = [("req-ok-a", [11], [-0.1], 0), ("req-timeout", [12], [-0.2], 0), ("req-ok-c", [13], [-0.3], 0)]
    original_send_async = channel._send_async_with_key

    def fake_send_async_with_key(key, req_id, payload):
        slot = original_send_async(key, req_id, payload)
        if req_id != "req-timeout":
            slot.reply = {"t": MSG_FORCED, "r": req_id, "s": 0, "f": 151667}
            slot.event.set()
        return slot

    channel._send_async_with_key = fake_send_async_with_key

    replies = channel.batch_exchange(items)

    assert replies[0] == ForcedReply(151667, False, False)
    assert replies[1] == ForcedReply(-1, True, True)
    assert replies[2] == ForcedReply(151667, False, False)
    forced_tok, is_abort = replies[0]
    assert forced_tok == 151667
    assert is_abort is False


def test_single_row_batch_wait_defaults_to_raise_timeout():
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student", timeout_ms=1)
    channel._sock = _FakeSocket()
    key = ("req-timeout", MSG_TOP_K, 0)
    slot = channel._send_async_with_key(key, "req-timeout", b"payload")

    with pytest.raises(TimeoutError):
        channel._wait_all_slots([(key, "req-timeout", slot)])


def test_single_row_batch_wait_row_timeout_opt_in_converts_timeout_to_abort_reply(monkeypatch):
    monkeypatch.setenv("TGSOPD_STRICT_ROW_TIMEOUT", "1")
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student", timeout_ms=1)
    channel._sock = _FakeSocket()
    key = ("req-timeout", MSG_TOP_K, 0)
    slot = channel._send_async_with_key(key, "req-timeout", b"payload")

    replies = channel._wait_all_slots([(key, "req-timeout", slot)])

    assert replies == [{"t": "ABORT", "r": "req-timeout", "timeout": True, "timeout_ms": 1}]
    assert key in channel._recent_timeout_keys


def test_timeout_key_consume_falls_back_from_step_key_to_request_key():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher", timeout_ms=1)
    with channel._pending_lock:
        channel._remember_timeout_key_locked("req-late")

    late_ms = channel._consume_recent_timeout_key_locked(("req-late", MSG_FORCED, 0))

    assert late_ms is not None
    assert "req-late" not in channel._recent_timeout_keys


def test_abort_decoders_preserve_timeout_flag():
    student_channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student", timeout_ms=1)
    teacher_channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher", timeout_ms=1)

    timed_out_topk = student_channel._decode_topk_reply("req-1", {"t": "ABORT", "r": "req-1", "timeout": True})
    aborted_topk = student_channel._decode_topk_reply("req-1", {"t": "ABORT", "r": "req-1"})

    assert timed_out_topk == TopKPayload(is_timeout=True)
    assert aborted_topk == TopKPayload(is_timeout=False)
    assert teacher_channel._decode_forced_reply("req-1", {"t": "ABORT", "r": "req-1", "timeout": True}) == (
        -1,
        True,
        True,
    )
    assert teacher_channel._decode_forced_reply("req-1", {"t": "ABORT", "r": "req-1"}) == (-1, True, False)
    assert teacher_channel._decode_forced_reply("req-1", {"t": MSG_FORCED, "r": "req-1", "f": 7}) == (
        7,
        False,
        False,
    )


def test_late_reply_after_timeout_is_dropped_before_it_can_poison_reentered_step():
    channel = TeacherChannel("tcp://127.0.0.1:1", worker_id="test-teacher", timeout_ms=1)
    key = ("req-late", MSG_FORCED, 0)
    late_reply = {"t": MSG_FORCED, "r": "req-late", "s": 0, "f": 7}

    with channel._pending_lock:
        channel._remember_timeout_key_locked(key)
        late_after_timeout_ms = channel._consume_recent_timeout_key_locked(key)
    assert late_after_timeout_ms is not None

    channel._late_after_timeout_log_count += 1

    assert key not in channel._unmatched
    channel._sock = _FakeSocket()
    slot = channel._send_async_with_key(key, "req-late", b"payload")
    assert slot.reply is None
    assert slot.event.is_set() is False
    assert late_reply not in channel._unmatched.get(key, [])



def test_no_recv_thread_wait_slot_can_receive_reply_without_background_thread(monkeypatch):
    monkeypatch.setenv("TGSOPD_STRICT_NO_RECV_THREAD", "1")
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student", timeout_ms=50)
    channel._sock = _PollingFakeSocket()
    channel._connected = True
    channel._start_recv_thread = False
    monkeypatch.delattr(_zmq, "Poller", raising=False)
    key = ("req-sync", MSG_TOP_K, 0)
    channel._sock.inbound.append(encode_topk_reply("req-sync", [11], [-0.1], 0))
    slot = channel._send_async_with_key(key, "req-sync", b"payload")

    reply = channel._wait_slot(key, slot, req_id="req-sync")

    assert reply == {"t": MSG_TOP_K, "r": "req-sync", "s": 0, "i": [11], "p": [-0.1]}
    assert channel._sock.sent == [b"payload"]
    assert channel._pending == {}


def test_background_recv_loop_avoids_poller_native_path(monkeypatch):
    import relax.algorithms.tgsopd.channel as channel_module

    class _CrashingPoller:
        def __init__(self):
            raise AssertionError("background recv loop must not instantiate zmq.Poller")

    monkeypatch.setattr(channel_module.zmq, "Poller", _CrashingPoller, raising=False)
    channel = StudentChannel("tcp://127.0.0.1:1", worker_id="test-student", timeout_ms=50)
    channel._sock = _PollingFakeSocket()
    channel._sock.inbound.append(encode_topk_reply("req-bg", [11], [-0.1], 0))
    dispatched = []

    def dispatch_once(msg):
        dispatched.append(msg)
        channel._stop_flag.set()
        return True

    channel._dispatch_reply = dispatch_once

    channel._recv_loop()

    assert dispatched == [{"t": MSG_TOP_K, "r": "req-bg", "s": 0, "i": [11], "p": [-0.1]}]


def test_coordinator_late_old_teacher_step_does_not_regress_waiting_forced_step():
    coord = _RecordingCoordinator()

    coord._handle_teacher(b"teacher", decode_msg(encode_teacher_step("req-dup", [10], [-0.1], 0)))
    coord._handle_student(b"student", decode_msg(encode_student_step("req-dup", -1, 0)))
    coord._handle_student(b"student", decode_msg(encode_student_step("req-dup", 10, 1)))
    coord._handle_teacher(b"teacher", decode_msg(encode_teacher_step("req-dup", [11], [-0.2], 1)))

    state = coord._reqs["req-dup"]
    assert state.teacher_waiting is not None
    assert state.teacher_waiting.step == 1
    assert state.teacher_topk is None

    coord._handle_teacher(b"teacher-late", decode_msg(encode_teacher_step("req-dup", [10], [-0.1], 0)))

    state = coord._reqs["req-dup"]
    assert state.teacher_waiting is not None
    assert state.teacher_waiting.step == 1
    assert state.teacher_topk is None

    coord._handle_student(b"student", decode_msg(encode_student_step("req-dup", 11, 2)))

    assert any(sent[0] == b"teacher" and sent[1]["t"] == MSG_FORCED and sent[1]["s"] == 1 for sent in coord.sent)


def test_coordinator_late_old_student_step_does_not_regress_pending_student_step():
    coord = _RecordingCoordinator()

    coord._handle_student(b"student", decode_msg(encode_student_step("req-stale", -1, 1)))
    assert coord._reqs["req-stale"].pending_student.step == 1

    coord._handle_student(b"student-late", decode_msg(encode_student_step("req-stale", -1, 0)))

    state = coord._reqs["req-stale"]
    assert state.pending_student is not None
    assert state.pending_student.step == 1

    coord._handle_teacher(b"teacher", decode_msg(encode_teacher_step("req-stale", [11], [-0.2], 1)))

    assert any(sent[0] == b"student" and sent[1]["t"] == MSG_TOP_K and sent[1]["s"] == 1 for sent in coord.sent)


def test_legacy_lp_timeout_defaults_to_step_timeout_without_cap(monkeypatch):
    monkeypatch.setenv("TGSOPD_STEP_TIMEOUT_MS", "60000")
    monkeypatch.delenv("TGSOPD_LEGACY_LP_MAX_BLOCK_MS", raising=False)

    assert get_legacy_lp_step_timeout_ms() == 60000


def test_legacy_lp_timeout_explicit_cap_overrides_step_timeout(monkeypatch):
    monkeypatch.setenv("TGSOPD_STEP_TIMEOUT_MS", "60000")
    monkeypatch.setenv("TGSOPD_LEGACY_LP_MAX_BLOCK_MS", "5000")

    assert get_legacy_lp_step_timeout_ms() == 5000


def test_legacy_lp_timeout_cap_allows_shorter_step_timeout(monkeypatch):
    monkeypatch.setenv("TGSOPD_STEP_TIMEOUT_MS", "1200")
    monkeypatch.delenv("TGSOPD_LEGACY_LP_MAX_BLOCK_MS", raising=False)

    assert get_legacy_lp_step_timeout_ms() == 1200


def test_student_lp_topk_mask_keeps_only_teacher_candidates(monkeypatch):
    torch = pytest.importorskip("torch")
    _install_sglang_custom_logit_processor_stub(monkeypatch)
    from relax.algorithms.tgsopd.student_logit_processor import TGSOPDStudentLogitProcessor

    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])

    TGSOPDStudentLogitProcessor._mask_to_topk(logits, 0, [1], 3)

    assert torch.isneginf(logits[0, 0])
    assert logits[0, 1].item() == 1.0
    assert torch.isneginf(logits[0, 2])
    assert torch.isneginf(logits[0, 3])


def test_student_lp_force_eos_uses_default_zero_when_param_lacks_eos(monkeypatch):
    torch = pytest.importorskip("torch")
    _install_sglang_custom_logit_processor_stub(monkeypatch)
    from relax.algorithms.tgsopd.student_logit_processor import TGSOPDStudentLogitProcessor

    class _Req:
        output_ids = []

    class _Channel:
        def batch_exchange(self, items):
            return [TopKPayload(is_timeout=True)]

        def notify_eos(self, req_id):
            pass

    monkeypatch.setattr(TGSOPDStudentLogitProcessor, "_get_channel", classmethod(lambda cls: _Channel()))
    TGSOPDStudentLogitProcessor._eos_notified.clear()
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])

    TGSOPDStudentLogitProcessor()(logits, [{"tgsopd_req_id": "req-timeout", "__req__": _Req()}])

    assert logits[0, 0].item() == 0.0
    assert torch.isneginf(logits[0, 1])
    assert torch.isneginf(logits[0, 2])
    assert torch.isneginf(logits[0, 3])


def test_student_lp_row_level_timeout_masks_only_timeout_row(monkeypatch):
    torch = pytest.importorskip("torch")
    _install_sglang_custom_logit_processor_stub(monkeypatch)
    from relax.algorithms.tgsopd.student_logit_processor import TGSOPDStudentLogitProcessor

    class _Req:
        def __init__(self, output_ids):
            self.output_ids = output_ids

    class _Channel:
        def __init__(self):
            self.notified = []

        def batch_exchange(self, items):
            assert [item[0] for item in items] == ["req-ok", "req-timeout"]
            return [TopKPayload(top_k_ids=[1, 3], top_k_log_probs=[-0.1, -0.2]), TopKPayload(is_timeout=True)]

        def notify_eos(self, req_id):
            self.notified.append(req_id)

    ch = _Channel()
    monkeypatch.setattr(TGSOPDStudentLogitProcessor, "_get_channel", classmethod(lambda cls: ch))
    TGSOPDStudentLogitProcessor._eos_notified.clear()
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]])
    params = [
        {"tgsopd_req_id": "req-ok", "eos_token_id": 3, "__req__": _Req([])},
        {"tgsopd_req_id": "req-timeout", "eos_token_id": 3, "__req__": _Req([])},
    ]

    TGSOPDStudentLogitProcessor()(logits, params)

    assert torch.isneginf(logits[0, 0])
    assert logits[0, 1].item() == 1.0
    assert torch.isneginf(logits[0, 2])
    assert logits[0, 3].item() == 3.0
    assert torch.isneginf(logits[1, 0])
    assert torch.isneginf(logits[1, 1])
    assert torch.isneginf(logits[1, 2])
    assert logits[1, 3].item() == 0.0
    assert ch.notified == ["req-timeout"]


def test_student_lp_eos_token_request_notifies_and_skips_zmq_exchange(monkeypatch):
    torch = pytest.importorskip("torch")
    _install_sglang_custom_logit_processor_stub(monkeypatch)
    from relax.algorithms.tgsopd.student_logit_processor import TGSOPDStudentLogitProcessor

    class _Req:
        output_ids = [3]

    class _Channel:
        def __init__(self):
            self.notified = []

        def batch_exchange(self, items):
            raise AssertionError("EOS-token request must not re-enter strict ZMQ exchange")

        def notify_eos(self, req_id):
            self.notified.append(req_id)

    ch = _Channel()
    monkeypatch.setattr(TGSOPDStudentLogitProcessor, "_get_channel", classmethod(lambda cls: ch))
    TGSOPDStudentLogitProcessor._eos_notified.clear()
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])

    TGSOPDStudentLogitProcessor()(logits, [{"tgsopd_req_id": "req-eos", "eos_token_id": 3, "__req__": _Req()}])

    assert torch.isneginf(logits[0, 0])
    assert torch.isneginf(logits[0, 1])
    assert torch.isneginf(logits[0, 2])
    assert logits[0, 3].item() == 0.0
    assert ch.notified == ["req-eos"]
    assert "req-eos" in TGSOPDStudentLogitProcessor._eos_notified


def test_student_lp_terminal_request_forces_eos_without_zmq_exchange(monkeypatch):
    torch = pytest.importorskip("torch")
    _install_sglang_custom_logit_processor_stub(monkeypatch)
    from relax.algorithms.tgsopd.student_logit_processor import TGSOPDStudentLogitProcessor

    class _Req:
        output_ids = [1]

    class _Channel:
        def batch_exchange(self, items):
            raise AssertionError("terminal request must not re-enter strict ZMQ exchange")

    monkeypatch.setattr(TGSOPDStudentLogitProcessor, "_get_channel", classmethod(lambda cls: _Channel()))
    TGSOPDStudentLogitProcessor._eos_notified.clear()
    TGSOPDStudentLogitProcessor._eos_notified.add("req-terminal")
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])

    TGSOPDStudentLogitProcessor()(logits, [{"tgsopd_req_id": "req-terminal", "eos_token_id": 3, "__req__": _Req()}])

    assert torch.isneginf(logits[0, 0])
    assert torch.isneginf(logits[0, 1])
    assert torch.isneginf(logits[0, 2])
    assert logits[0, 3].item() == 0.0

    from relax.algorithms.tgsopd import teacher_fanout

    notifications = []

    def fake_notify(args, req_id):
        notifications.append(req_id)

    integration_module = types.ModuleType("relax.algorithms.tgsopd.sglang_integration")
    integration_module.is_tgsopd_legacy_mode = lambda args: True
    integration_module.notify_tgsopd_student_finished = fake_notify
    monkeypatch.setitem(sys.modules, "relax.algorithms.tgsopd.sglang_integration", integration_module)
    monkeypatch.setattr(teacher_fanout, "fanout_teacher_request", lambda *args, **kwargs: asyncio.sleep(0, result={}))

    class _Args:
        tgsopd_teacher_router_url = "http://teacher"
        tgsopd_teacher_drain_timeout_s = 1.0

    class _Sample:
        metadata = {"tgsopd_req_id": "req-teacher-first"}
        session_id = "unused"

    async def slow_student():
        await asyncio.sleep(0.01)
        return {"text": "student"}

    student_output, teacher_output = asyncio.run(
        teacher_fanout.generate_with_teacher_fanout(slow_student(), _Args(), _Sample(), {})
    )

    assert student_output == {"text": "student"}
    assert teacher_output == {}
    assert notifications == ["req-teacher-first", "req-teacher-first"]


def test_teacher_lp_clamps_per_request_step_jumps_without_advancing_duplicate_calls(monkeypatch):
    torch = pytest.importorskip("torch")
    _install_sglang_custom_logit_processor_stub(monkeypatch)
    from relax.algorithms.tgsopd.teacher_logit_processor import TGSOPDTeacherLogitProcessor

    class _Req:
        def __init__(self, output_ids):
            self.output_ids = output_ids

    class _Channel:
        def __init__(self):
            self.steps = []

        def batch_exchange(self, items):
            self.steps.extend(item[3] for item in items)
            return [(1, False, False)]

    ch = _Channel()
    monkeypatch.setattr(TGSOPDTeacherLogitProcessor, "_get_channel", classmethod(lambda cls: ch))
    if hasattr(TGSOPDTeacherLogitProcessor, "_strict_req_steps"):
        TGSOPDTeacherLogitProcessor._strict_req_steps.clear()
    processor = TGSOPDTeacherLogitProcessor()
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    params = {"tgsopd_req_id": "req-jump", "tgsopd_top_k": 2, "eos_token_id": 3}

    for output_ids in ([], [], [1], [1, 2, 3]):
        processor(logits.clone(), [dict(params, __req__=_Req(output_ids))])

    assert ch.steps == [0, 0, 1, 2]


def test_teacher_lp_row_level_timeout_forces_only_timeout_row(monkeypatch):
    torch = pytest.importorskip("torch")
    _install_sglang_custom_logit_processor_stub(monkeypatch)
    from relax.algorithms.tgsopd.teacher_logit_processor import TGSOPDTeacherLogitProcessor

    class _Req:
        output_ids = []

    class _Channel:
        def batch_exchange(self, items):
            assert [item[0] for item in items] == ["req-ok", "req-timeout"]
            return [(2, False, False), (-1, True, True)]

    monkeypatch.setattr(TGSOPDTeacherLogitProcessor, "_get_channel", classmethod(lambda cls: _Channel()))
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]])
    params = [
        {"tgsopd_req_id": "req-ok", "tgsopd_top_k": 2, "eos_token_id": 3, "__req__": _Req()},
        {"tgsopd_req_id": "req-timeout", "tgsopd_top_k": 2, "eos_token_id": 3, "__req__": _Req()},
    ]

    TGSOPDTeacherLogitProcessor()(logits, params)

    assert torch.isneginf(logits[0, 0])
    assert torch.isneginf(logits[0, 1])
    assert logits[0, 2].item() == 0.0
    assert torch.isneginf(logits[0, 3])
    assert torch.isneginf(logits[1, 0])
    assert torch.isneginf(logits[1, 1])
    assert torch.isneginf(logits[1, 2])
    assert logits[1, 3].item() == 0.0
