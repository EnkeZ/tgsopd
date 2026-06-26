# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.algorithms.tgsopd.paired_decode_adapter import PairedDecodeAdapter


def test_adapter_returns_only_rows_ready_for_student_decode():
    adapter = PairedDecodeAdapter(step_timeout_ms=100, now_ms=0)
    adapter.add_request("slow")
    adapter.add_request("ready")

    adapter.teacher_topk_ready("ready", step=0, top_k_ids=[10, 11], top_k_log_probs=[-0.1, -0.2], now_ms=3)

    work = adapter.pop_student_work()

    assert [item.req_id for item in work] == ["ready"]
    assert work[0].step == 0
    assert work[0].top_k_ids == [10, 11]
    assert work[0].top_k_log_probs == [-0.1, -0.2]
    assert adapter.get_state("slow").status == "waiting_teacher"
    assert adapter.get_state("ready").status == "ready_student"


def test_adapter_accepts_student_token_and_advances_to_next_teacher_step():
    adapter = PairedDecodeAdapter(step_timeout_ms=100, now_ms=0)
    adapter.add_request("req-1")
    adapter.teacher_topk_ready("req-1", step=0, top_k_ids=[20, 21], now_ms=1)
    work = adapter.pop_student_work()

    adapter.student_token_ready(work[0].req_id, step=work[0].step, token_id=21, now_ms=2)

    state = adapter.get_state("req-1")
    assert state.step == 1
    assert state.status == "waiting_teacher"
    assert state.last_student_token == 21
    assert state.teacher_topk is None
    assert adapter.pop_student_work() == []


def test_adapter_rejects_student_token_outside_teacher_topk():
    adapter = PairedDecodeAdapter(step_timeout_ms=100, now_ms=0)
    adapter.add_request("req-1")
    adapter.teacher_topk_ready("req-1", step=0, top_k_ids=[30, 31], now_ms=1)
    work = adapter.pop_student_work()

    with pytest.raises(ValueError, match="not in teacher top-k"):
        adapter.student_token_ready(work[0].req_id, step=work[0].step, token_id=32, now_ms=2)

    assert adapter.get_state("req-1").status == "ready_student"


def test_adapter_finish_and_abort_prevent_later_student_work():
    adapter = PairedDecodeAdapter(step_timeout_ms=100, now_ms=0)
    adapter.add_request("finished")
    adapter.add_request("aborted")

    adapter.finish_request("finished", now_ms=1)
    adapter.abort_request("aborted", reason="client_cancelled", now_ms=1)
    adapter.teacher_topk_ready("finished", step=0, top_k_ids=[40], now_ms=2)
    adapter.teacher_topk_ready("aborted", step=0, top_k_ids=[41], now_ms=2)

    assert adapter.pop_student_work() == []
    assert adapter.get_state("finished").status == "finished"
    assert adapter.get_state("aborted").status == "aborted"
    assert adapter.get_state("aborted").abort_reason == "client_cancelled"


def test_adapter_tick_aborts_only_timed_out_request():
    adapter = PairedDecodeAdapter(step_timeout_ms=10, now_ms=0)
    adapter.add_request("stale", now_ms=0)
    adapter.add_request("fresh", now_ms=8)

    aborted = adapter.tick(now_ms=11)

    assert aborted == ["stale"]
    assert adapter.get_state("stale").status == "aborted"
    assert adapter.get_state("stale").abort_reason == "timeout"
    assert adapter.get_state("fresh").status == "waiting_teacher"
