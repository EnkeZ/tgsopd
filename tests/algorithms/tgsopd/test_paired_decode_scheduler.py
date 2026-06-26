# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.algorithms.tgsopd.paired_decode_scheduler import PairedDecodeScheduler


def test_blocked_row_does_not_block_ready_row():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")
    scheduler.add_request("B")
    scheduler.add_request("blocked")

    scheduler.mark_teacher_topk_ready("A", step=0, top_k_ids=[1, 2])
    scheduler.mark_teacher_topk_ready("B", step=0, top_k_ids=[3, 4])

    ready_ids = [state.req_id for state in scheduler.pop_ready_requests()]

    assert ready_ids == ["A", "B"]
    assert scheduler.get_state("blocked").status == "waiting_teacher"


def test_scheduler_returns_ready_rows_before_blocked_rows():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")
    scheduler.add_request("B")

    scheduler.mark_teacher_topk_ready("A", step=0, top_k_ids=[1, 2])
    assert [state.req_id for state in scheduler.pop_ready_requests()] == ["A"]

    scheduler.mark_student_token_ready("A", step=0, token_id=1)
    assert scheduler.get_state("A").status == "waiting_teacher"
    assert scheduler.get_state("A").step == 1

    scheduler.mark_teacher_topk_ready("B", step=0, top_k_ids=[3, 4])
    assert [state.req_id for state in scheduler.pop_ready_requests()] == ["B"]


def test_timeout_aborts_only_one_request():
    scheduler = PairedDecodeScheduler(step_timeout_ms=100)
    scheduler.add_request("A", now_ms=0)
    scheduler.add_request("B", now_ms=50)

    aborted = scheduler.tick(101)

    assert aborted == ["A"]
    assert scheduler.get_state("A").status == "aborted"
    assert scheduler.get_state("B").status == "waiting_teacher"

    scheduler.mark_teacher_topk_ready("B", step=0, top_k_ids=[3, 4], now_ms=102)
    assert [state.req_id for state in scheduler.pop_ready_requests()] == ["B"]


def test_stale_teacher_step_does_not_enqueue_ready_request():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")

    scheduler.mark_teacher_topk_ready("A", step=1, top_k_ids=[1, 2])

    assert scheduler.pop_ready_requests() == []
    assert scheduler.get_state("A").status == "waiting_teacher"


def test_pop_ready_requests_clears_current_ready_queue():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")

    scheduler.mark_teacher_topk_ready("A", step=0, top_k_ids=[1, 2])

    assert [state.req_id for state in scheduler.pop_ready_requests()] == ["A"]
    assert scheduler.pop_ready_requests() == []


def test_student_token_does_not_advance_before_teacher_topk_ready():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")

    scheduler.mark_student_token_ready("A", step=0, token_id=1)

    assert scheduler.get_state("A").step == 0
    assert scheduler.get_state("A").status == "waiting_teacher"


def test_aborted_and_finished_requests_do_not_reenter_ready_queue():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("aborted")
    scheduler.add_request("finished")

    scheduler.abort_request("aborted", reason="test")
    scheduler.finish_request("finished")
    scheduler.mark_teacher_topk_ready("aborted", step=0, top_k_ids=[1, 2])
    scheduler.mark_teacher_topk_ready("finished", step=0, top_k_ids=[3, 4])

    assert scheduler.pop_ready_requests() == []
    assert scheduler.get_state("aborted").status == "aborted"
    assert scheduler.get_state("finished").status == "finished"


def test_stale_ready_queue_entry_is_skipped_after_step_advances():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")

    scheduler.mark_teacher_topk_ready("A", step=0, top_k_ids=[1, 2])
    scheduler.mark_student_token_ready("A", step=0, token_id=1)
    scheduler.mark_teacher_topk_ready("A", step=1, top_k_ids=[3, 4])

    assert [state.req_id for state in scheduler.pop_ready_requests()] == ["A"]
    assert scheduler.pop_ready_requests() == []


def test_duplicate_request_id_is_rejected():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")

    with pytest.raises(ValueError, match="request already exists"):
        scheduler.add_request("A")


def test_teacher_topk_is_copied_and_log_prob_lengths_must_match():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")
    top_k_ids = [1, 2]
    top_k_log_probs = [-0.1, -0.2]

    scheduler.mark_teacher_topk_ready("A", step=0, top_k_ids=top_k_ids, top_k_log_probs=top_k_log_probs)
    top_k_ids.append(3)
    top_k_log_probs.append(-0.3)

    assert scheduler.get_state("A").teacher_topk == {"top_k_ids": [1, 2], "top_k_log_probs": [-0.1, -0.2]}

    scheduler.add_request("B")
    with pytest.raises(ValueError, match="same length"):
        scheduler.mark_teacher_topk_ready("B", step=0, top_k_ids=[1, 2], top_k_log_probs=[-0.1])


def test_student_token_must_be_in_teacher_topk():
    scheduler = PairedDecodeScheduler(step_timeout_ms=1000)
    scheduler.add_request("A")
    scheduler.mark_teacher_topk_ready("A", step=0, top_k_ids=[1, 2])

    with pytest.raises(ValueError, match="not in teacher top-k"):
        scheduler.mark_student_token_ready("A", step=0, token_id=3)

    assert scheduler.get_state("A").step == 0
    assert scheduler.get_state("A").status == "ready_student"
