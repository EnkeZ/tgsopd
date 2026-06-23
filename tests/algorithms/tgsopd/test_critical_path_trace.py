# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

from relax.algorithms.tgsopd.critical_path_trace import (
    aggregate_tgsopd_tail_metrics,
    finalize_sample_trace,
    new_sample_trace,
    record_chunk_trace,
    summarize_group_tail,
)


def test_record_chunk_trace_computes_stage_durations_and_sample_summary():
    trace = new_sample_trace(req_id="req-1", sample_index=3, started_at_ms=1000.0)

    record_chunk_trace(
        trace,
        chunk_id=0,
        start_step=0,
        worker_url="http://worker-a:30000",
        route_mode="direct_worker",
        draft_len=32,
        drafted_tokens=32,
        accepted_tokens=30,
        recovered=True,
        chunk_start_ms=1000.0,
        student_http_start_ms=1010.0,
        student_http_end_ms=1110.0,
        teacher_wait_start_ms=1115.0,
        teacher_wait_end_ms=1195.0,
        recovery_start_ms=1200.0,
        recovery_end_ms=1204.0,
        chunk_end_ms=1210.0,
        active_samples_at_start=6,
        active_samples_at_end=6,
    )
    record_chunk_trace(
        trace,
        chunk_id=1,
        start_step=31,
        worker_url="http://worker-a:30000",
        route_mode="direct_worker",
        draft_len=16,
        drafted_tokens=16,
        accepted_tokens=16,
        recovered=False,
        chunk_start_ms=1210.0,
        student_http_start_ms=1220.0,
        student_http_end_ms=1270.0,
        teacher_wait_start_ms=1270.0,
        teacher_wait_end_ms=1295.0,
        recovery_start_ms=None,
        recovery_end_ms=None,
        chunk_end_ms=1300.0,
        active_samples_at_start=2,
        active_samples_at_end=1,
    )

    summary = finalize_sample_trace(trace, completed_at_ms=1300.0)

    assert summary["req_id"] == "req-1"
    assert summary["sample_index"] == 3
    assert summary["chunks"] == 2
    assert summary["recovery_chunks"] == 1
    assert summary["sample_completion_ms"] == 300.0
    assert summary["student_http_ms_sum"] == 150.0
    assert summary["teacher_wait_ms_sum"] == 105.0
    assert summary["recovery_ms_sum"] == 4.0
    assert summary["tail_active_le_2_ms"] == 90.0
    assert summary["active_start_min"] == 2
    assert summary["active_start_max"] == 6
    assert summary["active_end_min"] == 1
    assert summary["active_end_max"] == 6
    assert summary["tail_active_le_2_chunks"] == 1
    assert summary["slowest_worker_url"] == "http://worker-a:30000"
    assert summary["chunk_traces"][0]["student_http_ms"] == 100.0
    assert summary["chunk_traces"][0]["teacher_wait_ms"] == 80.0
    assert summary["chunk_traces"][1]["recovery_ms"] == 0.0


def test_finalize_sample_trace_ignores_malformed_active_values():
    trace = new_sample_trace(req_id="req-malformed", sample_index=0, started_at_ms=0.0)

    class ChunkStub:
        def __init__(self, chunk):
            self.chunk = chunk

        def to_dict(self):
            return dict(self.chunk)

    trace.chunks.extend(
        [
            ChunkStub(
                {
                    "chunk_elapsed_ms": 10.0,
                    "active_samples_at_start": True,
                    "active_samples_at_end": False,
                }
            ),
            ChunkStub(
                {
                    "chunk_elapsed_ms": 20.0,
                    "active_samples_at_start": object(),
                    "active_samples_at_end": "bad",
                }
            ),
            ChunkStub(
                {
                    "chunk_elapsed_ms": 30.0,
                    "active_samples_at_start": 3,
                    "active_samples_at_end": "2",
                }
            ),
        ]
    )

    summary = finalize_sample_trace(trace, completed_at_ms=40.0)

    assert summary["active_start_min"] == 3
    assert summary["active_start_max"] == 3
    assert summary["active_end_min"] == 2
    assert summary["active_end_max"] == 2
    assert summary["tail_active_le_2_chunks"] == 1
    assert summary["tail_active_le_2_ms"] == 30.0


def test_aggregate_tgsopd_tail_metrics_ignores_malformed_sample_active_values():
    samples = [
        SimpleNamespace(
            metadata={
                "tgsopd_critical_path": {
                    "sample_index": 0,
                    "sample_completion_ms": 10.0,
                    "active_start_min": True,
                    "active_start_max": "bad",
                    "active_end_min": object(),
                    "active_end_max": False,
                    "tail_active_le_2_chunks": object(),
                    "tail_active_le_2_ms": 1.0,
                    "chunks": 1,
                    "recovery_chunks": 0,
                    "student_http_ms_sum": 2.0,
                    "teacher_wait_ms_sum": 3.0,
                    "slowest_worker_url": "",
                }
            }
        ),
        SimpleNamespace(
            metadata={
                "tgsopd_critical_path": {
                    "sample_index": 1,
                    "sample_completion_ms": 20.0,
                    "active_start_min": 4,
                    "active_start_max": 6,
                    "active_end_min": "3",
                    "active_end_max": 5,
                    "tail_active_le_2_chunks": 2,
                    "tail_active_le_2_ms": 4.0,
                    "chunks": 2,
                    "recovery_chunks": 0,
                    "student_http_ms_sum": 5.0,
                    "teacher_wait_ms_sum": 6.0,
                    "slowest_worker_url": "",
                }
            }
        ),
    ]

    metrics = aggregate_tgsopd_tail_metrics(samples)

    assert metrics["tgsopd_tail/active_start_min/min"] == 4
    assert metrics["tgsopd_tail/active_start_max/max"] == 6
    assert metrics["tgsopd_tail/active_end_min/min"] == 3
    assert metrics["tgsopd_tail/active_end_max/max"] == 5
    assert metrics["tgsopd_tail/tail_active_le_2_chunks/max"] == 2


def test_summarize_group_tail_uses_nearest_rank_percentiles_for_larger_groups():
    sample_summaries = [
        {
            "sample_index": index,
            "sample_completion_ms": float((index + 1) * 10),
            "chunks": 1,
            "recovery_chunks": 0,
            "tail_active_le_2_ms": 0.0,
            "student_http_ms_sum": 0.0,
            "teacher_wait_ms_sum": 0.0,
            "slowest_worker_url": "",
        }
        for index in range(10)
    ]

    summary = summarize_group_tail(sample_summaries)

    assert summary["tgsopd_tail/sample_done_ms/median"] == 50.0
    assert summary["tgsopd_tail/sample_done_ms/p90"] == 90.0
    assert summary["tgsopd_tail/sample_done_ms/max"] == 100.0
    assert summary["tgsopd_tail/last_minus_median_ms"] == 50.0


def test_summarize_group_tail_reports_percentiles_and_slowest_sample():
    sample_summaries = [
        {
            "req_id": "req-fast",
            "sample_index": 0,
            "sample_completion_ms": 100.0,
            "chunks": 4,
            "recovery_chunks": 0,
            "tail_active_le_2_ms": 0.0,
            "student_http_ms_sum": 40.0,
            "teacher_wait_ms_sum": 30.0,
            "slowest_worker_url": "http://worker-a:30000",
        },
        {
            "req_id": "req-mid",
            "sample_index": 1,
            "sample_completion_ms": 200.0,
            "chunks": 5,
            "recovery_chunks": 1,
            "tail_active_le_2_ms": 40.0,
            "student_http_ms_sum": 70.0,
            "teacher_wait_ms_sum": 60.0,
            "slowest_worker_url": "http://worker-b:30000",
        },
        {
            "req_id": "req-slow",
            "sample_index": 2,
            "sample_completion_ms": 500.0,
            "chunks": 9,
            "recovery_chunks": 3,
            "tail_active_le_2_ms": 260.0,
            "student_http_ms_sum": 240.0,
            "teacher_wait_ms_sum": 90.0,
            "slowest_worker_url": "http://worker-c:30000",
        },
    ]

    summary = summarize_group_tail(sample_summaries)

    assert summary == {
        "tgsopd_tail/sample_count": 3,
        "tgsopd_tail/sample_done_ms/median": 200.0,
        "tgsopd_tail/sample_done_ms/p90": 500.0,
        "tgsopd_tail/sample_done_ms/max": 500.0,
        "tgsopd_tail/last_minus_median_ms": 300.0,
        "tgsopd_tail/tail_active_le_2_ms/max": 260.0,
        "tgsopd_tail/active_start_min/min": 0,
        "tgsopd_tail/active_start_max/max": 0,
        "tgsopd_tail/active_end_min/min": 0,
        "tgsopd_tail/active_end_max/max": 0,
        "tgsopd_tail/tail_active_le_2_chunks/max": 0,
        "tgsopd_tail/slowest_sample_index": 2,
        "tgsopd_tail/slowest_sample_chunks": 9,
        "tgsopd_tail/slowest_sample_recovery_chunks": 3,
        "tgsopd_tail/slowest_worker_url_hash": "f3bd4a26",
        "tgsopd_tail/student_http_ms_sum/max": 240.0,
        "tgsopd_tail/teacher_wait_ms_sum/max": 90.0,
    }
