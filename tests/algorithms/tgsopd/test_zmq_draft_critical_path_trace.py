# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.algorithms.tgsopd.critical_path_trace import new_sample_trace, record_chunk_trace
from relax.algorithms.tgsopd.zmq_draft_verify_generate import finalize_tgsopd_critical_path_trace


def test_finalize_tgsopd_critical_path_trace_writes_sample_metadata_and_stats():
    sample = type("SampleStub", (), {"metadata": {}})()
    stats = {}
    trace = new_sample_trace(req_id="req-1", sample_index=2, started_at_ms=1000.0)
    record_chunk_trace(
        trace,
        chunk_id=0,
        start_step=0,
        worker_url="http://worker-a:30000",
        route_mode="direct_worker",
        draft_len=32,
        drafted_tokens=32,
        accepted_tokens=32,
        recovered=False,
        chunk_start_ms=1000.0,
        student_http_start_ms=1010.0,
        student_http_end_ms=1080.0,
        teacher_wait_start_ms=1080.0,
        teacher_wait_end_ms=1120.0,
        recovery_start_ms=None,
        recovery_end_ms=None,
        chunk_end_ms=1130.0,
        active_samples_at_start=6,
        active_samples_at_end=3,
    )

    finalize_tgsopd_critical_path_trace(sample, stats, trace, completed_at_ms=1130.0)

    summary = sample.metadata["tgsopd_critical_path"]
    assert summary["req_id"] == "req-1"
    assert summary["sample_index"] == 2
    assert summary["sample_completion_ms"] == 130.0
    assert summary["chunk_traces"][0]["student_http_ms"] == 70.0
    assert stats["critical_path_sample_completion_ms"] == 130.0
    assert stats["critical_path_tail_active_le_2_ms"] == 0.0
    assert stats["critical_path_slowest_worker_url_hash"] == "d362f432"
