# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.engine.rollout.sglang_rollout import _aggregate_tgsopd_tail_metrics


class SampleStub:
    def __init__(self, metadata):
        self.metadata = metadata


def test_aggregate_tgsopd_tail_metrics_reads_sample_metadata():
    samples = [
        SampleStub(
            {
                "tgsopd_critical_path": {
                    "req_id": "req-0",
                    "sample_index": 0,
                    "sample_completion_ms": 100.0,
                    "chunks": 4,
                    "recovery_chunks": 0,
                    "tail_active_le_2_ms": 0.0,
                    "student_http_ms_sum": 40.0,
                    "teacher_wait_ms_sum": 30.0,
                    "slowest_worker_url": "http://worker-a:30000",
                }
            }
        ),
        SampleStub(
            {
                "tgsopd_critical_path": {
                    "req_id": "req-1",
                    "sample_index": 1,
                    "sample_completion_ms": 450.0,
                    "chunks": 8,
                    "recovery_chunks": 3,
                    "tail_active_le_2_ms": 240.0,
                    "student_http_ms_sum": 220.0,
                    "teacher_wait_ms_sum": 80.0,
                    "slowest_worker_url": "http://worker-b:30000",
                }
            }
        ),
    ]

    metrics = _aggregate_tgsopd_tail_metrics(samples)

    assert metrics["tgsopd_tail/sample_count"] == 2
    assert metrics["tgsopd_tail/sample_done_ms/max"] == 450.0
    assert metrics["tgsopd_tail/last_minus_median_ms"] == 350.0
    assert metrics["tgsopd_tail/slowest_sample_index"] == 1
    assert metrics["tgsopd_tail/slowest_sample_chunks"] == 8
    assert metrics["tgsopd_tail/slowest_sample_recovery_chunks"] == 3
