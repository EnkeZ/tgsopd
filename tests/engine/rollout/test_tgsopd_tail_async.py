# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.algorithms.tgsopd.critical_path_trace import aggregate_rollout_timing, aggregate_tgsopd_tail_metrics


class SampleStub:
    def __init__(self, metadata):
        self.metadata = metadata


class NoMetadataSampleStub:
    pass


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

    metrics = aggregate_tgsopd_tail_metrics(samples)

    assert metrics["tgsopd_tail/sample_count"] == 2
    assert metrics["tgsopd_tail/sample_done_ms/max"] == 450.0
    assert metrics["tgsopd_tail/last_minus_median_ms"] == 350.0
    assert metrics["tgsopd_tail/slowest_sample_index"] == 1
    assert metrics["tgsopd_tail/slowest_sample_chunks"] == 8
    assert metrics["tgsopd_tail/slowest_sample_recovery_chunks"] == 3


def test_aggregate_tgsopd_tail_metrics_skips_malformed_metadata():
    samples = [NoMetadataSampleStub(), SampleStub(None), SampleStub([]), SampleStub("metadata")]

    assert aggregate_tgsopd_tail_metrics(samples) == {}


def test_aggregate_tgsopd_tail_metrics_only_returns_numeric_values():
    samples = [
        SampleStub(
            {
                "tgsopd_critical_path": {
                    "sample_index": 0,
                    "sample_completion_ms": 100.0,
                    "chunks": 4,
                    "recovery_chunks": 0,
                    "slowest_worker_url": "http://worker-a:30000",
                }
            }
        )
    ]

    metrics = aggregate_tgsopd_tail_metrics(samples)

    assert "tgsopd_tail/slowest_worker_url_hash" not in metrics
    assert metrics
    assert all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in metrics.values())


def test_aggregate_rollout_timing_keeps_timing_metrics_without_tgsopd_metadata():
    samples = [
        SampleStub({"_timing": {"generate": 2.0, "post_generate": 4.0}}),
        SampleStub({"_timing": {"generate": 6.0, "post_generate": 8.0}}),
    ]

    metrics = aggregate_rollout_timing(samples, [1.0, 3.0])

    assert metrics["perf_detail/rollout/generate_time/mean"] == 4.0
    assert metrics["perf_detail/rollout/generate_time/max"] == 6.0
    assert metrics["perf_detail/rollout/post_generate_time/mean"] == 6.0
    assert metrics["perf_detail/rollout/post_generate_time/max"] == 8.0
    assert metrics["perf_detail/rollout/get_samples_time/total"] == 4.0
    assert metrics["perf_detail/rollout/get_samples_time/mean"] == 2.0
    assert not any(key.startswith("tgsopd_tail/") for key in metrics)
