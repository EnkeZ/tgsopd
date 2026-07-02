# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
import types
from argparse import Namespace

import pytest

from relax.algorithms.tgsopd import zmq_draft_verify_generate as tgsopd_gen
from relax.algorithms.tgsopd.critical_path_trace import new_sample_trace, read_tgsopd_active_samples, record_chunk_trace
from relax.algorithms.tgsopd.zmq_draft_verify_generate import (
    finalize_tgsopd_critical_path_trace,
    generate_zmq_draft_verify_tgsopd,
)
from relax.utils.types import Sample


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
    assert stats["critical_path_active_start_min"] == 6
    assert stats["critical_path_active_start_max"] == 6
    assert stats["critical_path_active_end_min"] == 3
    assert stats["critical_path_active_end_max"] == 3
    assert stats["critical_path_tail_le2_chunks"] == 0
    assert stats["critical_path_slowest_worker_url_hash"] == "d362f432"


def test_finalize_tgsopd_critical_path_trace_initializes_missing_metadata():
    sample = Sample(metadata=None)
    stats = {}
    trace = new_sample_trace(req_id="req-none", sample_index=0, started_at_ms=10.0)

    finalize_tgsopd_critical_path_trace(sample, stats, trace, completed_at_ms=15.0)

    assert isinstance(sample.metadata, dict)
    assert sample.metadata["tgsopd_critical_path"]["req_id"] == "req-none"
    assert stats["critical_path_sample_completion_ms"] == 5.0


def test_finalize_tgsopd_critical_path_trace_exposes_compact_log_scalars():
    sample = type("SampleStub", (), {"metadata": {}})()
    stats = {}
    trace = new_sample_trace(req_id="req-tail", sample_index=5, started_at_ms=0.0)
    record_chunk_trace(
        trace,
        chunk_id=0,
        start_step=0,
        worker_url="http://worker-tail:30000",
        route_mode="direct_worker",
        draft_len=24,
        drafted_tokens=24,
        accepted_tokens=8,
        recovered=True,
        chunk_start_ms=0.0,
        student_http_start_ms=0.0,
        student_http_end_ms=210.0,
        teacher_wait_start_ms=210.0,
        teacher_wait_end_ms=310.0,
        recovery_start_ms=310.0,
        recovery_end_ms=312.0,
        chunk_end_ms=330.0,
        active_samples_at_start=2,
        active_samples_at_end=1,
    )

    finalize_tgsopd_critical_path_trace(sample, stats, trace, completed_at_ms=330.0)

    assert stats["critical_path_chunks"] == 1
    assert stats["critical_path_recovery_chunks"] == 1
    assert stats["critical_path_student_http_ms_sum"] == 210.0
    assert stats["critical_path_teacher_wait_ms_sum"] == 100.0
    assert stats["critical_path_active_start_min"] == 2
    assert stats["critical_path_active_start_max"] == 2
    assert stats["critical_path_active_end_min"] == 1
    assert stats["critical_path_active_end_max"] == 1
    assert stats["critical_path_tail_le2_chunks"] == 1


def test_finalize_tgsopd_critical_path_trace_attaches_straggler_summary():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    sample = type("SampleStub", (), {"metadata": {}})()
    stats = module.init_zmq_draft_stats(2)
    stats.update({"accepted_tokens": 2, "student_http_ms_sum": 20.0, "teacher_replay_ms_sum": 10.0})
    trace = new_sample_trace(req_id="req-straggler", sample_index=0, started_at_ms=0.0)
    record_chunk_trace(
        trace,
        chunk_id=0,
        start_step=0,
        worker_url="http://worker-a:30000",
        route_mode="direct_worker",
        draft_len=2,
        drafted_tokens=2,
        accepted_tokens=2,
        recovered=False,
        chunk_start_ms=0.0,
        student_http_start_ms=0.0,
        student_http_end_ms=20.0,
        teacher_wait_start_ms=20.0,
        teacher_wait_end_ms=30.0,
        recovery_start_ms=None,
        recovery_end_ms=None,
        chunk_end_ms=35.0,
        active_samples_at_start=6,
        active_samples_at_end=5,
    )

    module.finalize_tgsopd_critical_path_trace(sample, stats, trace, completed_at_ms=35.0)

    summary = sample.metadata["tgsopd_straggler_summary"]
    assert summary["cost_per_progress_token"] == pytest.approx(15.0)
    assert stats["straggler_cost_per_progress_token"] == pytest.approx(15.0)
    assert stats["straggler_slowest_chunk_id"] == 0


def test_read_tgsopd_active_samples_prefers_live_shared_state():
    sample = Sample(metadata={"tgsopd_active_samples": 5, "_tgsopd_group_active_state": {"active_samples": 2}})

    assert read_tgsopd_active_samples(sample) == 2


def test_read_tgsopd_active_samples_falls_back_to_scalar_metadata():
    sample = Sample(metadata={"tgsopd_active_samples": 4})

    assert read_tgsopd_active_samples(sample) == 4


def test_compute_json_payload_size_handles_basic_payload():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]

    assert module.compute_json_payload_size({"input_ids": [1, 2, 3]}) > 0
    assert module.compute_json_payload_size(None) == 0


def test_record_student_runtime_attribution_updates_compact_stats():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(4)
    route = module.StudentDraftGenerateRoute(
        url="http://worker-a:30000/generate",
        mode="direct_worker",
        worker_url="http://worker-a:30000",
        fallback_reason=None,
    )

    module.record_student_runtime_attribution(
        stats,
        route=route,
        payload={"input_ids": [1, 2, 3], "sampling_params": {"max_new_tokens": 4}},
        response={"output_ids": [4, 5], "meta_info": {"cached_tokens": 3, "prompt_tokens": 3}},
        response_parse_ms=1.5,
        input_ids_len=3,
        draft_len=4,
        returned_tokens=2,
        return_logprob=True,
    )

    assert stats["student_payload_bytes_sum"] > 0
    assert stats["student_response_bytes_sum"] > 0
    assert stats["student_response_parse_ms_sum"] == 1.5
    assert stats["student_input_ids_len_sum"] == 3
    assert stats["student_returned_tokens_sum"] == 2
    assert stats["student_return_logprob_chunks"] == 1
    assert stats["student_worker_hash"]
    assert stats["student_cached_tokens"] == 3
    assert stats["student_prompt_tokens"] == 3


def test_record_zmq_draft_latency_aggregates_teacher_attribution_metrics():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(4)

    module.record_zmq_draft_latency(
        stats,
        teacher_replay_ms=12.0,
        teacher_metrics={
            "teacher_payload_bytes": 100,
            "teacher_response_bytes": 200,
            "teacher_response_parse_ms": 3.5,
            "teacher_forced_replay_input_len": 9,
            "teacher_topk_rows": 4,
        },
    )

    assert stats["teacher_payload_bytes_sum"] == 100
    assert stats["teacher_response_bytes_sum"] == 200
    assert stats["teacher_response_parse_ms_sum"] == 3.5
    assert stats["teacher_forced_replay_input_len_sum"] == 9
    assert stats["teacher_topk_rows_sum"] == 4


def test_record_zmq_draft_latency_coerces_bad_teacher_attribution_metrics():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(4)

    module.record_zmq_draft_latency(
        stats,
        teacher_replay_ms=12.0,
        teacher_metrics={
            "teacher_payload_bytes": "100",
            "teacher_response_bytes": "bad",
            "teacher_response_parse_ms": "3.5",
            "teacher_forced_replay_input_len": None,
            "teacher_topk_rows": "4",
        },
    )

    assert stats["teacher_payload_bytes_sum"] == 100
    assert stats["teacher_response_bytes_sum"] == 0
    assert stats["teacher_response_parse_ms_sum"] == 3.5
    assert stats["teacher_forced_replay_input_len_sum"] == 0
    assert stats["teacher_topk_rows_sum"] == 4


def _tail_args(**overrides):
    values = {
        "tgsopd_zmq_draft_tail_aware_scheduler": True,
        "tgsopd_zmq_draft_tail_watch_chunks": 48,
        "tgsopd_zmq_draft_tail_chunks": 64,
        "tgsopd_zmq_draft_tail_severe_chunks": 80,
        "tgsopd_zmq_draft_tail_small_prefetch": 12,
        "tgsopd_zmq_draft_tail_medium_prefetch": 32,
        "tgsopd_zmq_draft_tail_fast_draft": 64,
    }
    values.update(overrides)
    return Namespace(**values)


def test_classify_tail_state_thresholds():
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=900, chunks=80)["tail_level"] == "none"
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=1024, chunks=48)["tail_level"] == "watch"
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=1024, chunks=64)["tail_level"] == "tail"
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=1536, chunks=80)["tail_level"] == "severe"
    assert tgsopd_gen.classify_tail_state(_tail_args(), generated_tokens=1200, chunks=96)["tail_level"] == "severe"


def test_classify_tail_state_disabled_is_none():
    state = tgsopd_gen.classify_tail_state(
        _tail_args(tgsopd_zmq_draft_tail_aware_scheduler=False), generated_tokens=2048, chunks=120
    )

    assert state["tail_aware_enabled"] is False
    assert state["tail_level"] == "none"
    assert state["tail_reason"] == "disabled"


def test_tail_aware_good_accept_boosts_draft_cap_and_allows_prefetch_when_base_prefetch_is_enabled():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(),
        tail_state={"tail_aware_enabled": True, "tail_level": "tail", "tail_reason": "chunks_tail"},
        risk_decision={"risk_level": "green", "prefetch_allowed": True, "draft_cap": None},
        next_draft_len=32,
        recent_accept_ratio=0.95,
        recent_recovery_chunks=0,
    )

    assert decision["tail_policy"] == "good_accept_fast"
    assert decision["draft_len"] == 64
    assert decision["prefetch_allowed"] is True
    assert decision["tail_draft_len_boosted"] is True


def test_tail_aware_good_accept_respects_disabled_base_prefetch():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(),
        tail_state={"tail_aware_enabled": True, "tail_level": "tail", "tail_reason": "chunks_tail"},
        risk_decision={"risk_level": "green", "prefetch_allowed": False, "draft_cap": None},
        next_draft_len=32,
        recent_accept_ratio=0.95,
        recent_recovery_chunks=0,
    )

    assert decision["tail_policy"] == "good_accept_fast"
    assert decision["draft_len"] == 64
    assert decision["prefetch_allowed"] is False
    assert decision["tail_draft_len_boosted"] is True


def test_tail_aware_red_tail_uses_small_draft_cap_without_enabling_disabled_prefetch():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(),
        tail_state={"tail_aware_enabled": True, "tail_level": "tail", "tail_reason": "chunks_tail"},
        risk_decision={"risk_level": "red", "prefetch_allowed": False, "draft_cap": 8},
        next_draft_len=48,
        recent_accept_ratio=0.50,
        recent_recovery_chunks=2,
    )

    assert decision["tail_policy"] == "red_small_prefetch"
    assert decision["draft_len"] == 12
    assert decision["prefetch_allowed"] is False
    assert decision["tail_small_prefetch"] is True


def test_tail_aware_watch_yellow_uses_medium_draft_cap_and_preserves_prefetch_decision():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(),
        tail_state={"tail_aware_enabled": True, "tail_level": "watch", "tail_reason": "chunks_watch"},
        risk_decision={"risk_level": "yellow", "prefetch_allowed": False, "draft_cap": 24},
        next_draft_len=48,
        recent_accept_ratio=0.75,
        recent_recovery_chunks=0,
    )

    assert decision["tail_policy"] == "yellow_medium_prefetch"
    assert decision["draft_len"] == 32
    assert decision["prefetch_allowed"] is False
    assert decision["tail_medium_prefetch"] is True


def test_tail_aware_disabled_preserves_existing_decision():
    decision = tgsopd_gen.resolve_tail_aware_scheduler_decision(
        args=_tail_args(tgsopd_zmq_draft_tail_aware_scheduler=False),
        tail_state={"tail_aware_enabled": False, "tail_level": "none", "tail_reason": "disabled"},
        risk_decision={"risk_level": "red", "prefetch_allowed": False, "draft_cap": 8},
        next_draft_len=24,
        recent_accept_ratio=0.25,
        recent_recovery_chunks=4,
    )

    assert decision["tail_policy"] == "disabled"
    assert decision["draft_len"] == 24
    assert decision["prefetch_allowed"] is False
    assert decision["tail_draft_len_boosted"] is False


def test_format_tgsopd_attribution_log_fields_includes_compact_phase0_fields():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(4)
    stats.update(
        {
            "student_payload_bytes_sum": 111,
            "student_response_bytes_sum": 222,
            "student_response_parse_ms_sum": 3.5,
            "student_input_ids_len_sum": 44,
            "student_returned_tokens_sum": 55,
            "student_worker_hash": "abcd1234",
            "teacher_payload_bytes_sum": 666,
            "teacher_response_bytes_sum": 777,
            "teacher_response_parse_ms_sum": 8.5,
            "teacher_forced_replay_input_len_sum": 99,
            "teacher_topk_rows_sum": 10,
            "straggler_cost_per_progress_token": 11.5,
            "straggler_slowest_chunk_id": 12,
            "straggler_slowest_chunk_route_mode": "direct_worker",
            "draft_len_last_accepted_per_call": 28,
            "draft_len_last_accept_ratio": 0.875,
            "draft_len_last_student_http_ms": 901.25,
            "draft_len_last_latency_backoff_ms": 800.0,
            "draft_len_last_latency_too_high": True,
        }
    )

    log_fields = module.format_tgsopd_attribution_log_fields(stats)

    for field in (
        "student_payload_bytes_sum=111",
        "student_response_bytes_sum=222",
        "student_response_parse_ms_sum=3.50",
        "student_input_ids_len_sum=44",
        "student_returned_tokens_sum=55",
        "student_worker_hash=abcd1234",
        "teacher_payload_bytes_sum=666",
        "teacher_response_bytes_sum=777",
        "teacher_response_parse_ms_sum=8.50",
        "teacher_forced_replay_input_len_sum=99",
        "teacher_topk_rows_sum=10",
        "straggler_cost_per_progress_token=11.50",
        "straggler_slowest_chunk_id=12",
        "straggler_slowest_chunk_route_mode=direct_worker",
        "draft_len_last_accepted_per_call=28",
        "draft_len_last_accept_ratio=0.875",
        "draft_len_last_student_http_ms=901.25",
        "draft_len_last_latency_backoff_ms=800.00",
        "draft_len_last_latency_too_high=1",
    ):
        assert field in log_fields


def test_format_tgsopd_attribution_log_fields_includes_direct_worker_route_metrics():
    stats = tgsopd_gen.init_zmq_draft_stats(draft_len=32)
    stats.update(
        {
            "student_direct_worker_route_reused_chunks": 4,
            "student_direct_worker_route_discovery_chunks": 3,
            "student_direct_worker_route_changed_chunks": 2,
            "student_direct_worker_route_fallback_chunks": 1,
        }
    )

    fields = tgsopd_gen.format_tgsopd_attribution_log_fields(stats)

    assert "student_direct_worker_route_reused_chunks=4" in fields
    assert "student_direct_worker_route_discovery_chunks=3" in fields
    assert "student_direct_worker_route_changed_chunks=2" in fields
    assert "student_direct_worker_route_fallback_chunks=1" in fields


def test_record_student_route_counts_direct_worker_reuse_and_change():
    stats = tgsopd_gen.init_zmq_draft_stats(draft_len=32)

    tgsopd_gen.record_student_route(
        stats,
        tgsopd_gen.StudentDraftGenerateRoute(
            url="http://worker-a:30000/generate", mode="direct_worker", worker_url="http://worker-a:30000"
        ),
    )
    tgsopd_gen.record_student_route(
        stats,
        tgsopd_gen.StudentDraftGenerateRoute(
            url="http://worker-a:30000/generate", mode="direct_worker", worker_url="http://worker-a:30000"
        ),
    )
    tgsopd_gen.record_student_route(
        stats,
        tgsopd_gen.StudentDraftGenerateRoute(
            url="http://worker-b:30000/generate", mode="direct_worker", worker_url="http://worker-b:30000"
        ),
    )
    tgsopd_gen.record_student_route(
        stats,
        tgsopd_gen.StudentDraftGenerateRoute(url="http://router:30000/generate", mode="router_fallback"),
    )

    assert stats["student_direct_worker_route_discovery_chunks"] == 1
    assert stats["student_direct_worker_route_reused_chunks"] == 1
    assert stats["student_direct_worker_route_changed_chunks"] == 1
    assert stats["student_direct_worker_route_fallback_chunks"] == 1


def test_format_tgsopd_attribution_log_fields_includes_tail_aware_fields():
    stats = tgsopd_gen.init_zmq_draft_stats(draft_len=32)
    stats.update(
        {
            "tail_aware_enabled": 1,
            "tail_level_last": "tail",
            "tail_policy_last": "good_accept_fast",
            "tail_watch_chunks": 2,
            "tail_tail_chunks": 3,
            "tail_severe_chunks": 1,
            "tail_good_accept_chunks": 4,
            "tail_recovery_limited_chunks": 5,
            "tail_draft_len_boosted_chunks": 6,
            "tail_small_prefetch_chunks": 7,
            "tail_medium_prefetch_chunks": 8,
            "tail_fast_prefetch_chunks": 9,
            "tail_prefetch_submitted_chunks": 10,
            "tail_prefetch_adopted_chunks": 11,
            "tail_prefetch_discarded_chunks": 12,
            "tail_prefetch_cancelled_chunks": 13,
            "tail_red_small_prefetch_chunks": 14,
            "tail_yellow_medium_prefetch_chunks": 15,
        }
    )

    fields = tgsopd_gen.format_tgsopd_attribution_log_fields(stats)

    assert "tail_aware_enabled=1" in fields
    assert "tail_level=tail" in fields
    assert "tail_policy=good_accept_fast" in fields
    assert "tail_tail_chunks=3" in fields
    assert "tail_severe_chunks=1" in fields
    assert "tail_draft_len_boosted_chunks=6" in fields
    assert "tail_red_small_prefetch_chunks=14" in fields


def test_update_tail_aware_scheduler_stats_counts_levels_and_policies():
    stats = tgsopd_gen.init_zmq_draft_stats(draft_len=32)
    decision = {
        "tail_level": "tail",
        "tail_policy": "red_small_prefetch",
        "tail_draft_len_boosted": False,
        "tail_small_prefetch": True,
        "tail_medium_prefetch": False,
        "tail_fast_prefetch": False,
        "tail_recovery_limited": True,
        "tail_good_accept": False,
    }

    tgsopd_gen.update_tail_aware_scheduler_stats(stats, decision)

    assert stats["tail_aware_enabled"] == 1
    assert stats["tail_level_last"] == "tail"
    assert stats["tail_policy_last"] == "red_small_prefetch"
    assert stats["tail_tail_chunks"] == 1
    assert stats["tail_small_prefetch_chunks"] == 1
    assert stats["tail_red_small_prefetch_chunks"] == 1
    assert stats["tail_recovery_limited_chunks"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("candidate_token_ids", "topk_rows", "expected_accepted", "expected_recovered"),
    [
        ([9], [[9]], 1, False),
        ([5], [[]], 0, True),
    ],
)
async def test_generate_records_terminal_eos_chunk_trace(
    monkeypatch,
    candidate_token_ids,
    topk_rows,
    expected_accepted,
    expected_recovered,
):
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]

    class TokenizerStub:
        def encode(self, text, add_special_tokens=False):
            return [1]

        def decode(self, token_ids, skip_special_tokens=True):
            return "decoded"

    hf_module = types.ModuleType("sglang.srt.utils.hf_transformers_utils")
    hf_module.get_tokenizer = lambda path: TokenizerStub()
    srt_utils_module = types.ModuleType("sglang.srt.utils")
    srt_utils_module.hf_transformers_utils = hf_module
    srt_module = types.ModuleType("sglang.srt")
    srt_module.utils = srt_utils_module
    sglang_module = types.ModuleType("sglang")
    sglang_module.srt = srt_module
    monkeypatch.setitem(sys.modules, "sglang", sglang_module)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_module)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", srt_utils_module)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.hf_transformers_utils", hf_module)

    http_module = types.ModuleType("relax.utils.http_utils")
    http_module.get = lambda *args, **kwargs: None
    http_module.post = lambda *args, **kwargs: None
    http_module.post_with_timing = lambda *args, **kwargs: (None, {})
    monkeypatch.setitem(sys.modules, "relax.utils.http_utils", http_module)

    class DraftTopkStub:
        metrics = {}

        def __init__(self, rows):
            self.top_k_ids_rows = rows

    class StudentChannelStub:
        def __init__(self, *args, **kwargs):
            pass

        def connect(self):
            pass

        def submit_draft(self, *args, **kwargs):
            return "handle"

        def wait_draft(self, handle):
            return DraftTopkStub(topk_rows)

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    channel_module = types.ModuleType("relax.algorithms.tgsopd.channel")
    channel_module.StudentChannel = StudentChannelStub
    monkeypatch.setitem(sys.modules, "relax.algorithms.tgsopd.channel", channel_module)

    async def build_draft(**kwargs):
        active_state["active_samples"] = 4
        return {
            "start_step": int(kwargs["start_step"]),
            "prefix_ids": list(kwargs["prefix_ids"]),
            "current_draft_len": 1,
            "candidate_token_ids": candidate_token_ids,
            "candidate_logprobs": [-0.1],
            "student_http_ms": 2.0,
            "student_parse_ms": 0.0,
            "student_logprob_parse_ms": 0.0,
            "student_draft_ms": 2.0,
            "_tgsopd_student_submit_start_ms": 1234.0,
            "_tgsopd_student_submit_end_ms": 1236.0,
            "handle": "handle",
            "draft_topk": None,
            "draft_error": None,
        }

    monkeypatch.setattr(module, "build_and_submit_student_draft", build_draft)

    async def resolve_route(*args, **kwargs):
        return module.StudentDraftGenerateRoute(url="http://student/generate", mode="router")

    async def resolve_session(*args, **kwargs):
        return None

    monkeypatch.setattr(module, "resolve_student_draft_generate_route", resolve_route)
    monkeypatch.setattr(module, "resolve_student_draft_stateful_session", resolve_session)

    args = Namespace(
        load="student-model",
        tgsopd_coord_endpoint="tcp://coord:5555",
        tgsopd_zmq_draft_len=1,
        tgsopd_zmq_draft_adaptive_min_len=1,
        tgsopd_zmq_draft_adaptive_max_len=1,
        tgsopd_zmq_draft_adaptive_step=1,
        tgsopd_zmq_draft_adaptive_policy="accept_ratio",
        tgsopd_zmq_draft_target_accepted_per_call=1,
        tgsopd_zmq_draft_latency_backoff_ms=800.0,
        tgsopd_zmq_draft_one_step_prefetch=False,
        tgsopd_step_timeout_ms=30000,
        eos_token_id=9,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
    )
    active_state = {"active_samples": 5}
    sample = Sample(
        prompt="p",
        tokens=[1],
        rollout_tokens=[1],
        metadata={"tgsopd_req_id": "req-eos", "_tgsopd_group_active_state": active_state},
    )

    result = await generate_zmq_draft_verify_tgsopd(args, sample, {"max_new_tokens": 1})

    trace_summary = result.metadata["tgsopd_critical_path"]
    assert trace_summary["chunks"] == 1
    assert trace_summary["chunk_traces"][0]["accepted_tokens"] == expected_accepted
    assert trace_summary["chunk_traces"][0]["recovered"] is expected_recovered
    assert trace_summary["chunk_traces"][0]["active_samples_at_start"] == 5
    assert trace_summary["chunk_traces"][0]["active_samples_at_end"] == 4


@pytest.mark.asyncio
async def test_generate_tail_aware_good_accept_tail_boosts_next_draft_len(monkeypatch):
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]

    class TokenizerStub:
        def encode(self, text, add_special_tokens=False):
            return [1]

        def decode(self, token_ids, skip_special_tokens=True):
            return "decoded"

    hf_module = types.ModuleType("sglang.srt.utils.hf_transformers_utils")
    hf_module.get_tokenizer = lambda path: TokenizerStub()
    srt_utils_module = types.ModuleType("sglang.srt.utils")
    srt_utils_module.hf_transformers_utils = hf_module
    srt_module = types.ModuleType("sglang.srt")
    srt_module.utils = srt_utils_module
    sglang_module = types.ModuleType("sglang")
    sglang_module.srt = srt_module
    monkeypatch.setitem(sys.modules, "sglang", sglang_module)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt_module)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", srt_utils_module)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.hf_transformers_utils", hf_module)

    http_module = types.ModuleType("relax.utils.http_utils")
    http_module.get = lambda *args, **kwargs: None
    http_module.post = lambda *args, **kwargs: None
    http_module.post_with_timing = lambda *args, **kwargs: (None, {})
    monkeypatch.setitem(sys.modules, "relax.utils.http_utils", http_module)

    first_tokens = list(range(100, 1124))
    submitted_draft_lengths = []

    class DraftTopkStub:
        metrics = {}

        def __init__(self, rows):
            self.top_k_ids_rows = rows

    class StudentChannelStub:
        def __init__(self, *args, **kwargs):
            pass

        def connect(self):
            pass

        def submit_draft(self, *args, **kwargs):
            return kwargs.get("start_step", 0)

        def wait_draft(self, handle):
            if handle == 0:
                return DraftTopkStub([[token] for token in first_tokens])
            return DraftTopkStub([[9]])

        def notify_eos(self, req_id):
            pass

        def close(self):
            pass

    channel_module = types.ModuleType("relax.algorithms.tgsopd.channel")
    channel_module.StudentChannel = StudentChannelStub
    monkeypatch.setitem(sys.modules, "relax.algorithms.tgsopd.channel", channel_module)

    async def build_draft(**kwargs):
        current_draft_len = int(kwargs["current_draft_len"])
        submitted_draft_lengths.append(current_draft_len)
        start_step = int(kwargs["start_step"])
        if start_step == 0:
            candidate_token_ids = first_tokens
        elif start_step == 1024:
            candidate_token_ids = [9]
        else:
            candidate_token_ids = []
        return {
            "start_step": start_step,
            "prefix_ids": list(kwargs["prefix_ids"]),
            "current_draft_len": current_draft_len,
            "candidate_token_ids": candidate_token_ids,
            "candidate_logprobs": [-0.1] * len(candidate_token_ids),
            "student_http_ms": 2.0,
            "student_parse_ms": 0.0,
            "student_logprob_parse_ms": 0.0,
            "student_draft_ms": 2.0,
            "_tgsopd_student_submit_start_ms": 1234.0,
            "_tgsopd_student_submit_end_ms": 1236.0,
            "handle": start_step,
            "draft_topk": None,
            "draft_error": None,
            "meta_info": {"output_token_logprobs": [(-0.1, token) for token in candidate_token_ids]},
        }

    async def resolve_route(*args, **kwargs):
        return module.StudentDraftGenerateRoute(url="http://student/generate", mode="router")

    async def resolve_session(*args, **kwargs):
        return None

    monkeypatch.setattr(module, "build_and_submit_student_draft", build_draft)
    monkeypatch.setattr(module, "resolve_student_draft_generate_route", resolve_route)
    monkeypatch.setattr(module, "resolve_student_draft_stateful_session", resolve_session)
    monkeypatch.setattr(module, "update_adaptive_draft_len_with_state", lambda *args, **kwargs: 32)

    args = Namespace(
        load="student-model",
        tgsopd_coord_endpoint="tcp://coord:5555",
        tgsopd_zmq_draft_len=32,
        tgsopd_zmq_draft_adaptive_min_len=1,
        tgsopd_zmq_draft_adaptive_max_len=64,
        tgsopd_zmq_draft_adaptive_step=1,
        tgsopd_zmq_draft_adaptive_policy="accepted_per_call",
        tgsopd_zmq_draft_target_accepted_per_call=24,
        tgsopd_zmq_draft_latency_backoff_ms=800.0,
        tgsopd_zmq_draft_one_step_prefetch=False,
        tgsopd_zmq_draft_risk_scheduler="off",
        tgsopd_zmq_draft_tail_aware_scheduler=True,
        tgsopd_zmq_draft_tail_watch_chunks=1,
        tgsopd_zmq_draft_tail_chunks=1,
        tgsopd_zmq_draft_tail_severe_chunks=80,
        tgsopd_zmq_draft_tail_small_prefetch=12,
        tgsopd_zmq_draft_tail_medium_prefetch=32,
        tgsopd_zmq_draft_tail_fast_draft=64,
        tgsopd_step_timeout_ms=30000,
        eos_token_id=9,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
    )
    sample = Sample(prompt="p", tokens=[1], rollout_tokens=[1], metadata={"tgsopd_req_id": "req-tail"})

    result = await generate_zmq_draft_verify_tgsopd(args, sample, {"max_new_tokens": 1088})

    stats = result.metadata["tgsopd_zmq_draft_verify"]
    assert submitted_draft_lengths == [32, 64]
    assert stats["tail_aware_enabled"] == 1
    assert stats["tail_policy_last"] == "good_accept_fast"
    assert stats["tail_draft_len_boosted_chunks"] == 1


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_returns_real_submit_timing():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]

    async def post_fn(url, payload, headers=None):
        return {"output_ids": [7], "meta_info": {}}

    draft_request = await module.build_and_submit_student_draft(
        args=Namespace(tgsopd_step_timeout_ms=30000),
        post_fn=post_fn,
        ch=object(),
        stats=module.init_zmq_draft_stats(1),
        student_url="http://student/generate",
        router_student_url="http://router/generate",
        student_route=module.StudentDraftGenerateRoute(url="http://student/generate", mode="router"),
        student_headers=None,
        req_id="req-timing",
        start_step=0,
        prefix_ids=[1],
        current_draft_len=1,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
        submit_to_teacher=False,
    )

    assert draft_request["_tgsopd_student_submit_start_ms"] > 0.0
    assert draft_request["_tgsopd_student_submit_end_ms"] >= draft_request["_tgsopd_student_submit_start_ms"]


@pytest.mark.asyncio
async def test_build_and_submit_student_draft_records_runtime_attribution():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(2)

    async def post_fn(url, payload, headers=None):
        return {
            "output_ids": [7, 8],
            "meta_info": {
                "cached_tokens": 4,
                "prompt_tokens": 6,
                "output_token_logprobs": [(-0.1, 7), (-0.2, 8)],
            },
        }

    draft_request = await module.build_and_submit_student_draft(
        args=Namespace(tgsopd_step_timeout_ms=30000),
        post_fn=post_fn,
        ch=object(),
        stats=stats,
        student_url="http://worker-a:30000/generate",
        router_student_url="http://router:30000/generate",
        student_route=module.StudentDraftGenerateRoute(
            url="http://worker-a:30000/generate",
            mode="direct_worker",
            worker_url="http://worker-a:30000",
        ),
        student_headers={"X-SMG-Routing-Key": "req-attr"},
        req_id="req-attr",
        start_step=0,
        prefix_ids=[1, 2, 3, 4],
        current_draft_len=2,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
        submit_to_teacher=False,
    )

    assert draft_request["candidate_token_ids"] == [7, 8]
    assert stats["student_payload_bytes_sum"] > 0
    assert stats["student_response_bytes_sum"] > 0
    assert stats["student_input_ids_len_sum"] == 4
    assert stats["student_returned_tokens_sum"] == 2
    assert stats["student_return_logprob_chunks"] == 1
    assert stats["student_cached_tokens"] == 4
    assert stats["student_prompt_tokens"] == 6


def test_build_tgsopd_straggler_summary_reports_cost_and_slowest_chunk():
    module = sys.modules["relax.algorithms.tgsopd.zmq_draft_verify_generate"]
    stats = module.init_zmq_draft_stats(4)
    stats.update(
        {
            "accepted_tokens": 5,
            "recovery_tokens": 1,
            "student_http_ms_sum": 120.0,
            "teacher_replay_ms_sum": 60.0,
            "student_response_parse_ms_sum": 4.0,
            "teacher_response_parse_ms_sum": 6.0,
            "recovery_ms_sum": 10.0,
            "chunks": 2,
            "recovery_chunks": 1,
        }
    )
    chunk_traces = [
        {
            "chunk_id": 0,
            "chunk_elapsed_ms": 20.0,
            "worker_url": "http://worker-a:30000",
            "route_mode": "direct_worker",
            "draft_len": 4,
            "recovered": False,
        },
        {
            "chunk_id": 1,
            "chunk_elapsed_ms": 90.0,
            "worker_url": "http://worker-b:30000",
            "route_mode": "direct_worker",
            "draft_len": 2,
            "recovered": True,
        },
    ]

    summary = module.build_tgsopd_straggler_summary(stats, chunk_traces)

    assert summary["progressed_tokens"] == 6
    assert summary["total_cost_ms"] == pytest.approx(200.0)
    assert summary["cost_per_progress_token"] == pytest.approx((120.0 + 60.0 + 4.0 + 6.0 + 10.0) / 6.0)
    assert summary["slowest_chunk_id"] == 1
    assert summary["slowest_chunk_route_mode"] == "direct_worker"
    assert summary["slowest_chunk_draft_len"] == 2
    assert summary["slowest_chunk_recovered"] is True
    assert summary["slowest_chunk_worker_hash"]
