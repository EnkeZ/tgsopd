# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
import types
from argparse import Namespace

import pytest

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


def test_read_tgsopd_active_samples_prefers_live_shared_state():
    sample = Sample(metadata={"tgsopd_active_samples": 5, "_tgsopd_group_active_state": {"active_samples": 2}})

    assert read_tgsopd_active_samples(sample) == 2


def test_read_tgsopd_active_samples_falls_back_to_scalar_metadata():
    sample = Sample(metadata={"tgsopd_active_samples": 4})

    assert read_tgsopd_active_samples(sample) == 4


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
