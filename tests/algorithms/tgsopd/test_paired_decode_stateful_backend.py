# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.utils.types import Sample


def test_build_direct_student_step_payload_carries_static_topk_params():
    from relax.algorithms.tgsopd.paired_decode_stateful_backend import _build_direct_student_step_payload

    payload = _build_direct_student_step_payload(
        prefix_ids=[1, 2],
        sampling_params={"temperature": 0.7, "top_p": 0.9, "top_k": 50, "custom_params": {"keep": "yes"}},
        req_id="req-1",
        allowed_token_ids=[10, 11],
        eos_token_id=99,
    )

    assert payload["input_ids"] == [1, 2]
    assert payload["sampling_params"]["max_new_tokens"] == 1
    assert payload["sampling_params"]["top_k"] == -1
    assert payload["sampling_params"]["temperature"] == 0.7
    assert payload["sampling_params"]["custom_params"]["keep"] == "yes"
    assert payload["sampling_params"]["custom_params"]["tgsopd_req_id"] == "req-1"
    assert payload["sampling_params"]["custom_params"]["tgsopd_allowed_token_ids"] == [10, 11]
    assert payload["sampling_params"]["custom_params"]["eos_token_id"] == 99
    assert isinstance(payload["custom_logit_processor"], str)
    assert len(payload["custom_logit_processor"]) > 0
    assert payload["rid"].startswith("tgsopd-paired:")
    assert payload["routing_key"] == "req-1"
    assert payload["return_logprob"] is True
    # direct-worker payload has no session-specific keys
    assert "session_id" not in payload
    assert "fallback_to_generate" not in payload


@pytest.mark.asyncio
async def test_resolve_student_worker_url_prefers_sample_metadata():
    from relax.algorithms.tgsopd.paired_decode_stateful_backend import _resolve_student_worker_url

    args = Namespace(tgsopd_paired_student_worker_url="http://args-worker:30000")
    sample = Sample(prompt="prompt", metadata={"tgsopd_direct_worker_url": "http://sample-worker:30000/"})

    assert await _resolve_student_worker_url(args, sample, "req-1") == "http://sample-worker:30000"


@pytest.mark.asyncio
async def test_resolve_student_worker_url_falls_back_to_cli_arg():
    from relax.algorithms.tgsopd.paired_decode_stateful_backend import _resolve_student_worker_url

    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        tgsopd_paired_student_worker_url="http://cli-worker:30000",
    )
    sample = Sample(prompt="prompt", metadata={})

    assert await _resolve_student_worker_url(args, sample, "req-1") == "http://cli-worker:30000"


@pytest.mark.asyncio
async def test_generate_paired_decode_direct_tgsopd_updates_sample_direct_worker(monkeypatch):
    from relax.algorithms.tgsopd import paired_decode_stateful_backend as backend

    calls = []

    class FakeTokenizer:
        eos_token_id = 99

        def encode(self, text, add_special_tokens=False):
            return {"prompt": [1, 2], " A": [10]}[text]

    class FakeState:
        tokenizer = FakeTokenizer()
        processor = None

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if "teacher" in url:
            return {"meta_info": {"output_top_logprobs": [[[-0.1, 10, " A"]]], "finish_reason": {"type": "length"}}}
        # direct worker /generate returns standard SGLang response (not session-wrapped)
        return {"text": " A", "meta_info": {"output_token_logprobs": [[-0.5, 10, " A"]], "finish_reason": {"type": "length"}}}

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="none",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_paired_student_worker_url="http://student-worker:30000",
        tgsopd_top_k=1,
        tgsopd_step_timeout_ms=1000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    result = await backend.generate_paired_decode_direct_tgsopd(args, sample, {"max_new_tokens": 1, "temperature": 0.7})

    assert result is sample
    assert sample.tokens == [1, 2, 10]
    assert sample.rollout_tokens == [1, 2, 10]
    assert sample.response == " A"
    assert sample.rollout_log_probs == [-0.5]
    assert sample.teacher_topk_token_ids == [[10]]
    assert sample.teacher_log_probs == [-0.1]
    assert sample.metadata["tgsopd_paired_decode"]["backend"] == "direct_strict"
    assert sample.metadata["tgsopd_paired_decode"]["student_worker_url"] == "http://student-worker:30000"
    assert sample.metadata["tgsopd_paired_decode"]["timing"]["steps"] == 1
    # teacher → router, student → direct worker (no session API)
    assert [url for url, _, _ in calls] == [
        "http://teacher:30010/generate",
        "http://student-worker:30000/generate",
    ]


@pytest.mark.asyncio
async def test_generate_paired_decode_direct_tgsopd_rejects_student_token_outside_teacher_topk(monkeypatch):
    from relax.algorithms.tgsopd import paired_decode_stateful_backend as backend

    class FakeTokenizer:
        eos_token_id = 99

        def encode(self, text, add_special_tokens=False):
            return {"prompt": [1, 2], " X": [30]}[text]

    class FakeState:
        tokenizer = FakeTokenizer()
        processor = None

    async def fake_post(url, payload, headers=None):
        if "teacher" in url:
            return {"meta_info": {"output_top_logprobs": [[[-0.1, 10], [-0.2, 11]]]}}
        return {"text": " X", "meta_info": {"output_token_logprobs": [[-0.5, 30, " X"]]}}

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="none",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_paired_student_worker_url="http://student-worker:30000",
        tgsopd_top_k=2,
        tgsopd_step_timeout_ms=1000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    with pytest.raises(ValueError, match="not in teacher top-k"):
        await backend.generate_paired_decode_direct_tgsopd(args, sample, {"max_new_tokens": 1})
