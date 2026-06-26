# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from relax.utils.types import Sample


def test_static_topk_logit_processor_masks_to_allowed_ids():
    from relax.algorithms.tgsopd.static_topk_logit_processor import TGSOPDStaticTopKLogitProcessor

    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])

    TGSOPDStaticTopKLogitProcessor()(logits, [{"tgsopd_allowed_token_ids": [1, 3], "eos_token_id": 3}])

    assert torch.isneginf(logits[0, 0])
    assert logits[0, 1].item() == 1.0
    assert torch.isneginf(logits[0, 2])
    assert logits[0, 3].item() == 3.0


def test_static_topk_logit_processor_fails_fast_without_allowed_ids():
    from relax.algorithms.tgsopd.static_topk_logit_processor import TGSOPDStaticTopKLogitProcessor

    logits = torch.tensor([[0.0, 1.0]])

    with pytest.raises(ValueError, match="tgsopd_allowed_token_ids"):
        TGSOPDStaticTopKLogitProcessor()(logits, [{"eos_token_id": 1}])


def test_extract_teacher_topk_supports_output_top_logprobs_pairs():
    from relax.algorithms.tgsopd.paired_decode_http_backend import _extract_teacher_topk

    teacher_output = {
        "meta_info": {
            "output_top_logprobs": [
                [[-0.1, 10, " A"], [-0.2, 11, " B"], [-0.3, 12, " C"]],
            ]
        }
    }

    top_k_ids, top_k_log_probs = _extract_teacher_topk(teacher_output, top_k=2)

    assert top_k_ids == [10, 11]
    assert top_k_log_probs == [-0.1, -0.2]


def test_extract_teacher_topk_supports_input_token_id_rows():
    from relax.algorithms.tgsopd.paired_decode_http_backend import _extract_teacher_topk

    teacher_output = {"meta_info": {"input_top_logprobs_token_ids": [[1, 2], [20, 21, 22]]}}

    top_k_ids, top_k_log_probs = _extract_teacher_topk(teacher_output, top_k=2)

    assert top_k_ids == [20, 21]
    assert top_k_log_probs is None


def test_paired_rid_fallback_round_trips_static_topk_params():
    from relax.algorithms.tgsopd.sglang_req_patch import decode_tgsopd_paired_rid, encode_tgsopd_paired_rid

    rid = encode_tgsopd_paired_rid("req-1", [10, 11], eos_token_id=99)

    assert decode_tgsopd_paired_rid(rid) == {
        "tgsopd_req_id": "req-1",
        "tgsopd_allowed_token_ids": [10, 11],
        "eos_token_id": 99,
    }


@pytest.mark.asyncio
async def test_generate_paired_decode_tgsopd_updates_sample_from_teacher_and_student(monkeypatch):
    from relax.algorithms.tgsopd import paired_decode_http_backend as backend

    calls = []

    class FakeTokenizer:
        eos_token_id = 99

        def encode(self, text, add_special_tokens=False):
            return {"prompt": [1, 2], " A": [10], " B": [11]}[text]

    class FakeState:
        tokenizer = FakeTokenizer()
        processor = None

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if "teacher" in url:
            return {
                "text": " A",
                "meta_info": {
                    "output_top_logprobs": [[[ -0.1, 10, " A"], [-0.2, 11, " B"]]],
                    "finish_reason": {"type": "length"},
                },
            }
        return {
            "text": " A",
            "meta_info": {
                "output_token_logprobs": [[-0.5, 10, " A"]],
                "finish_reason": {"type": "length"},
            },
        }

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="consistent_hashing",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_top_k=2,
        tgsopd_step_timeout_ms=1000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    result = await backend.generate_paired_decode_tgsopd(args, sample, {"max_new_tokens": 1, "temperature": 0.7})

    assert result is sample
    assert sample.tokens == [1, 2, 10]
    assert sample.rollout_tokens == [1, 2, 10]
    assert sample.response == " A"
    assert sample.response_length == 1
    assert sample.rollout_log_probs == [-0.5]
    assert sample.teacher_topk_token_ids == [[10, 11]]
    assert sample.teacher_log_probs == [-0.1]
    assert sample.metadata["tgsopd_paired_decode"]["backend"] == "http_strict"
    assert sample.metadata["tgsopd_paired_decode"]["accepted_token_ids"] == [10]
    assert calls[0][0] == "http://teacher:30010/generate"
    assert calls[1][0] == "http://127.0.0.1:30000/generate"
    assert calls[1][2] == {"X-SMG-Routing-Key": "req-1"}
    assert calls[1][1]["routing_key"] == "req-1"
    assert calls[1][1]["rid"].startswith("tgsopd-paired:")
    assert calls[1][1]["sampling_params"]["custom_params"]["tgsopd_allowed_token_ids"] == [10, 11]


@pytest.mark.asyncio
async def test_generate_paired_decode_tgsopd_rejects_student_token_outside_teacher_topk(monkeypatch):
    from relax.algorithms.tgsopd import paired_decode_http_backend as backend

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
        tgsopd_top_k=2,
        tgsopd_step_timeout_ms=1000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    with pytest.raises(ValueError, match="not in teacher top-k"):
        await backend.generate_paired_decode_tgsopd(args, sample, {"max_new_tokens": 1})


@pytest.mark.asyncio
async def test_generate_paired_decode_tgsopd_records_attribution_timing(monkeypatch):
    from relax.algorithms.tgsopd import paired_decode_http_backend as backend

    class FakeTokenizer:
        eos_token_id = 99

        def encode(self, text, add_special_tokens=False):
            return {"prompt": [1, 2], " A": [10]}[text]

    class FakeState:
        tokenizer = FakeTokenizer()
        processor = None

    times = iter([0.000, 0.001, 0.011, 0.011, 0.013, 0.013, 0.015, 0.015, 0.035, 0.035, 0.037, 0.037, 0.038, 0.038, 0.040, 0.040])

    async def fake_post(url, payload, headers=None):
        if "teacher" in url:
            return {"meta_info": {"output_top_logprobs": [[[-0.1, 10, " A"]]], "finish_reason": {"type": "length"}}}
        return {"text": " A", "meta_info": {"output_token_logprobs": [[-0.5, 10, " A"]], "finish_reason": {"type": "length"}}}

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)
    monkeypatch.setattr(backend.time, "perf_counter", lambda: next(times))

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="none",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_top_k=1,
        tgsopd_step_timeout_ms=1000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    result = await backend.generate_paired_decode_tgsopd(args, sample, {"max_new_tokens": 1})

    timing = result.metadata["tgsopd_paired_decode"]["timing"]
    assert timing["steps"] == 1
    assert timing["teacher_http_ms"] == pytest.approx(10.0)
    assert timing["teacher_topk_parse_ms"] == pytest.approx(2.0)
    assert timing["adapter_ms"] == pytest.approx(3.0)
    assert timing["student_http_ms"] == pytest.approx(20.0)
    assert timing["student_token_parse_ms"] == pytest.approx(2.0)
    assert timing["sample_update_ms"] == pytest.approx(2.0)
    assert timing["total_ms"] == pytest.approx(40.0)
    assert timing["teacher_http_ms_per_step"] == pytest.approx(10.0)
    assert timing["student_http_ms_per_step"] == pytest.approx(20.0)


def test_is_paired_native_request_true():
    from relax.algorithms.tgsopd.sglang_req_patch import is_paired_native_request

    class FakeSamplingParams:
        custom_params = {"tgsopd_paired_native": True}

    class FakeReq:
        sampling_params = FakeSamplingParams()

    assert is_paired_native_request(FakeReq()) is True


def test_is_paired_native_request_false_for_ordinary():
    from relax.algorithms.tgsopd.sglang_req_patch import is_paired_native_request

    class FakeSamplingParams:
        custom_params = {"tgsopd_allowed_token_ids": [1, 2]}

    class FakeReq:
        sampling_params = FakeSamplingParams()

    assert is_paired_native_request(FakeReq()) is False
