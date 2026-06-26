# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.utils.types import Sample


@pytest.mark.asyncio
async def test_generate_paired_decode_native_sends_one_request(monkeypatch):
    """Native backend sends exactly ONE /generate with max_new_tokens=4,
    tgsopd_paired_native=True, and custom_logit_processor."""
    from relax.algorithms.tgsopd import paired_decode_native_backend as backend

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
        return {
            "text": " A B C",
            "output_ids": [10, 11, 12],
            "meta_info": {
                "output_token_logprobs": [[-0.1, 10, " A"], [-0.2, 11, " B"], [-0.3, 12, " C"]],
                "finish_reason": {"type": "length"},
            },
        }

    monkeypatch.setattr(backend, "GenerateState", lambda args: FakeState())
    monkeypatch.setattr(backend, "post", fake_post)

    args = Namespace(
        hf_checkpoint="student",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="none",
        tgsopd_teacher_router_url="http://teacher:30010",
        tgsopd_top_k=16,
        tgsopd_step_timeout_ms=5000,
        eos_token_id=99,
    )
    sample = Sample(prompt="prompt", session_id="req-1", metadata={"tgsopd_req_id": "req-1"})

    result = await backend.generate_paired_decode_native_tgsopd(
        args, sample, {"max_new_tokens": 4, "temperature": 0.7}
    )

    assert len(calls) == 1

    url, payload, headers = calls[0]
    assert url == "http://127.0.0.1:30000/generate"

    sp = payload["sampling_params"]
    assert sp["max_new_tokens"] == 4
    assert sp["custom_params"]["tgsopd_paired_native"] is True
    assert sp["custom_params"]["tgsopd_teacher_url"] == "http://teacher:30010/generate"
    assert sp["custom_params"]["tgsopd_top_k"] == 16
    assert isinstance(payload["custom_logit_processor"], str)
    assert len(payload["custom_logit_processor"]) > 0

    assert result is sample
    assert sample.metadata["tgsopd_paired_decode"]["backend"] == "native_scheduler_paired"
    assert sample.tokens == [1, 2, 10, 11, 12]
