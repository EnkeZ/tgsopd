# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from relax.engine.rollout import on_policy_distillation as opd
from relax.engine.rollout.on_policy_distillation import fetch_teacher_log_probs
from relax.utils.types import Sample


def _args():
    return SimpleNamespace(rm_url="http://teacher/generate", opd_log_prob_top_k=0, opd_teacher_timeout_s=1.0)


def _sample():
    return Sample(
        index=7,
        tokens=[101, 102, 103, 104],
        response_length=2,
        rollout_log_probs=[-0.11, -0.22],
    )


def test_teacher_request_exception_raises_without_rollout_logprob_fallback(monkeypatch, capsys):
    sample = _sample()

    async def fake_post(args, payload, session=None):
        raise ConnectionError("teacher unavailable")

    monkeypatch.setattr(opd, "_post_teacher_request_with_diagnostics", fake_post)

    with pytest.raises(RuntimeError, match="OPD teacher fetch failed"):
        asyncio.run(fetch_teacher_log_probs(_args(), sample, session=object()))

    captured = capsys.readouterr()
    assert "OPD teacher fetch failed" in captured.err
    assert "teacher request raised an exception" in captured.err
    assert "ConnectionError: teacher unavailable" in captured.err
    assert sample.teacher_log_probs is None
    assert sample.teacher_topk_token_ids is None
    assert sample.metadata == {}


def test_missing_teacher_input_logprobs_raises_without_rollout_logprob_fallback(monkeypatch):
    sample = _sample()

    async def fake_post(args, payload, session=None):
        return {"meta_info": {}}

    monkeypatch.setattr(opd, "_post_teacher_request_with_diagnostics", fake_post)

    with pytest.raises(RuntimeError, match="missing input_token_logprobs"):
        asyncio.run(fetch_teacher_log_probs(_args(), sample, session=object()))

    assert sample.teacher_log_probs is None
    assert sample.teacher_topk_token_ids is None
    assert sample.metadata == {}


def test_short_teacher_logprobs_raises_without_rollout_logprob_fallback(monkeypatch):
    sample = _sample()

    async def fake_post(args, payload, session=None):
        return {"meta_info": {"input_token_logprobs": [[0.0, 101]]}}

    monkeypatch.setattr(opd, "_post_teacher_request_with_diagnostics", fake_post)

    with pytest.raises(RuntimeError, match="Teacher log-prob length mismatch"):
        asyncio.run(fetch_teacher_log_probs(_args(), sample, session=object()))

    assert sample.teacher_log_probs is None
    assert sample.teacher_topk_token_ids is None
    assert sample.metadata == {}


def test_valid_teacher_response_populates_response_aligned_logprobs(monkeypatch):
    sample = _sample()

    async def fake_post(args, payload, session=None):
        return {
            "meta_info": {
                "input_token_logprobs": [
                    [0.0, 101],
                    [-1.0, 102],
                    [-2.0, 103],
                    [-3.0, 104],
                ]
            }
        }

    monkeypatch.setattr(opd, "_post_teacher_request_with_diagnostics", fake_post)

    asyncio.run(fetch_teacher_log_probs(_args(), sample, session=object()))

    assert sample.teacher_log_probs == [-2.0, -3.0]
    assert sample.teacher_topk_token_ids == []
    assert sample.metadata == {}
