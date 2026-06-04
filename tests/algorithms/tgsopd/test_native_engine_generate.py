from __future__ import annotations

import asyncio
from argparse import Namespace
from types import SimpleNamespace

import pytest

from relax.utils.types import Sample


class FakeTokenizer:
    def __init__(self):
        self.decoded: list[list[int]] = []

    def decode(self, token_ids, skip_special_tokens=True):
        self.decoded.append(list(token_ids))
        return "<decoded:" + ",".join(str(x) for x in token_ids) + ">"


class FakeTrace:
    def __init__(self, step, prefix_ids, teacher_topk_token_ids, sampled_token_id):
        self.step = step
        self.prefix_ids = prefix_ids
        self.teacher_topk_token_ids = teacher_topk_token_ids
        self.sampled_token_id = sampled_token_id
        self.teacher_generate_ms = 1.0
        self.student_generate_ms = 2.0


class FakeResult:
    prompt_ids = [10, 11]
    generated_ids = [220, 16]
    student_logprobs = [-1.2, -0.8]
    traces = [
        FakeTrace(0, [10, 11], [220, 5], 220),
        FakeTrace(1, [10, 11, 220], [16, 17], 16),
    ]
    total_tokens_per_second = 12.5


FAKE_ACTOR_RESULT_DICT = {
    "prompt_ids": [10, 11],
    "generated_ids": [220, 16],
    "student_logprobs": [-1.2, -0.8],
    "total_tokens_per_second": 12.5,
    "traces": [
        {
            "step": 0,
            "prefix_ids": [10, 11],
            "teacher_topk_token_ids": [220, 5],
            "sampled_token_id": 220,
            "student_logprob": -1.2,
            "teacher_generate_ms": 1.0,
            "student_generate_ms": 2.0,
        },
        {
            "step": 1,
            "prefix_ids": [10, 11, 220],
            "teacher_topk_token_ids": [16, 17],
            "sampled_token_id": 16,
            "student_logprob": -0.8,
            "teacher_generate_ms": 1.0,
            "student_generate_ms": 2.0,
        },
    ],
}


def _args(**overrides):
    values = dict(
        use_tgsopd=True,
        tgsopd_mode="native-sglang",
        tgsopd_top_k=16,
        tgsopd_teacher_load="/models/teacher",
        opd_teacher_load=None,
        tgsopd_teacher_temperature=1.0,
        tgsopd_native_mem_fraction_static=0.20,
        tgsopd_native_attention_backend="triton",
        tgsopd_native_sampling_backend="pytorch",
        tgsopd_native_moe_runner_backend="triton",
        tgsopd_native_fp8_gemm_runner_backend="triton",
        tgsopd_native_max_total_tokens=2048,
        tgsopd_native_teacher_gpu_id=0,
        tgsopd_native_student_gpu_id=0,
        eos_token_id=151643,
        load="/workspace/Qwen3-1.7B-Base",
    )
    values.update(overrides)
    return Namespace(**values)


# ---------------------------------------------------------------------------
# Pure helper tests (no Ray / actor needed)
# ---------------------------------------------------------------------------


def test_build_native_engine_config_uses_tgsopd_args():
    from relax.algorithms.tgsopd.native_engine_actor import _make_engine_config_dict

    config = _make_engine_config_dict(_args(), {"max_new_tokens": 3})

    assert config["mem_fraction_static"] == 0.20
    assert config["attention_backend"] == "triton"
    assert config["sampling_backend"] == "pytorch"
    assert config["moe_runner_backend"] == "triton"
    assert config["fp8_gemm_runner_backend"] == "triton"
    assert config["max_total_tokens"] == 2048


def test_resolve_teacher_model_path_prefers_tgsopd_teacher_load():
    from relax.algorithms.tgsopd.native_engine_generate import resolve_teacher_model_path

    assert resolve_teacher_model_path(_args(tgsopd_teacher_load="/teacher-a", opd_teacher_load="/teacher-b")) == "/teacher-a"
    assert resolve_teacher_model_path(_args(tgsopd_teacher_load=None, opd_teacher_load="/teacher-b")) == "/teacher-b"


def test_resolve_teacher_model_path_requires_teacher():
    from relax.algorithms.tgsopd.native_engine_generate import resolve_teacher_model_path

    with pytest.raises(ValueError, match="requires --tgsopd-teacher-load"):
        resolve_teacher_model_path(_args(tgsopd_teacher_load=None, opd_teacher_load=None))


def test_apply_paired_decode_result_updates_sample_tokens_text_and_metadata():
    from relax.algorithms.tgsopd.native_engine_generate import apply_paired_decode_result_to_sample

    sample = Sample(prompt="prompt", tokens=[10, 11], rollout_tokens=[10, 11], metadata={})
    tokenizer = FakeTokenizer()

    updated = apply_paired_decode_result_to_sample(sample, FakeResult(), tokenizer)

    assert updated is sample
    assert sample.tokens == [10, 11, 220, 16]
    assert sample.rollout_tokens == [10, 11, 220, 16]
    assert sample.response == "<decoded:220,16>"
    assert sample.response_length == 2
    assert sample.teacher_topk_token_ids == [[220, 5], [16, 17]]
    assert sample.rollout_log_probs == [-1.2, -0.8]
    assert sample.metadata["tgsopd_native"]["generated_ids"] == [220, 16]
    assert sample.metadata["tgsopd_native"]["total_tokens_per_second"] == 12.5


# ---------------------------------------------------------------------------
# Actor-based integration tests
# ---------------------------------------------------------------------------


class _RemoteCallable:
    """Simulates a Ray RemoteFunction returned by actor.method."""

    def __init__(self, result_dict, calls_list):
        self._result = result_dict
        self._calls = calls_list

    def remote(self, **kwargs):
        self._calls.append(kwargs)

        async def _fake_coro():
            return self._result

        return _fake_coro()


class _FakeActorHandle:
    """Simulates a Ray actor handle. ``actor.paired_decode`` returns a
    ``_RemoteCallable`` whose ``.remote(...)`` captures the call and
    returns an awaitable that resolves to *result_dict*."""

    def __init__(self, result_dict=None):
        self._result = result_dict or FAKE_ACTOR_RESULT_DICT
        self.calls: list[dict] = []

    @property
    def paired_decode(self):
        return _RemoteCallable(self._result, self.calls)


@pytest.mark.asyncio
async def test_generate_native_engine_tgsopd_calls_actor(monkeypatch):
    import relax.algorithms.tgsopd.native_engine_generate as module

    actor = _FakeActorHandle()

    def fake_get_or_create(teacher_model_path, student_model_path, engine_config, teacher_gpu_id=0, student_gpu_id=0):
        return actor

    monkeypatch.setattr(module, "_get_or_create_actor", fake_get_or_create)
    monkeypatch.setattr(
        "sglang.srt.utils.hf_transformers_utils.get_tokenizer",
        lambda _path: FakeTokenizer(),
    )

    sample = Sample(prompt="prompt", tokens=[10, 11], rollout_tokens=[10, 11], metadata={})
    updated = await module.generate_native_engine_tgsopd(
        _args(),
        sample,
        {"max_new_tokens": 2},
        evaluation=False,
    )

    assert updated.response_length == 2
    assert len(actor.calls) == 1
    call = actor.calls[0]
    assert call["prompt"] == "prompt"
    assert call["prompt_ids"] == [10, 11]
    assert call["top_k"] == 16
    assert call["max_new_tokens"] == 2
    assert call["eos_token_id"] == 151643


@pytest.mark.asyncio
async def test_generate_native_engine_tgsopd_rejects_evaluation():
    from relax.algorithms.tgsopd.native_engine_generate import generate_native_engine_tgsopd

    with pytest.raises(ValueError, match="does not support evaluation"):
        await generate_native_engine_tgsopd(_args(), Sample(prompt="p"), {"max_new_tokens": 1}, evaluation=True)


def test_tgsopd_native_engine_args_parse_defaults():
    import argparse

    from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments

    parser = argparse.ArgumentParser()
    add_tgsopd_arguments(parser)
    args = parser.parse_args([])

    assert args.tgsopd_native_mem_fraction_static == 0.20
    assert args.tgsopd_native_attention_backend == "triton"
    assert args.tgsopd_native_sampling_backend == "pytorch"
    assert args.tgsopd_native_moe_runner_backend == "triton"
    assert args.tgsopd_native_fp8_gemm_runner_backend == "triton"
    assert args.tgsopd_native_max_total_tokens == 2048
    assert args.tgsopd_native_teacher_gpu_id == 0
    assert args.tgsopd_native_student_gpu_id == 0


def test_native_engine_custom_generate_path_value():
    from relax.algorithms.tgsopd.native_engine_generate import NATIVE_ENGINE_GENERATE_FUNCTION_PATH

    assert NATIVE_ENGINE_GENERATE_FUNCTION_PATH == (
        "relax.algorithms.tgsopd.native_engine_generate.generate_native_engine_tgsopd"
    )


def test_actor_engine_config_includes_critical_flags():
    from relax.algorithms.tgsopd.native_engine_actor import _make_engine_config_dict

    config = _make_engine_config_dict(_args(), {"max_new_tokens": 5})

    assert config["tp_size"] == 1
    assert config["disable_radix_cache"] is True
    assert config["disable_flashinfer_autotune"] is True
    assert config["log_level"] == "warning"
    assert "mem_fraction_static" in config


def test_shutdown_actors_clears_cache(monkeypatch):
    import relax.algorithms.tgsopd.native_engine_generate as module

    monkeypatch.setattr(module.ray, "get", lambda *a, **kw: None)
    cache = {}
    monkeypatch.setattr(module, "_actor_cache", cache)

    shutdown_calls = []

    class _ShutdownHandle:
        def remote(self):
            shutdown_calls.append(1)

            async def _c():
                return None

            return _c()

    class FakeActor:
        @property
        def shutdown(self):
            return _ShutdownHandle()

    cache[("/a", "/b")] = FakeActor()
    cache[("/c", "/d")] = FakeActor()

    module._shutdown_actors()

    assert len(shutdown_calls) == 2
    assert len(cache) == 0


# ---------------------------------------------------------------------------
# GPU assignment tests
# ---------------------------------------------------------------------------


def test_resolve_native_engine_num_gpus_same_gpu_returns_1():
    from relax.algorithms.tgsopd.native_engine_actor import _resolve_native_engine_num_gpus

    assert _resolve_native_engine_num_gpus(0, 0) == 1
    assert _resolve_native_engine_num_gpus(2, 2) == 1


def test_resolve_native_engine_num_gpus_distinct_gpus_returns_2():
    from relax.algorithms.tgsopd.native_engine_actor import _resolve_native_engine_num_gpus

    assert _resolve_native_engine_num_gpus(0, 1) == 2
    assert _resolve_native_engine_num_gpus(3, 0) == 2


@pytest.mark.asyncio
async def test_generate_native_engine_tgsopd_passes_gpu_ids_to_actor(monkeypatch):
    import relax.algorithms.tgsopd.native_engine_generate as module

    actor = _FakeActorHandle()
    create_calls: list[dict] = []

    def fake_get_or_create(teacher_model_path, student_model_path, engine_config, teacher_gpu_id=0, student_gpu_id=0):
        create_calls.append({
            "teacher_gpu_id": teacher_gpu_id,
            "student_gpu_id": student_gpu_id,
        })
        return actor

    monkeypatch.setattr(module, "_get_or_create_actor", fake_get_or_create)
    monkeypatch.setattr(
        "sglang.srt.utils.hf_transformers_utils.get_tokenizer",
        lambda _path: FakeTokenizer(),
    )

    sample = Sample(prompt="prompt", tokens=[10, 11], rollout_tokens=[10, 11], metadata={})
    await module.generate_native_engine_tgsopd(
        _args(tgsopd_native_teacher_gpu_id=0, tgsopd_native_student_gpu_id=1),
        sample,
        {"max_new_tokens": 2},
        evaluation=False,
    )

    assert len(create_calls) == 1
    assert create_calls[0]["teacher_gpu_id"] == 0
    assert create_calls[0]["student_gpu_id"] == 1
