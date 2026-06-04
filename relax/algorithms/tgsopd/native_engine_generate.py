# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Relax-side adapter from ``Sample`` → SGLang M3 native paired decode.

This module is wired as a custom generate function behind
``--tgsopd-mode native-sglang``.  Instead of creating SGLang engines
directly inside the rollout thread (which triggers "signal only works in
main thread" errors), it delegates to a dedicated :class:`TGSOPDNativeEngineActor`
Ray actor that owns the teacher and student engines in its own process.
"""

from __future__ import annotations

import os
from argparse import Namespace
from types import SimpleNamespace
from typing import Any

import ray

from relax.algorithms.tgsopd.native_engine_actor import (
    TGSOPDNativeEngineActor,
    _make_engine_config_dict,
)
from relax.utils.logging_utils import get_logger
from relax.utils.types import Sample

logger = get_logger(__name__)

NATIVE_ENGINE_GENERATE_FUNCTION_PATH = (
    "relax.algorithms.tgsopd.native_engine_generate.generate_native_engine_tgsopd"
)

# ---------------------------------------------------------------------------
# Actor cache (lazy init, reused across samples)
# ---------------------------------------------------------------------------

_actor_cache: dict[tuple[str, str], "ray.actor.ActorHandle"] = {}


def _actor_runtime_env() -> dict:
    """Build Ray runtime_env for the native engine actor.

    Ray worker processes do **not** inherit ``PYTHONPATH`` from the driver,
    so we must pass it explicitly.  Also work around flashinfer version
    mismatch warnings that become fatal in some configurations.
    """
    return {
        "env_vars": {
            "FLASHINFER_DISABLE_VERSION_CHECK": "1",
            "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        }
    }


def _get_or_create_actor(
    teacher_model_path: str,
    student_model_path: str,
    engine_config: dict[str, Any],
    teacher_gpu_id: int = 0,
    student_gpu_id: int = 0,
) -> "ray.actor.ActorHandle":
    from relax.algorithms.tgsopd.native_engine_actor import _resolve_native_engine_num_gpus

    key = (teacher_model_path, student_model_path, teacher_gpu_id, student_gpu_id)
    if key not in _actor_cache:
        num_gpus = _resolve_native_engine_num_gpus(teacher_gpu_id, student_gpu_id)
        logger.info(
            "[TGSOPD][actor] creating native engine actor: "
            f"teacher={teacher_model_path} (GPU {teacher_gpu_id}), "
            f"student={student_model_path} (GPU {student_gpu_id}), "
            f"num_gpus={num_gpus}"
        )
        runtime_env = _actor_runtime_env()
        actor_cls = TGSOPDNativeEngineActor.options(
            num_gpus=num_gpus, runtime_env=runtime_env
        )
        actor = actor_cls.remote(
            teacher_model_path=teacher_model_path,
            student_model_path=student_model_path,
            engine_config=engine_config,
            teacher_gpu_id=teacher_gpu_id,
            student_gpu_id=student_gpu_id,
        )
        _actor_cache[key] = actor
    return _actor_cache[key]


def _shutdown_actors() -> None:
    """Best-effort shutdown of all cached native engine actors."""
    for key, actor in list(_actor_cache.items()):
        logger.info(f"[TGSOPD][actor] shutting down cached actor for {key}")
        try:
            ray.get(actor.shutdown.remote(), timeout=30)
        except Exception:
            logger.warning(f"[TGSOPD][actor] shutdown error for {key}", exc_info=True)
    _actor_cache.clear()


# ---------------------------------------------------------------------------
# Pure helpers (testable without Ray)
# ---------------------------------------------------------------------------


def resolve_teacher_model_path(args: Namespace) -> str:
    teacher_model_path = getattr(args, "tgsopd_teacher_load", None) or getattr(args, "opd_teacher_load", None)
    if not teacher_model_path:
        raise ValueError("native Engine TGSOPD requires --tgsopd-teacher-load or --opd-teacher-load")
    return str(teacher_model_path)


def resolve_student_model_path(args: Namespace) -> str:
    model_path = getattr(args, "load", None) or getattr(args, "model_path", None)
    if not model_path:
        return "/workspace/Qwen3-1.7B-Base"
    return str(model_path)


def apply_paired_decode_result_to_sample(sample: Sample, result: Any, tokenizer: Any) -> Sample:
    """Write native paired-decode output back into the Relax ``Sample``."""
    generated_ids = [int(x) for x in result.generated_ids]
    if not sample.tokens:
        sample.tokens = list(result.prompt_ids)
    if not sample.rollout_tokens:
        sample.rollout_tokens = list(result.prompt_ids)

    sample.tokens = list(sample.tokens) + generated_ids
    sample.rollout_tokens = list(sample.rollout_tokens) + generated_ids
    sample.response_length += len(generated_ids)
    sample.response += tokenizer.decode(generated_ids, skip_special_tokens=True)
    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.teacher_topk_token_ids = [list(trace.teacher_topk_token_ids) for trace in result.traces]
    sample.rollout_log_probs = list(result.student_logprobs)
    sample.metadata["tgsopd_native"] = {
        "generated_ids": generated_ids,
        "total_tokens_per_second": float(result.total_tokens_per_second),
        "steps": [
            {
                "step": int(trace.step),
                "sampled_token_id": int(trace.sampled_token_id),
                "teacher_topk_token_ids": list(trace.teacher_topk_token_ids),
                "teacher_generate_ms": float(trace.teacher_generate_ms),
                "student_generate_ms": float(trace.student_generate_ms),
            }
            for trace in result.traces
        ],
    }
    return sample


def apply_draft_replay_result_to_sample(sample: Sample, result: Any, tokenizer: Any) -> Sample:
    """Write native student-draft-replay output back into the Relax ``Sample``."""
    generated_ids = [int(x) for x in result.generated_ids]
    if not sample.tokens:
        sample.tokens = list(result.prompt_ids)
    if not sample.rollout_tokens:
        sample.rollout_tokens = list(result.prompt_ids)

    sample.tokens = list(sample.tokens) + generated_ids
    sample.rollout_tokens = list(sample.rollout_tokens) + generated_ids
    sample.response_length += len(generated_ids)
    sample.response += tokenizer.decode(generated_ids, skip_special_tokens=True)
    sample.rollout_log_probs = list(result.student_logprobs)
    sample.teacher_topk_token_ids = [list(row) for row in result.teacher_topk_token_ids]
    sample.metadata["tgsopd_native"] = {
        "mode": "student-draft-replay",
        "generated_ids": generated_ids,
        "total_tokens_per_second": float(result.total_tokens_per_second),
        "acceptance_rate": float(result.acceptance_rate),
        "drafted_tokens": int(result.drafted_tokens),
        "accepted_tokens": int(result.accepted_tokens),
        "recovery_tokens": int(result.recovery_tokens),
        "rejected_chunks": int(result.rejected_chunks),
        "teacher_replay_chunks": len(result.traces),
        "traces": [vars(trace) if hasattr(trace, "__dict__") else trace for trace in result.traces],
    }
    return sample


# ---------------------------------------------------------------------------
# Custom generate entrypoint
# ---------------------------------------------------------------------------


async def generate_native_engine_tgsopd(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    if evaluation:
        raise ValueError("native Engine TGSOPD custom generation does not support evaluation")
    if getattr(args, "tgsopd_mode", None) != "native-sglang":
        raise ValueError("generate_native_engine_tgsopd requires --tgsopd-mode native-sglang")

    teacher_model_path = resolve_teacher_model_path(args)
    student_model_path = resolve_student_model_path(args)

    prompt_ids = list(sample.rollout_tokens or sample.tokens or [])
    if not prompt_ids:
        from sglang.srt.utils.hf_transformers_utils import get_tokenizer
        tokenizer = get_tokenizer(student_model_path)
        prompt_text = str(sample.prompt)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    engine_config = _make_engine_config_dict(args, sampling_params)
    top_k = int(getattr(args, "tgsopd_top_k", 32))
    max_new_tokens = int(sampling_params.get("max_new_tokens", 1))
    eos_token_id = getattr(args, "eos_token_id", None)
    eos_token_id = int(eos_token_id) if eos_token_id is not None else None
    teacher_gpu_id = int(getattr(args, "tgsopd_native_teacher_gpu_id", 0))
    student_gpu_id = int(getattr(args, "tgsopd_native_student_gpu_id", 0))

    actor = _get_or_create_actor(
        teacher_model_path,
        student_model_path,
        engine_config,
        teacher_gpu_id=teacher_gpu_id,
        student_gpu_id=student_gpu_id,
    )
    decode_mode = str(getattr(args, "tgsopd_native_decode_mode", "strict"))
    if decode_mode == "strict":
        result_dict = await actor.paired_decode.remote(
            prompt=str(sample.prompt),
            prompt_ids=prompt_ids,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )
    elif decode_mode == "student-draft-replay":
        result_dict = await actor.student_draft_replay_decode.remote(
            prompt=str(sample.prompt),
            prompt_ids=prompt_ids,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            draft_temperature=float(sampling_params.get("temperature", 1.0)),
            draft_top_p=float(sampling_params.get("top_p", 1.0)),
            draft_top_k=int(sampling_params.get("top_k", -1)),
            student_draft_len=int(getattr(args, "tgsopd_native_student_draft_len", 4)),
        )
    else:
        raise ValueError(f"Unsupported native TGSOPD decode mode: {decode_mode}")

    from sglang.srt.utils.hf_transformers_utils import get_tokenizer

    tokenizer = get_tokenizer(student_model_path)
    if decode_mode == "student-draft-replay":
        traces = [SimpleNamespace(**t) for t in result_dict.get("traces", [])]
        result = SimpleNamespace(
            prompt_ids=result_dict["prompt_ids"],
            generated_ids=result_dict["generated_ids"],
            student_logprobs=result_dict.get("student_logprobs", []),
            teacher_topk_token_ids=result_dict.get("teacher_topk_token_ids", []),
            total_tokens_per_second=result_dict["total_tokens_per_second"],
            acceptance_rate=result_dict.get("acceptance_rate", 0.0),
            drafted_tokens=result_dict.get("drafted_tokens", 0),
            accepted_tokens=result_dict.get("accepted_tokens", 0),
            recovery_tokens=result_dict.get("recovery_tokens", 0),
            rejected_chunks=result_dict.get("rejected_chunks", 0),
            traces=traces,
        )
        return apply_draft_replay_result_to_sample(sample, result, tokenizer)

    # Wrap the dict in a SimpleNamespace so apply_paired_decode_result_to_sample
    # can access .generated_ids, .traces, .prompt_ids, etc.
    traces = [
        SimpleNamespace(**t) for t in result_dict.get("traces", [])
    ]
    result = SimpleNamespace(
        prompt_ids=result_dict["prompt_ids"],
        generated_ids=result_dict["generated_ids"],
        student_logprobs=result_dict.get("student_logprobs", []),
        total_tokens_per_second=result_dict["total_tokens_per_second"],
        traces=traces,
    )

    return apply_paired_decode_result_to_sample(sample, result, tokenizer)
