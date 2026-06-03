# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Curated SwanLab config / run metadata for Relax training runs."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional


def _basename(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    name = os.path.basename(str(path).rstrip("/"))
    if name.endswith(".jsonl"):
        name = name[: -len(".jsonl")]
    return name


def _pick(args, fields: tuple[str, ...]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in fields:
        if hasattr(args, key):
            val = getattr(args, key)
            if val is not None:
                out[key] = val
    return out


def _resolve_teacher_checkpoint(args) -> Optional[str]:
    for key in ("tgsopd_teacher_load", "opd_teacher_load"):
        path = getattr(args, key, None)
        if path:
            return str(path)
    env_path = os.environ.get("TEACHER_MODEL") or os.environ.get("RELAX_TEACHER_MODEL")
    return env_path


def _resolve_student_checkpoint(args) -> Optional[str]:
    path = getattr(args, "hf_checkpoint", None) or getattr(args, "ref_load", None)
    if path:
        return str(path)
    return os.environ.get("STUDENT_MODEL") or os.environ.get("RELAX_STUDENT_MODEL")


def build_swanlab_config(args) -> dict:
    """Structured hyperparameter snapshot for SwanLab ``config`` panel."""
    algorithm = "tgsopd" if getattr(args, "use_tgsopd", False) else "relax"
    if getattr(args, "use_opd", False) and algorithm == "tgsopd":
        algorithm = "tgsopd+opd"

    student_path = _resolve_student_checkpoint(args)
    teacher_path = _resolve_teacher_checkpoint(args)

    config: Dict[str, Any] = {
        "algorithm": algorithm,
        "models": {
            "student": _basename(student_path),
            "student_path": student_path,
            "teacher": _basename(teacher_path),
            "teacher_path": teacher_path,
            "ref_checkpoint": _basename(getattr(args, "ref_load", None)),
        },
        "data": {
            "train_prompt_data": _basename(getattr(args, "prompt_data", None)),
            "train_prompt_data_path": getattr(args, "prompt_data", None),
            "reward_type": getattr(args, "rm_type", None),
            "reward_key": getattr(args, "reward_key", None),
        },
        "tgsopd": _pick(
            args,
            (
                "use_tgsopd",
                "tgsopd_top_k",
                "tgsopd_teacher_temperature",
                "tgsopd_teacher_load",
                "tgsopd_coord_endpoint",
                "tgsopd_teacher_router_url",
                "tgsopd_step_timeout_ms",
                "tgsopd_coord_poll_timeout_ms",
                "tgsopd_coord_request_timeout_s",
            ),
        ),
        "opd": _pick(
            args,
            (
                "use_opd",
                "opd_type",
                "opd_kl_coef",
                "opd_log_prob_top_k",
                "rm_url",
            ),
        ),
        "training": _pick(
            args,
            (
                "num_rollout",
                "global_batch_size",
                "rollout_batch_size",
                "n_samples_per_prompt",
                "rollout_max_response_len",
                "rollout_temperature",
                "advantage_estimator",
                "lr",
                "weight_decay",
                "kl_loss_coef",
                "entropy_coef",
                "eps_clip",
                "eps_clip_high",
                "use_tis",
                "use_kl_loss",
                "kl_loss_type",
            ),
        ),
        "eval": _pick(
            args,
            (
                "eval_interval",
                "n_samples_per_eval_prompt",
                "eval_max_response_len",
                "eval_top_p",
                "skip_eval_before_train",
                "log_passrate",
            ),
        ),
        "hardware": {
            "student_gpus": os.environ.get("STUDENT_GPUS"),
            "num_gpus": os.environ.get("NUM_GPUS"),
            "teacher_tp": os.environ.get("TEACHER_TP"),
            "teacher_gpu_id": os.environ.get("TEACHER_GPU_ID"),
            "colocate": getattr(args, "colocate", None),
        },
        "rollout_backend": _pick(
            args,
            (
                "rollout_num_gpus_per_engine",
                "sglang_mem_fraction_static",
                "sglang_attention_backend",
            ),
        ),
        "parallelism": _pick(
            args,
            (
                "tensor_model_parallel_size",
                "pipeline_model_parallel_size",
                "context_parallel_size",
                "sequence_parallel",
            ),
        ),
    }

    slurm_job = os.environ.get("SLURM_JOB_ID")
    if slurm_job:
        config["env"] = {"SLURM_JOB_ID": slurm_job}

    return config


def build_swanlab_description(args) -> str:
    """One-line human-readable run summary for SwanLab UI."""
    student = _basename(_resolve_student_checkpoint(args)) or "student"
    teacher = _basename(_resolve_teacher_checkpoint(args)) or "teacher"
    data = _basename(getattr(args, "prompt_data", None)) or "data"
    algo = "TGSOPD"
    if getattr(args, "use_opd", False):
        algo += "+OPD"
    parts = [
        f"{algo}",
        f"student={student}",
        f"teacher={teacher}",
        f"data={data}",
        f"k={getattr(args, 'tgsopd_top_k', '?')}",
        f"lr={getattr(args, 'lr', '?')}",
        f"rbs={getattr(args, 'rollout_batch_size', '?')}",
        f"ns={getattr(args, 'n_samples_per_prompt', '?')}",
        f"gbs={getattr(args, 'global_batch_size', '?')}",
        f"max_resp={getattr(args, 'rollout_max_response_len', '?')}",
        f"T={getattr(args, 'rollout_temperature', '?')}",
        f"tch_T={getattr(args, 'tgsopd_teacher_temperature', '?')}",
        f"opd_kl={getattr(args, 'opd_kl_coef', '?')}",
    ]
    student_gpus = os.environ.get("STUDENT_GPUS")
    if student_gpus:
        parts.append(f"student_gpus={student_gpus}")
    return " | ".join(str(p) for p in parts)
