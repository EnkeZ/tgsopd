# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 与 SGLang 的集成 helper（最小侵入式 hook）。

为了让 :mod:`relax.backends.sglang.sglang_engine` 与
:mod:`relax.engine.rollout.sglang_rollout` 的改动最小化，本模块提供两个
注入函数：

- :func:`apply_tgsopd_server_args`: 在启动 SGLang server 前修改 ``server_args_dict``
  并设置环境变量，让 :class:`CustomLogitProcessor` 可用 + LP 进程能找到协调器。
- :func:`inject_tgsopd_payload`: 在构造 ``/generate`` payload 时按 role 注入
  ``custom_logit_processor`` 序列化字符串 + per-request ``custom_params``。

调用方式（最小侵入）::

    # sglang_engine.py: 在 _init_normal 调 launch_server_process 之前
    from relax.algorithms.tgsopd.sglang_integration import apply_tgsopd_server_args
    apply_tgsopd_server_args(server_args_dict, self.args, role="student")
    self.process = launch_server_process(ServerArgs(**server_args_dict))

    # sglang_rollout.py: 在构造完 payload 之后
    from relax.algorithms.tgsopd.sglang_integration import inject_tgsopd_payload
    inject_tgsopd_payload(payload, sampling_params, args, sample, role="student",
                          evaluation=evaluation)
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Server-side: 修改 ServerArgs + 注入环境变量
# ---------------------------------------------------------------------------
def _resolve_coord_endpoint(args) -> str:
    """决定使用哪个 ZMQ endpoint。"""
    explicit = getattr(args, "tgsopd_coord_endpoint", None)
    if explicit:
        return str(explicit)
    env_endpoint = os.environ.get("TGSOPD_COORD_ENDPOINT")
    if env_endpoint:
        return str(env_endpoint)
    port = os.environ.get("TGSOPD_COORD_PORT", "29555")
    return f"tcp://127.0.0.1:{port}"


def apply_tgsopd_server_args(
    server_args_dict: Dict[str, Any],
    args,
    role: str = "student",
) -> Dict[str, Any]:
    """如果启用 TGSOPD，则修改 server_args_dict 并设置环境变量。

    Args:
        server_args_dict: 即将传给 ``ServerArgs(**...)`` 的 dict。会被就地修改。
        args: Relax 全局 CLI args (Namespace)。
        role: ``"student"`` 或 ``"teacher"``，决定 worker 在协调器侧的注册角色。

    Returns:
        server_args_dict（已就地修改）。

    Side effects:
        设置环境变量 ``TGSOPD_COORD_ENDPOINT`` / ``TGSOPD_ROLE``。这些会被
        SGLang scheduler 子进程（通过 ``multiprocessing.Process(spawn)``）继承到，
        然后 LP 类在 ``_get_channel()`` 时读取。
    """
    if not getattr(args, "use_tgsopd", False) or is_tgsopd_native_mode(args):
        return server_args_dict

    endpoint = _resolve_coord_endpoint(args)
    timeout_ms = int(getattr(args, "tgsopd_step_timeout_ms", 5000))

    # 1. 启用 SGLang 的 CustomLogitProcessor 支持
    server_args_dict["enable_custom_logit_processor"] = True

    # 2. 注入环境变量（必须在 launch_server_process 之前设；spawn 模式子进程会继承）
    os.environ["TGSOPD_COORD_ENDPOINT"] = endpoint
    os.environ["TGSOPD_ROLE"] = role
    os.environ["TGSOPD_STEP_TIMEOUT_MS"] = str(timeout_ms)

    logger.warning(
        f"[TGSOPD] apply_tgsopd_server_args: role={role} endpoint={endpoint} "
        f"step_timeout_ms={timeout_ms} enable_custom_logit_processor=True"
    )
    return server_args_dict


def notify_tgsopd_student_finished(args, req_id: str) -> None:
    """After student generate completes, abort the paired teacher decode promptly."""
    if not getattr(args, "use_tgsopd", False) or not req_id:
        return
    from relax.algorithms.tgsopd.tgsopd_utils import notify_coordinator_eos

    notify_coordinator_eos(_resolve_coord_endpoint(args), str(req_id))


# ---------------------------------------------------------------------------
# Rollout-side: 注入 LP serialized str + per-request custom_params
# ---------------------------------------------------------------------------
def _build_request_id(sample, args) -> str:
    """从 Sample 构造 TGSOPD 配对 id。

    要求：教师和学生侧对同一个 prompt 必须用**同样的 id**。我们用
    ``sample.metadata['tgsopd_req_id']``——由学生 / 教师 Rollout 在生成
    Sample 时统一注入；如果还没有，则用 ``sample.session_id`` 或 sample.uid
    作 fallback。
    """
    rid = None
    if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
        rid = sample.metadata.get("tgsopd_req_id")
    if not rid:
        rid = getattr(sample, "session_id", None)
    if not rid:
        rid = getattr(sample, "uid", None) or getattr(sample, "id", None)
    if not rid:
        # 极端兜底：用对象 id（同一进程内唯一，但跨进程会出问题，不应到达）
        rid = f"sample_{id(sample)}"
    return str(rid)


def _get_eos_token_id(args, default: int = 0) -> int:
    """从 args 中取 eos_token_id（如果有的话）。"""
    return int(getattr(args, "eos_token_id", default) or default)


def _get_tgsopd_mode(args) -> str:
    return str(getattr(args, "tgsopd_mode", "legacy-zmq") or "legacy-zmq")


def is_tgsopd_legacy_mode(args) -> bool:
    return getattr(args, "use_tgsopd", False) and _get_tgsopd_mode(args) == "legacy-zmq"


def is_tgsopd_native_mode(args) -> bool:
    return getattr(args, "use_tgsopd", False) and _get_tgsopd_mode(args) == "native-sglang"


def _inject_native_tgsopd_payload(payload: Dict[str, Any], args) -> Dict[str, Any]:
    teacher_model_path = getattr(args, "tgsopd_teacher_load", None) or getattr(args, "opd_teacher_load", None)
    if not teacher_model_path:
        raise ValueError("native-sglang TGSOPD requires --tgsopd-teacher-load or --opd-teacher-load")

    payload["tgsopd"] = {
        "enabled": True,
        "mode": "native_sglang",
        "teacher_model_path": str(teacher_model_path),
        "top_k": int(getattr(args, "tgsopd_top_k", 32)),
        "teacher_temperature": float(getattr(args, "tgsopd_teacher_temperature", 1.0)),
        "require_same_tokenizer": True,
        "return_teacher_logprobs": True,
        "return_teacher_topk": True,
    }
    return payload


def inject_tgsopd_payload(
    payload: Dict[str, Any],
    sampling_params: Dict[str, Any],
    args,
    sample,
    role: str = "student",
    evaluation: bool = False,
) -> Dict[str, Any]:
    """如果启用 TGSOPD 且非 evaluation，往 payload 注入 LP + custom_params。

    Args:
        payload: 即将 POST 给 SGLang ``/generate`` 的 dict。会被就地修改。
        sampling_params: payload 内的 ``sampling_params`` dict。会被就地修改
            （加 ``custom_params``）。
        args: Relax 全局 CLI args (Namespace)。
        sample: Relax 的 :class:`Sample` 对象（用于取 req_id）。
        role: ``"student"`` 或 ``"teacher"``。教师模式下额外强制
            ``sampling_params.temperature=0`` + ``top_k=1`` 实现 forced sample。
        evaluation: 评估模式不注入 LP（评估时不需要教师约束）。

    Returns:
        payload（已就地修改）。
    """
    if not getattr(args, "use_tgsopd", False):
        return payload
    if evaluation:
        return payload
    if is_tgsopd_native_mode(args):
        if role != "student":
            raise ValueError("native-sglang TGSOPD payload is only injected on the student request")
        return _inject_native_tgsopd_payload(payload, args)

    req_id = _build_request_id(sample, args)
    if hasattr(sample, "metadata"):
        if sample.metadata is None:
            sample.metadata = {}
        if isinstance(sample.metadata, dict):
            sample.metadata["tgsopd_req_id"] = req_id

    # Router 可能丢弃 nested custom_params；顶层 rid 可由 SGLang Req patch 回填 tgsopd_req_id。
    payload["rid"] = req_id
    payload["routing_key"] = req_id

    # 延迟 import：只有真启用 TGSOPD 时才 import sglang 相关依赖
    if role == "student":
        from relax.algorithms.tgsopd.student_logit_processor import (
            TGSOPDStudentLogitProcessor,
        )

        lp_str = TGSOPDStudentLogitProcessor.to_str()
        custom_params = {
            "tgsopd_req_id": req_id,
            "eos_token_id": _get_eos_token_id(args),
        }
    elif role == "teacher":
        from relax.algorithms.tgsopd.teacher_logit_processor import (
            TGSOPDTeacherLogitProcessor,
        )

        lp_str = TGSOPDTeacherLogitProcessor.to_str()
        custom_params = {
            "tgsopd_req_id": req_id,
            "tgsopd_top_k": int(getattr(args, "tgsopd_top_k", 32)),
            "tgsopd_teacher_temperature": float(
                getattr(args, "tgsopd_teacher_temperature", 1.0)
            ),
            "eos_token_id": _get_eos_token_id(args),
        }
        # 教师 sampling 强制 greedy（配合 LP 的 forced sample）
        sampling_params["temperature"] = 0.0
        sampling_params["top_k"] = 1
        sampling_params["top_p"] = 1.0
    else:
        raise ValueError(f"Unknown TGSOPD role: {role!r} (expect 'student'/'teacher')")

    payload["custom_logit_processor"] = lp_str
    sampling_params["custom_params"] = custom_params
    return payload


# ---------------------------------------------------------------------------
# 协调器启动 helper（在 trainer / controller 启动前调用）
# ---------------------------------------------------------------------------
def spawn_tgsopd_coordinator_if_needed(args):
    """如果 TGSOPD 启用，自动 spawn 一个 detached Ray actor 跑协调器。

    建议在 trainer / controller 启动前调用一次。返回 actor handle，
    训练结束时调 ``ray.kill(handle)``。

    Returns:
        Ray actor handle 或 None（未启用时）。
    """
    if not is_tgsopd_legacy_mode(args):
        return None

    from relax.algorithms.tgsopd.coordinator import spawn_coordinator_ray

    endpoint = _resolve_coord_endpoint(args)
    handle = spawn_coordinator_ray(
        endpoint=endpoint,
        poll_timeout_ms=int(getattr(args, "tgsopd_coord_poll_timeout_ms", 50)),
        request_timeout_s=float(getattr(args, "tgsopd_coord_request_timeout_s", 600.0)),
    )
    logger.warning(f"[TGSOPD] coordinator spawned at {endpoint}")
    return handle
