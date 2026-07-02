# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 教师 fanout 机制（方案 A）。

工作模式:

教师 SGLang server 由**用户脚本独立启动**（与 Relax 原有 OPD-sglang 模式一致），
启动时必须：

1. 加 ``--enable-custom-logit-processor`` flag
2. 通过环境变量传 ``TGSOPD_COORD_ENDPOINT=<endpoint>`` 和 ``TGSOPD_ROLE=teacher``

学生 Rollout 端在 :func:`relax.engine.rollout.sglang_rollout.generate` 里，
对每个 prompt 调用 :func:`fanout_teacher_request` **并发**发一份相同的 prompt
请求给教师 router，触发教师 SGLang 在每个 step 跑 LP → 通过 ZMQ ROUTER 与
学生 LP 同步。

教师的 generate 返回结果（response text）会被**丢弃**（因为 top-K 已经通过
ZMQ 实时发给学生 LP）；但 fanout 必须 ``await``，否则学生提前完成会让教师
还在排队，下次 prompt 进来时教师 KV cache 状态错乱。

启动脚本示例:

::

    # 1. 启动 TGSOPD 协调器（由训练脚本前置 spawn 一个 Ray detached actor）
    #    见 :func:`relax.algorithms.tgsopd.sglang_integration.spawn_tgsopd_coordinator_if_needed`

    # 2. 启动教师 SGLang server（用户自己运维）
    TGSOPD_COORD_ENDPOINT=ipc:///tmp/tgsopd.sock \\
    TGSOPD_ROLE=teacher \\
    nohup python -m sglang.launch_server \\
        --model-path /root/Qwen3-4B \\
        --enable-custom-logit-processor \\
        --port 30010 ...

    # 3. 启动 Relax 训练（学生 rollout 会 fanout 到 teacher router）
    python3 relax/entrypoints/train.py \\
        --use-tgsopd \\
        --tgsopd-teacher-router-url http://127.0.0.1:30010 \\
        --tgsopd-coord-endpoint ipc:///tmp/tgsopd.sock \\
        ...
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
from typing import Any, Dict, Optional


logger = logging.getLogger(__name__)

_STRICT_FANOUT_SEMAPHORES: dict[int, asyncio.Semaphore] = {}


def _has_tgsopd_teacher_enabled(args) -> bool:
    """是否启用 legacy TGSOPD 且配置了教师 router URL。"""
    from relax.algorithms.tgsopd.sglang_integration import is_tgsopd_legacy_mode

    if not is_tgsopd_legacy_mode(args):
        return False
    url = getattr(args, "tgsopd_teacher_router_url", None)
    return bool(url)


def _strict_fanout_max_concurrency() -> int:
    """Strict per-token 默认串行化教师 fanout，避免多请求在教师 LP batch 内互等。"""
    raw = os.environ.get("TGSOPD_STRICT_TEACHER_FANOUT_MAX_CONCURRENCY", "1") or "1"
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "[TGSOPD][fanout] invalid TGSOPD_STRICT_TEACHER_FANOUT_MAX_CONCURRENCY=%r; using 1",
            raw,
        )
        return 1
    return max(1, value)


def _strict_fanout_semaphore(args) -> Optional[asyncio.Semaphore]:
    from relax.algorithms.tgsopd.sglang_integration import is_tgsopd_legacy_mode

    if not is_tgsopd_legacy_mode(args):
        return None
    max_concurrency = _strict_fanout_max_concurrency()
    if max_concurrency <= 0:
        return None
    sem = _STRICT_FANOUT_SEMAPHORES.get(max_concurrency)
    if sem is None:
        sem = asyncio.Semaphore(max_concurrency)
        _STRICT_FANOUT_SEMAPHORES[max_concurrency] = sem
    return sem


def build_teacher_payload(student_payload: Dict[str, Any], args, sample) -> Dict[str, Any]:
    """从学生 payload 派生教师 payload。

    教师 payload 与学生几乎相同（input_ids、max_new_tokens 一致），但：

    - ``sampling_params``：强制 ``temperature=0`` + ``top_k=1`` + ``top_p=1``
      （配合 :class:`TGSOPDTeacherLogitProcessor` 的 forced sample 机制）
    - ``custom_logit_processor``：使用教师 LP 类（不是学生 LP）
    - ``custom_params``：使用同样的 ``tgsopd_req_id``（**关键！配对前提**）
      + ``tgsopd_top_k`` / ``tgsopd_teacher_temperature``
    - ``return_logprob``: False（教师 logprob 已通过 ZMQ 发给学生侧）
    """
    # 深拷贝学生 payload + sampling_params，避免污染
    teacher_payload = copy.copy(student_payload)
    student_sp = student_payload.get("sampling_params", {})
    teacher_sp = copy.copy(student_sp)
    teacher_payload["sampling_params"] = teacher_sp

    # 教师**也**返回 logprob（用于下游 OPD KL loss 复用，参考 OPD-sglang 现有路径）
    # 即便 ZMQ 已经在 LP 内部把 top-K 实时发给了学生，OPD loss 仍然需要 teacher_log_probs
    # （取 input_token_logprobs，per-token full vocab log_softmax 结果）。
    teacher_payload["return_logprob"] = True
    # 教师不参与路由 replay
    teacher_payload.pop("return_routed_experts", None)

    # 通过 inject_tgsopd_payload 注入教师 LP + custom_params + 强制 greedy
    from relax.algorithms.tgsopd.sglang_integration import inject_tgsopd_payload

    inject_tgsopd_payload(
        teacher_payload,
        teacher_sp,
        args,
        sample,
        role="teacher",
        evaluation=False,
    )
    return teacher_payload


async def fanout_teacher_request(
    args,
    sample,
    student_payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """fire 一份与学生 payload 镜像的请求给教师 router。

    Args:
        args: Relax 全局 CLI args。
        sample: Relax Sample 对象。
        student_payload: 即将发给学生 router 的 payload（用于派生教师 payload）。
        headers: 透传给教师 router 的请求 headers（可选）。

    Returns:
        教师 generate 的响应 dict，或 None（未启用 / 教师 URL 缺失时）。
        调用方可以**丢弃**返回值（教师 top-K 已通过 ZMQ 实时发给学生 LP）。
    """
    if not _has_tgsopd_teacher_enabled(args):
        return None

    from relax.utils.http_utils import post

    teacher_url = args.tgsopd_teacher_router_url.rstrip("/") + "/generate"
    teacher_payload = build_teacher_payload(student_payload, args, sample)

    try:
        return await post(teacher_url, teacher_payload, headers=headers)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            f"[TGSOPD][fanout] teacher request to {teacher_url} failed: {e!r}. "
            f"This will force student LP to timeout & fallback to EOS for this sample."
        )
        return None


async def generate_with_teacher_fanout(
    student_post_coro,
    args,
    sample,
    student_payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
):
    """并发跑学生 + 教师 generate，返回 ``(student_output, teacher_output)``。

    学生完成后立即 ``notify_eos``，避免教师 LP 在学生已结束时逐步 30s 超时。
    """
    sem = _strict_fanout_semaphore(args)
    if sem is None:
        teacher_task = asyncio.ensure_future(fanout_teacher_request(args, sample, student_payload, headers))
    else:
        await sem.acquire()
        teacher_task = asyncio.ensure_future(fanout_teacher_request(args, sample, student_payload, headers))
    student_task = asyncio.ensure_future(student_post_coro)

    req_id = None
    if hasattr(sample, "metadata") and isinstance(sample.metadata, dict):
        req_id = sample.metadata.get("tgsopd_req_id")
    if not req_id:
        req_id = getattr(sample, "session_id", None)

    def notify_finished_once(reason: str) -> None:
        if not req_id:
            return
        from relax.algorithms.tgsopd.sglang_integration import notify_tgsopd_student_finished

        logger.warning(f"[TGSOPD][fanout] notify coordinator req={req_id} reason={reason}")
        notify_tgsopd_student_finished(args, str(req_id))

    try:
        done, _ = await asyncio.wait({student_task, teacher_task}, return_when=asyncio.FIRST_COMPLETED)
        if teacher_task in done and not student_task.done():
            # Strict per-token requires both sides to advance step-by-step. If the
            # teacher request terminates first, it will never publish the next
            # TOPK, so any pending student step must be aborted promptly instead
            # of waiting for the full LP timeout.
            notify_finished_once("teacher_finished_first")
        student_output = await student_task
    except Exception:
        if not teacher_task.done():
            teacher_task.cancel()
        if sem is not None:
            sem.release()
        raise

    notify_finished_once("student_finished")

    drain_s = float(getattr(args, "tgsopd_teacher_drain_timeout_s", 60.0))
    try:
        teacher_output = await asyncio.wait_for(teacher_task, timeout=drain_s)
    except asyncio.TimeoutError:
        logger.warning(f"[TGSOPD][fanout] teacher drain timeout ({drain_s}s) after student finished")
        teacher_task.cancel()
        teacher_output = None
    except asyncio.CancelledError:
        teacher_output = None
    finally:
        if sem is not None:
            sem.release()
    return student_output, teacher_output


def extract_teacher_data_to_sample(
    sample,
    teacher_output: Dict[str, Any],
    response_length: int,
    top_k: int = 0,
) -> None:
    """从教师 fanout 响应中抽取 ``teacher_log_probs`` / ``teacher_topk_token_ids`` 写到
    sample 上，复用 OPD 现有的 ``apply_opd_kl_to_advantages`` 路径。

    与 :func:`relax.engine.rollout.on_policy_distillation.fetch_teacher_log_probs`
    使用同样的字段抽取规则（``meta_info.input_token_logprobs`` per-token logp 列表
    的最后 ``response_length`` 个）。失败时打 warning 但**不**抛异常——会写 fallback
    placeholder 值，让 OPD KL loss 退化为 no-op。

    Args:
        sample: Relax Sample 对象，会被就地修改写 ``teacher_log_probs`` /
            ``teacher_topk_token_ids`` / ``metadata``。
        teacher_output: 教师 SGLang ``/generate`` 响应 dict。
        response_length: 学生采到的有效 response token 数（用于截尾）。
        top_k: ``opd_log_prob_top_k``；若 > 0 则同时抽取 top-K token ids。
    """
    if teacher_output is None:
        _set_fallback_teacher_data(sample, response_length, top_k, reason="fanout_returned_None")
        return

    if response_length <= 0:
        sample.teacher_log_probs = []
        sample.teacher_topk_token_ids = []
        return

    meta_info = teacher_output.get("meta_info") or {}
    token_logprobs = meta_info.get("input_token_logprobs")
    output_token_logprobs = meta_info.get("output_token_logprobs")
    if not token_logprobs and not output_token_logprobs:
        _set_fallback_teacher_data(
            sample,
            response_length,
            top_k,
            reason="missing meta_info input/output token logprobs in teacher response",
        )
        return

    try:
        if token_logprobs:
            # input_token_logprobs[0] 通常对应 prompt 起始 token（与 OPD 一致跳过第 0 个）
            all_log_probs = [float(item[0]) for item in token_logprobs[1:]]
        else:
            all_log_probs = []
        if len(all_log_probs) < response_length and output_token_logprobs:
            # TGSOPD fanout 是一次 teacher generate 请求；teacher LP 已强制 follow student token，
            # SGLang 在该路径通常把生成 token logprob 放在 output_token_logprobs。
            all_log_probs = [float(item[0]) for item in output_token_logprobs]
    except (TypeError, IndexError, ValueError) as e:
        _set_fallback_teacher_data(
            sample,
            response_length,
            top_k,
            reason=f"teacher token logprobs decode error: {type(e).__name__}: {e}",
        )
        return

    if len(all_log_probs) < response_length:
        _set_fallback_teacher_data(
            sample,
            response_length,
            top_k,
            reason=(f"teacher logprob length mismatch: got {len(all_log_probs)}, expected >= {response_length}"),
        )
        return

    sample.teacher_log_probs = all_log_probs[-response_length:]

    # top-K token ids 抽取（可选）
    if top_k > 0:
        sample.teacher_topk_token_ids = _extract_topk_ids(meta_info, response_length, top_k)
    else:
        sample.teacher_topk_token_ids = []


# ---------------------------------------------------------------------------
# 内部 helper
# ---------------------------------------------------------------------------
def _set_fallback_teacher_data(sample, response_length: int, top_k: int, reason: str):
    """教师数据抽取失败时的兜底：写空 logprobs，让 OPD KL loss 退化。"""
    # fallback 为零 logprob（reverse_kl ≈ -student_logp，OPD 系数会 cap 影响）
    sample.teacher_log_probs = [0.0] * max(response_length, 0)
    sample.teacher_topk_token_ids = [[0] * top_k for _ in range(response_length)] if top_k > 0 else []
    if sample.metadata is None:
        sample.metadata = {}
    sample.metadata["tgsopd_teacher_fallback"] = reason
    logger.warning(f"[TGSOPD][fanout] teacher data fallback: {reason}")


def _extract_topk_ids(meta_info: Dict[str, Any], response_length: int, top_k: int) -> list:
    """从 SGLang ``meta_info`` 抽 top-K token ids，结构与 OPD
    `_extract_teacher_topk_token_ids` 一致。

    SGLang `input_top_logprobs` 是 list[list[tuple]]，每个 tuple 形如 (logp,
    token_id, ...)。
    """
    top_logprobs = meta_info.get("input_top_logprobs")
    if not top_logprobs:
        return [[0] * top_k for _ in range(response_length)]
    try:
        # 跳过第 0 个（对应 prompt 起始）
        ids_per_step = []
        for step in top_logprobs[1:]:
            if step is None:
                ids_per_step.append([0] * top_k)
                continue
            row = [int(item[1]) for item in step[:top_k]]
            # 不足 top_k 时填 0
            if len(row) < top_k:
                row += [0] * (top_k - len(row))
            ids_per_step.append(row)
        return ids_per_step[-response_length:]
    except (TypeError, IndexError, ValueError):
        return [[0] * top_k for _ in range(response_length)]


# 便捷判断 helper，给 sglang_rollout 用
has_tgsopd_teacher = _has_tgsopd_teacher_enabled
