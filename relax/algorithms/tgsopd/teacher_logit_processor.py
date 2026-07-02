# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 教师侧 ``CustomLogitProcessor``。

工作机制:

- 教师 SGLang server 启动时加 ``--enable-custom-logit-processor`` flag，并通过
  环境变量传 ``TGSOPD_COORD_ENDPOINT``。
- TeacherRollout component 在 ``/generate`` payload 中传 ``custom_logit_processor``
  = ``TGSOPDTeacherLogitProcessor.to_str()`` 以及 per-request ``custom_params``
  字典（含 ``tgsopd_req_id``、``tgsopd_top_k``、``tgsopd_teacher_temperature``）。
- 教师的 ``sampling_params`` **必须**设为 ``temperature=0``、``top_k=1``
  （或等价的 greedy 配置），配合本 LP 把整行 logits 替换为 ``forced_tok`` only，
  保证 SGLang 一定 sample 出对侧学生采到的 token。
- 每个 decode step，SGLang sampler 调用 ``__call__(logits, custom_param_list)``：

  1. 遍历 batch 内每个 request：从 ``__req__.output_ids`` 拿 step，
     计算 ``top_k_ids`` / ``top_k_log_probs``（基于 ``teacher_temperature``
     缩放后的全 vocab logsumexp 归一）
  2. 通过 :class:`~relax.algorithms.tgsopd.channel.TeacherChannel.batch_exchange`
     一次性发整批 ``(req_id, top_k_ids, top_k_log_probs, step)``，并阻塞拿回
     学生上一步采到的 forced_tok（或 abort 标志）
  3. 对每行 logits：

     - 收到 forced_tok：替换整行 logits 为 ``-inf``，``forced_tok`` 位置 ``0``
     - 收到 abort：替换为只允许 ``eos_token_id``

设计要点:

- 与学生 LP 一样必须**可被 dill 序列化**（HTTP 传给 SGLang scheduler 反序列化）
- 每个进程内只有一个 :class:`TeacherChannel` 实例（lazy init + lru_cache）
- top-K log_probs 是教师在**全 vocab softmax** 下的真实 log-prob，不做 K 维重归一化
  （重归一化在下游 :func:`compute_reward_weights` 中做，参考
  ``/loukang_data/opd/OPD/VERL_OPD_CODE_GUIDE.md`` §4.4）
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from relax.algorithms.tgsopd.tgsopd_utils import (
    get_legacy_lp_step_timeout_ms,
    resolve_eos_token_id,
    resolve_tgsopd_req_id,
)


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("TGSOPD_LOG_LEVEL", "WARN"))


_ENV_COORD_ENDPOINT = "TGSOPD_COORD_ENDPOINT"

# 教师 LP 的默认参数（可由 custom_params 覆盖）
_DEFAULT_TOP_K = 32
_DEFAULT_TEACHER_TEMPERATURE = 1.0


class TGSOPDTeacherLogitProcessor(CustomLogitProcessor):
    """教师侧 LP：每个 decode step 发布 top-K 并强制 sample 学生上一步的 token。

    用法（TeacherRollout 端）::

        from relax.algorithms.tgsopd.teacher_logit_processor import (
            TGSOPDTeacherLogitProcessor,
        )

        payload = {
            "input_ids": prompt_token_ids,
            "sampling_params": {
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "max_new_tokens": 7168,
                "custom_params": {
                    "tgsopd_req_id": "req_abc123",
                    "tgsopd_top_k": 32,
                    "tgsopd_teacher_temperature": 1.0,
                    "eos_token_id": tokenizer.eos_token_id,
                },
            },
            "return_logprob": False,
            "custom_logit_processor": TGSOPDTeacherLogitProcessor.to_str(),
        }
    """

    _channel = None
    _channel_lock = threading.Lock()
    _worker_id_counter = 0
    _profile_lock = threading.Lock()
    _profile_calls = 0
    _profile_rows = 0
    _profile_total_ms = 0.0
    _profile_topk_ms = 0.0
    _profile_exchange_ms = 0.0
    _profile_force_ms = 0.0
    _profile_buckets: Dict[Tuple[str, int], Dict[str, float]] = {}
    _strict_req_steps: Dict[str, int] = {}

    @classmethod
    def _profile_interval(cls) -> int:
        return int(os.environ.get("TGSOPD_LEGACY_LP_PROFILE_INTERVAL", "0") or 0)

    @classmethod
    def _record_profile(
        cls,
        *,
        bs: int,
        rows: int,
        vocab_size: int,
        topk_ms: float,
        exchange_ms: float,
        force_ms: float,
        total_ms: float,
        step_outcomes: Optional[List[Tuple[int, str, float]]] = None,
    ) -> None:
        interval = cls._profile_interval()
        if interval <= 0:
            return
        with cls._profile_lock:
            cls._profile_calls += 1
            cls._profile_rows += rows
            cls._profile_total_ms += total_ms
            cls._profile_topk_ms += topk_ms
            cls._profile_exchange_ms += exchange_ms
            cls._profile_force_ms += force_ms
            for step, outcome, exchange_row_ms in step_outcomes or []:
                key = (str(outcome), int(step))
                bucket = cls._profile_buckets.get(key)
                if bucket is None:
                    bucket = {"rows": 0.0, "exchange_ms": 0.0, "max_exchange_ms": 0.0}
                    cls._profile_buckets[key] = bucket
                bucket["rows"] += 1.0
                bucket["exchange_ms"] += max(0.0, float(exchange_row_ms))
                bucket["max_exchange_ms"] = max(bucket["max_exchange_ms"], max(0.0, float(exchange_row_ms)))
            if cls._profile_calls % interval != 0:
                return
            calls = cls._profile_calls
            denom = max(calls, 1)
            logger.warning(
                "[TGSOPD][teacher-lp][profile] calls=%s last_bs=%s last_vocab=%s avg_rows=%.2f "
                "avg_total_ms=%.3f avg_topk_ms=%.3f avg_exchange_ms=%.3f avg_force_ms=%.3f "
                "note=exchange_includes_waiting_for_student_next_step_forced_token",
                calls,
                bs,
                vocab_size,
                cls._profile_rows / denom,
                cls._profile_total_ms / denom,
                cls._profile_topk_ms / denom,
                cls._profile_exchange_ms / denom,
                cls._profile_force_ms / denom,
            )
            rows = []
            for (outcome, step), bucket in cls._profile_buckets.items():
                row_count = max(bucket["rows"], 1.0)
                rows.append(
                    (
                        bucket["exchange_ms"],
                        f"outcome={outcome} step={step} rows={int(bucket['rows'])} "
                        f"avg_exchange_ms={bucket['exchange_ms'] / row_count:.3f} "
                        f"max_exchange_ms={bucket['max_exchange_ms']:.3f}",
                    )
                )
            if rows:
                top = ", ".join(text for _, text in sorted(rows, reverse=True)[:8])
                logger.warning("[TGSOPD][teacher-lp][profile-bucket] top_steps=[%s]", top)

    @classmethod
    def _resolve_strict_step(cls, req_id: str, output_len: int) -> int:
        last_step = cls._strict_req_steps.get(req_id)
        if last_step is None:
            step = output_len
        elif output_len <= last_step:
            step = output_len
        else:
            step = min(output_len, last_step + 1)
        cls._strict_req_steps[req_id] = step
        return step

    @classmethod
    def _forget_strict_step(cls, req_id: str) -> None:
        cls._strict_req_steps.pop(req_id, None)

    @classmethod
    def _get_channel(cls):
        if cls._channel is not None:
            return cls._channel
        with cls._channel_lock:
            if cls._channel is not None:
                return cls._channel
            from relax.algorithms.tgsopd.channel import TeacherChannel

            endpoint = os.environ.get(_ENV_COORD_ENDPOINT)
            if not endpoint:
                raise RuntimeError(
                    f"TGSOPDTeacherLogitProcessor: env var {_ENV_COORD_ENDPOINT} not set. "
                    "Please configure SGLang server to inject it."
                )
            worker_id = f"tch_pid{os.getpid()}_n{cls._worker_id_counter}"
            cls._worker_id_counter += 1
            ch = TeacherChannel(
                endpoint,
                worker_id=worker_id,
                timeout_ms=get_legacy_lp_step_timeout_ms(),
                start_recv_thread=os.environ.get("TGSOPD_STRICT_NO_RECV_THREAD", "0") != "1",
            )
            ch.connect()
            cls._channel = ch
            logger.warning(f"[TGSOPD][teacher-lp] connected channel worker_id={worker_id} endpoint={endpoint}")
        return cls._channel

    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        """对每行 logits 计算 top-K，发给 coord，拿回 forced_tok 后替换整行。

        Args:
            logits: shape ``(B, vocab_size)``，**就地修改并返回**。
            custom_param_list: 长度为 B 的 list，每个元素至少包含：

                - ``tgsopd_req_id``: str
                - ``tgsopd_top_k``: int (optional, default 32)
                - ``tgsopd_teacher_temperature``: float (optional, default 1.0)
                - ``eos_token_id``: int (optional, default 0)
                - ``__req__``: SGLang Req 对象
        """
        if custom_param_list is None or not custom_param_list:
            return logits

        bs = logits.size(0)
        if len(custom_param_list) != bs:
            logger.warning(
                f"[TGSOPD][teacher-lp] batch size mismatch: "
                f"logits.size(0)={bs} vs custom_params={len(custom_param_list)}"
            )
            return logits

        debug_enabled = bool(os.environ.get("TGSOPD_DEBUG"))
        profile_start = time.perf_counter()
        ch = self._get_channel()

        # 1. 先对每行计算 top-K + log_probs
        # 收集 row_indices 跳过非 TGSOPD 行
        items = []
        eos_per_row: List[int] = []
        row_indices: List[int] = []

        vocab_size = logits.size(-1)
        topk_start = time.perf_counter()

        for i, param in enumerate(custom_param_list):
            if param is None:
                continue
            req_id = resolve_tgsopd_req_id(param)
            if req_id is None:
                continue
            req = param.get("__req__")
            output_len = len(req.output_ids) if req is not None else 0
            step = self.__class__._resolve_strict_step(req_id, output_len)

            K = int(param.get("tgsopd_top_k", _DEFAULT_TOP_K))
            K = min(K, vocab_size)
            temp = float(param.get("tgsopd_teacher_temperature", _DEFAULT_TEACHER_TEMPERATURE))

            scaled = logits[i].float() / max(temp, 1e-6)
            log_probs = torch.nn.functional.log_softmax(scaled, dim=-1)
            top_log_probs, top_ids = torch.topk(log_probs, K, dim=-1)

            items.append(
                (
                    req_id,
                    top_ids.cpu().tolist(),
                    top_log_probs.cpu().tolist(),
                    int(step),
                )
            )
            eos_per_row.append(resolve_eos_token_id(param, default=0))
            row_indices.append(i)

        topk_ms = (time.perf_counter() - topk_start) * 1000.0
        if debug_enabled and items:
            logger.warning(
                "[TGSOPD][teacher-lp][debug] send rows=%s items=%s",
                len(items),
                [(str(req_id), int(step)) for req_id, _, _, step in items],
            )
        exchange_ms = 0.0
        force_ms = 0.0

        if not items:
            self.__class__._record_profile(
                bs=bs,
                rows=0,
                vocab_size=vocab_size,
                topk_ms=topk_ms,
                exchange_ms=0.0,
                force_ms=0.0,
                total_ms=(time.perf_counter() - profile_start) * 1000.0,
            )
            return logits

        # 2. 一次性批量 RPC
        exchange_start = time.perf_counter()
        try:
            replies = ch.batch_exchange(items)
            exchange_ms = (time.perf_counter() - exchange_start) * 1000.0
            if debug_enabled:
                logger.warning(
                    "[TGSOPD][teacher-lp][debug] recv rows=%s items=%s exchange_ms=%.3f outcomes=%s",
                    len(items),
                    [(str(req_id), int(step)) for req_id, _, _, step in items],
                    exchange_ms,
                    ["abort" if getattr(reply, "is_abort", False) or (not hasattr(reply, "is_abort") and len(reply) >= 2 and reply[1]) else "forced" for reply in replies],
                )
        except Exception as e:  # noqa: BLE001
            exchange_ms = (time.perf_counter() - exchange_start) * 1000.0
            logger.warning(
                "[TGSOPD][teacher-lp] batch_exchange channel error after %.3fms rows=%s steps=%s; "
                "teacher exchange includes waiting for student next-step forced token; forcing EOS for this LP batch: %s",
                exchange_ms,
                len(items),
                sorted({step for _, _, _, step in items}),
                e,
            )
            for i, eos, (req_id, _, _, _) in zip(row_indices, eos_per_row, items):
                self.__class__._forget_strict_step(req_id)
                self._force_eos(logits, i, eos)
            self.__class__._record_profile(
                bs=bs,
                rows=len(items),
                vocab_size=vocab_size,
                topk_ms=topk_ms,
                exchange_ms=exchange_ms,
                force_ms=0.0,
                total_ms=(time.perf_counter() - profile_start) * 1000.0,
                step_outcomes=[(step, "error", exchange_ms) for _, _, _, step in items],
            )
            return logits

        # 3. 对每行替换 logits
        force_start = time.perf_counter()
        step_outcomes = []
        for row, reply, eos, (req_id, _, _, step) in zip(row_indices, replies, eos_per_row, items):
            if hasattr(reply, "forced_tok"):
                forced_tok = reply.forced_tok
                is_abort = reply.is_abort
                is_timeout = getattr(reply, "is_timeout", False)
            elif len(reply) == 2:
                forced_tok, is_abort = reply
                is_timeout = False
            else:
                forced_tok, is_abort, is_timeout = reply
            if is_abort:
                self.__class__._forget_strict_step(req_id)
                self._force_eos(logits, row, eos)
                step_outcomes.append((step, "timeout" if is_timeout else "abort", exchange_ms))
                continue
            self._force_single(logits, row, forced_tok, eos)
            step_outcomes.append((step, "normal", exchange_ms))
        force_ms = (time.perf_counter() - force_start) * 1000.0
        self.__class__._record_profile(
            bs=bs,
            rows=len(items),
            vocab_size=vocab_size,
            topk_ms=topk_ms,
            exchange_ms=exchange_ms,
            force_ms=force_ms,
            total_ms=(time.perf_counter() - profile_start) * 1000.0,
            step_outcomes=step_outcomes,
        )

        return logits

    # ------------------------------------------------------------------
    # 工具：强制 single token
    # ------------------------------------------------------------------
    @staticmethod
    def _force_single(logits: torch.Tensor, row: int, forced_tok: int, eos_token_id: Optional[int]):
        """把 logits[row] 替换为只允许 forced_tok（其他 -inf）。"""
        if not (0 <= forced_tok < logits.size(-1)):
            # 异常值 → 兜底 EOS
            TGSOPDTeacherLogitProcessor._force_eos(logits, row, eos_token_id)
            return
        logits[row] = float("-inf")
        logits[row, forced_tok] = 0.0

    @staticmethod
    def _force_eos(logits: torch.Tensor, row: int, eos_token_id: Optional[int]):
        """强制只允许 EOS。"""
        if eos_token_id is None:
            return
        logits[row] = float("-inf")
        if 0 <= eos_token_id < logits.size(-1):
            logits[row, eos_token_id] = 0.0
