# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 教师侧 ``CustomLogitProcessor``。

工作机制
========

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

设计要点
========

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
from typing import Any, Dict, List, Optional

import torch

from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from relax.algorithms.tgsopd.tgsopd_utils import (
    get_step_timeout_ms,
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
                timeout_ms=get_step_timeout_ms(),
            )
            ch.connect()
            cls._channel = ch
            logger.warning(
                f"[TGSOPD][teacher-lp] connected channel worker_id={worker_id} "
                f"endpoint={endpoint}"
            )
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

        ch = self._get_channel()

        # 1. 先对每行计算 top-K + log_probs
        # 收集 row_indices 跳过非 TGSOPD 行
        items = []
        eos_per_row: List[int] = []
        row_indices: List[int] = []

        vocab_size = logits.size(-1)

        for i, param in enumerate(custom_param_list):
            if param is None:
                continue
            req_id = resolve_tgsopd_req_id(param)
            if req_id is None:
                continue
            req = param.get("__req__")
            step = len(req.output_ids) if req is not None else 0

            K = int(param.get("tgsopd_top_k", _DEFAULT_TOP_K))
            K = min(K, vocab_size)
            temp = float(param.get("tgsopd_teacher_temperature", _DEFAULT_TEACHER_TEMPERATURE))

            scaled = logits[i].float() / max(temp, 1e-6)
            log_probs = torch.nn.functional.log_softmax(scaled, dim=-1)
            top_log_probs, top_ids = torch.topk(log_probs, K, dim=-1)

            items.append((
                req_id,
                top_ids.cpu().tolist(),
                top_log_probs.cpu().tolist(),
                int(step),
            ))
            eos_per_row.append(resolve_eos_token_id(param))
            row_indices.append(i)

        if not items:
            return logits

        # 2. 一次性批量 RPC
        try:
            replies = ch.batch_exchange(items)
        except TimeoutError as e:
            logger.warning(f"[TGSOPD][teacher-lp] batch_exchange timeout: {e}")
            for i, eos in zip(row_indices, eos_per_row):
                self._force_eos(logits, i, eos)
            return logits
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[TGSOPD][teacher-lp] batch_exchange error: {e}")
            for i, eos in zip(row_indices, eos_per_row):
                self._force_eos(logits, i, eos)
            return logits

        # 3. 对每行替换 logits
        for row, (forced_tok, is_abort), eos in zip(row_indices, replies, eos_per_row):
            if is_abort:
                self._force_eos(logits, row, eos)
                continue
            self._force_single(logits, row, forced_tok, eos)

        return logits

    # ------------------------------------------------------------------
    # 工具：强制 single token
    # ------------------------------------------------------------------
    @staticmethod
    def _force_single(logits: torch.Tensor, row: int, forced_tok: int, eos_token_id: int):
        """把 logits[row] 替换为只允许 forced_tok（其他 -inf）。"""
        if not (0 <= forced_tok < logits.size(-1)):
            # 异常值 → 兜底 EOS
            TGSOPDTeacherLogitProcessor._force_eos(logits, row, eos_token_id)
            return
        logits[row] = float("-inf")
        logits[row, forced_tok] = 0.0

    @staticmethod
    def _force_eos(logits: torch.Tensor, row: int, eos_token_id: int):
        """强制只允许 EOS。"""
        logits[row] = float("-inf")
        if 0 <= eos_token_id < logits.size(-1):
            logits[row, eos_token_id] = 0.0
