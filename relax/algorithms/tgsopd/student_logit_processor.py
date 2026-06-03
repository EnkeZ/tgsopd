# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 学生侧 ``CustomLogitProcessor``。

工作机制
========

- 学生 SGLang server 启动时加 ``--enable-custom-logit-processor`` flag，并通过
  环境变量传 ``TGSOPD_COORD_ENDPOINT``。
- Rollout 端在 ``/generate`` payload 中传 ``custom_logit_processor`` =
  ``TGSOPDStudentLogitProcessor.to_str()`` 以及 per-request ``custom_params``
  字典（含 ``tgsopd_req_id``、``eos_token_id``）。
- 每个 decode step，SGLang sampler 调用 ``__call__(logits, custom_param_list)``：

  1. 遍历 batch 内每个 request：
     - 从 ``param["__req__"].output_ids`` 拿 step 和 last_tok
     - 从 ``param["tgsopd_req_id"]`` 拿配对 id
  2. 通过 :class:`~relax.algorithms.tgsopd.channel.StudentChannel.batch_exchange`
     一次性把整批 ``(req_id, last_tok, step)`` 发给 coord，并阻塞拿回 top-K
     （批量化避免 batch 内串行 wait 死锁）
  3. 对每行 logits 做 mask：top-K 位置保留原 logits，其他位置加 ``-inf``
  4. 兜底：top-K 为空（abort）时强制只允许 ``eos_token_id``

设计要点
========

- LP 类必须**可被 dill 序列化**（HTTP 传给 SGLang scheduler 进程反序列化）：
  - 所有 import 写在模块顶部
  - 不引用闭包变量
  - 用**类属性** + lazy init 持有 channel（每个进程独立、首次 ``__call__`` 时才建立）
- :meth:`CustomLogitProcessor.from_str` 带 ``lru_cache``，同一个 processor_str
  只反序列化一次，所以一个 SGLang 进程内**只有一个 channel 实例**，被所有
  batch 复用。
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional

import torch

# 关键：必须从 SGLang 原生路径导入，dill 序列化才能在 SGLang 进程内正确反序列化。
# 如果在 SGLang 不可用的环境下 import，这里会失败 —— 但 LP 模块本身就只在
# SGLang server 进程内使用，所以这是预期行为。
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from relax.algorithms.tgsopd.tgsopd_utils import (
    get_step_timeout_ms,
    resolve_eos_token_id,
    resolve_tgsopd_req_id,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("TGSOPD_LOG_LEVEL", "WARN"))


# 默认环境变量名，由 SGLang server 启动时注入
_ENV_COORD_ENDPOINT = "TGSOPD_COORD_ENDPOINT"


class TGSOPDStudentLogitProcessor(CustomLogitProcessor):
    """学生侧 LP：每个 decode step 用教师 top-K mask 学生 logits。

    用法（Rollout 端）::

        from relax.algorithms.tgsopd.student_logit_processor import (
            TGSOPDStudentLogitProcessor,
        )

        payload = {
            "input_ids": prompt_token_ids,
            "sampling_params": {
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,  # 不再用 SGLang 原生 top_k；交给 LP mask
                "max_new_tokens": 7168,
                "custom_params": {
                    "tgsopd_req_id": "req_abc123",
                    "eos_token_id": tokenizer.eos_token_id,
                },
            },
            "return_logprob": True,
            "custom_logit_processor": TGSOPDStudentLogitProcessor.to_str(),
        }
    """

    # 类属性：每个 SGLang 进程内共享一个 channel
    # 用 _ 前缀避免污染 dill 序列化（dill 会序列化类对象本身，但跳过运行时实例属性）
    _channel = None
    _channel_lock = threading.Lock()
    _worker_id_counter = 0
    _warned_skip_no_req_id = False
    _eos_notified: set[str] = set()
    _eos_notified_lock = threading.Lock()

    @classmethod
    def _get_channel(cls):
        """惰性建立 StudentChannel。同一进程内只建一次。"""
        if cls._channel is not None:
            return cls._channel
        with cls._channel_lock:
            if cls._channel is not None:
                return cls._channel
            # 延迟 import，避免 dill 序列化时把 channel 模块也拖进来
            from relax.algorithms.tgsopd.channel import StudentChannel

            endpoint = os.environ.get(_ENV_COORD_ENDPOINT)
            if not endpoint:
                raise RuntimeError(
                    f"TGSOPDStudentLogitProcessor: env var {_ENV_COORD_ENDPOINT} not set. "
                    "Please configure SGLang server to inject it (see "
                    "`relax/backends/sglang/sglang_engine.py`)."
                )
            worker_id = f"stu_pid{os.getpid()}_n{cls._worker_id_counter}"
            cls._worker_id_counter += 1
            ch = StudentChannel(
                endpoint,
                worker_id=worker_id,
                timeout_ms=get_step_timeout_ms(),
            )
            ch.connect()
            cls._channel = ch
            logger.warning(
                f"[TGSOPD][student-lp] connected channel worker_id={worker_id} "
                f"endpoint={endpoint}"
            )
        return cls._channel

    @classmethod
    def _mark_eos_once(cls, ch, req_id: str) -> None:
        with cls._eos_notified_lock:
            if req_id in cls._eos_notified:
                return
            cls._eos_notified.add(req_id)
        try:
            ch.notify_eos(req_id)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[TGSOPD][student-lp] notify_eos failed req={req_id}: {e}")

    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        """对每行 logits 做 top-K mask。

        Args:
            logits: shape ``(B, vocab_size)``，**就地修改并返回**。
            custom_param_list: 长度为 B 的 list，每个元素是 dict，至少包含：

                - ``tgsopd_req_id``: str，request 配对 id
                - ``eos_token_id``: int，兜底 token
                - ``__req__``: SGLang :class:`Req` 对象（自动注入）
        """
        if custom_param_list is None or not custom_param_list:
            return logits

        bs = logits.size(0)
        if len(custom_param_list) != bs:
            logger.warning(
                f"[TGSOPD][student-lp] batch size mismatch: "
                f"logits.size(0)={bs} vs custom_params={len(custom_param_list)}"
            )
            return logits

        ch = self._get_channel()

        # 1. 收集每行的 (req_id, last_tok, step) + 默认 eos_token_id
        items = []
        eos_per_row: List[int] = []
        row_indices: List[int] = []  # 哪些行是 TGSOPD 管的（其他行跳过）

        for i, param in enumerate(custom_param_list):
            if param is None:
                continue
            req_id = resolve_tgsopd_req_id(param)
            if req_id is None:
                continue
            req = param.get("__req__")
            output_ids = list(req.output_ids) if req is not None else []
            step = len(output_ids)
            last_tok = output_ids[-1] if output_ids else -1  # NO_LAST_TOK = -1
            items.append((req_id, int(last_tok), int(step)))
            eos_per_row.append(resolve_eos_token_id(param))
            row_indices.append(i)

        if not items:
            if (
                not self.__class__._warned_skip_no_req_id
                and any(p is not None for p in custom_param_list)
            ):
                self.__class__._warned_skip_no_req_id = True
                logger.warning(
                    "[TGSOPD][student-lp] batch_exchange skipped: no tgsopd_req_id "
                    "in custom_params (router may drop sampling_params.custom_params; "
                    "ensure payload rid is set and SGLang Req patch is active)"
                )
            return logits

        # 2. 一次性批量 RPC：发送 + 等回包
        try:
            payloads = ch.batch_exchange(items)
        except TimeoutError as e:
            logger.warning(f"[TGSOPD][student-lp] batch_exchange timeout: {e}")
            for req_id, _, _ in items:
                self._mark_eos_once(ch, req_id)
            for i, eos in zip(row_indices, eos_per_row):
                self._force_eos(logits, i, eos)
            return logits
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[TGSOPD][student-lp] batch_exchange error: {e}")
            for req_id, _, _ in items:
                self._mark_eos_once(ch, req_id)
            for i, eos in zip(row_indices, eos_per_row):
                self._force_eos(logits, i, eos)
            return logits

        # 3. 对每行 mask logits 到 top-K 内
        req_ids_in_batch = [req_id for req_id, _, _ in items]
        for row, payload, eos, req_id in zip(row_indices, payloads, eos_per_row, req_ids_in_batch):
            if not payload.top_k_ids:
                self._mark_eos_once(ch, req_id)
                self._force_eos(logits, row, eos)
                continue
            self._mask_to_topk(logits, row, payload.top_k_ids, eos)

        return logits

    # ------------------------------------------------------------------
    # 工具：mask 操作
    # ------------------------------------------------------------------
    @staticmethod
    def _mask_to_topk(
        logits: torch.Tensor,
        row: int,
        top_k_ids: List[int],
        eos_token_id: int,
    ):
        """把 logits[row] 中不在 top_k_ids 的位置设为 -inf。"""
        allow = {int(t) for t in top_k_ids}
        if 0 <= eos_token_id < logits.size(-1):
            allow.add(int(eos_token_id))
        if not allow:
            TGSOPDStudentLogitProcessor._force_eos(logits, row, eos_token_id)
            return
        idx = torch.tensor(sorted(allow), dtype=torch.long, device=logits.device)
        row_logits = logits[row]
        kept = row_logits.index_select(0, idx).clone()
        row_logits.fill_(float("-inf"))
        row_logits.index_copy_(0, idx, kept)

    @staticmethod
    def _force_eos(logits: torch.Tensor, row: int, eos_token_id: int):
        """强制只允许 EOS。"""
        logits[row] = float("-inf")
        if 0 <= eos_token_id < logits.size(-1):
            logits[row, eos_token_id] = 0.0
