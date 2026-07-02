# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 学生侧 ``CustomLogitProcessor``。

工作机制:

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

设计要点:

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
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

# 关键：必须从 SGLang 原生路径导入，dill 序列化才能在 SGLang 进程内正确反序列化。
# 如果在 SGLang 不可用的环境下 import，这里会失败 —— 但 LP 模块本身就只在
# SGLang server 进程内使用，所以这是预期行为。
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from relax.algorithms.tgsopd.tgsopd_utils import (
    get_legacy_lp_step_timeout_ms,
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
    _profile_lock = threading.Lock()
    _profile_calls = 0
    _profile_zmq_rows = 0
    _profile_total_ms = 0.0
    _profile_collect_ms = 0.0
    _profile_zmq_wait_ms = 0.0
    _profile_zmq_mask_ms = 0.0
    _profile_buckets: Dict[Tuple[str, int], Dict[str, float]] = {}

    @classmethod
    def _profile_interval(cls) -> int:
        return int(os.environ.get("TGSOPD_LEGACY_LP_PROFILE_INTERVAL", "0") or 0)

    @classmethod
    def _record_profile(
        cls,
        *,
        bs: int,
        zmq_rows: int,
        collect_ms: float,
        zmq_wait_ms: float,
        zmq_mask_ms: float,
        total_ms: float,
        step_outcomes: Optional[List[Tuple[int, str, float]]] = None,
    ) -> None:
        interval = cls._profile_interval()
        if interval <= 0:
            return
        with cls._profile_lock:
            cls._profile_calls += 1
            cls._profile_zmq_rows += zmq_rows
            cls._profile_total_ms += total_ms
            cls._profile_collect_ms += collect_ms
            cls._profile_zmq_wait_ms += zmq_wait_ms
            cls._profile_zmq_mask_ms += zmq_mask_ms
            for step, outcome, wait_ms in step_outcomes or []:
                key = (str(outcome), int(step))
                bucket = cls._profile_buckets.get(key)
                if bucket is None:
                    bucket = {"rows": 0.0, "wait_ms": 0.0, "max_wait_ms": 0.0}
                    cls._profile_buckets[key] = bucket
                bucket["rows"] += 1.0
                bucket["wait_ms"] += max(0.0, float(wait_ms))
                bucket["max_wait_ms"] = max(bucket["max_wait_ms"], max(0.0, float(wait_ms)))
            if cls._profile_calls % interval != 0:
                return
            calls = cls._profile_calls
            denom = max(calls, 1)
            logger.warning(
                "[TGSOPD][student-lp][profile] calls=%s last_bs=%s avg_zmq_rows=%.2f "
                "avg_total_ms=%.3f avg_collect_ms=%.3f avg_zmq_wait_ms=%.3f avg_zmq_mask_ms=%.3f",
                calls,
                bs,
                cls._profile_zmq_rows / denom,
                cls._profile_total_ms / denom,
                cls._profile_collect_ms / denom,
                cls._profile_zmq_wait_ms / denom,
                cls._profile_zmq_mask_ms / denom,
            )
            rows = []
            for (outcome, step), bucket in cls._profile_buckets.items():
                row_count = max(bucket["rows"], 1.0)
                rows.append(
                    (
                        bucket["wait_ms"],
                        f"outcome={outcome} step={step} rows={int(bucket['rows'])} "
                        f"avg_wait_ms={bucket['wait_ms'] / row_count:.3f} "
                        f"max_wait_ms={bucket['max_wait_ms']:.3f}",
                    )
                )
            if rows:
                step0_rows = sum(
                    bucket["rows"] for (outcome, step), bucket in cls._profile_buckets.items() if step == 0
                )
                abort_rows = sum(
                    bucket["rows"] for (outcome, _), bucket in cls._profile_buckets.items() if outcome == "abort"
                )
                timeout_rows = sum(
                    bucket["rows"] for (outcome, _), bucket in cls._profile_buckets.items() if outcome == "timeout"
                )
                top = ", ".join(text for _, text in sorted(rows, reverse=True)[:8])
                logger.warning(
                    "[TGSOPD][student-lp][profile-bucket] step0_rows=%s abort_rows=%s timeout_rows=%s top_steps=[%s]",
                    int(step0_rows),
                    int(abort_rows),
                    int(timeout_rows),
                    top,
                )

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
                timeout_ms=get_legacy_lp_step_timeout_ms(),
                start_recv_thread=os.environ.get("TGSOPD_STRICT_NO_RECV_THREAD", "0") != "1",
            )
            ch.connect()
            cls._channel = ch
            logger.warning(f"[TGSOPD][student-lp] connected channel worker_id={worker_id} endpoint={endpoint}")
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
        """对每行 logits 做 legacy ZMQ top-K mask。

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

        debug_enabled = bool(os.environ.get("TGSOPD_DEBUG"))
        profile_start = time.perf_counter()
        collect_start = profile_start

        zmq_items: List[tuple] = []
        zmq_eos_per_row: List[int] = []
        zmq_row_indices: List[int] = []
        terminal_row_indices: List[int] = []
        terminal_eos_per_row: List[int] = []
        terminal_req_ids: List[str] = []
        terminal_notify_req_ids: List[str] = []

        for i, param in enumerate(custom_param_list):
            if param is None:
                continue

            # ZMQ mode: exchange with coordinator
            req_id = resolve_tgsopd_req_id(param)
            if req_id is None:
                continue
            eos = resolve_eos_token_id(param, default=0)
            if req_id in self.__class__._eos_notified:
                terminal_row_indices.append(i)
                terminal_eos_per_row.append(eos)
                terminal_req_ids.append(req_id)
                continue
            req = param.get("__req__")
            output_ids = list(req.output_ids) if req is not None else []
            if output_ids and int(output_ids[-1]) == int(eos):
                terminal_row_indices.append(i)
                terminal_eos_per_row.append(eos)
                terminal_req_ids.append(req_id)
                terminal_notify_req_ids.append(req_id)
                continue
            step = len(output_ids)
            last_tok = output_ids[-1] if output_ids else -1
            zmq_items.append((req_id, int(last_tok), int(step)))
            zmq_eos_per_row.append(eos)
            zmq_row_indices.append(i)

        collect_ms = (time.perf_counter() - collect_start) * 1000.0
        if debug_enabled and zmq_items:
            logger.warning(
                "[TGSOPD][student-lp][debug] send rows=%s items=%s terminal=%s",
                len(zmq_items),
                [(str(req_id), int(step)) for req_id, _, step in zmq_items],
                terminal_req_ids,
            )
        zmq_wait_ms = 0.0
        zmq_mask_ms = 0.0

        if not zmq_items:
            if terminal_row_indices:
                if terminal_notify_req_ids:
                    ch = self._get_channel()
                    for req_id in terminal_notify_req_ids:
                        self._mark_eos_once(ch, req_id)
                for row, eos in zip(terminal_row_indices, terminal_eos_per_row):
                    self._force_eos(logits, row, eos)
                self.__class__._record_profile(
                    bs=bs,
                    zmq_rows=0,
                    collect_ms=collect_ms,
                    zmq_wait_ms=0.0,
                    zmq_mask_ms=0.0,
                    total_ms=(time.perf_counter() - profile_start) * 1000.0,
                    step_outcomes=[(0, "terminal", 0.0) for _ in terminal_row_indices],
                )
                return logits
            if not self.__class__._warned_skip_no_req_id and any(p is not None for p in custom_param_list):
                self.__class__._warned_skip_no_req_id = True
                logger.warning(
                    "[TGSOPD][student-lp] batch_exchange skipped: no tgsopd_req_id "
                    "in custom_params (router may drop sampling_params.custom_params; "
                    "ensure payload rid is set and SGLang Req patch is active)"
                )
            self.__class__._record_profile(
                bs=bs,
                zmq_rows=0,
                collect_ms=collect_ms,
                zmq_wait_ms=0.0,
                zmq_mask_ms=0.0,
                total_ms=(time.perf_counter() - profile_start) * 1000.0,
            )
            return logits

        ch = self._get_channel()
        for req_id in terminal_notify_req_ids:
            self._mark_eos_once(ch, req_id)

        zmq_wait_start = time.perf_counter()
        try:
            payloads = ch.batch_exchange(zmq_items)
            zmq_wait_ms = (time.perf_counter() - zmq_wait_start) * 1000.0
            if debug_enabled:
                logger.warning(
                    "[TGSOPD][student-lp][debug] recv rows=%s items=%s wait_ms=%.3f outcomes=%s",
                    len(zmq_items),
                    [(str(req_id), int(step)) for req_id, _, step in zmq_items],
                    zmq_wait_ms,
                    ["topk" if payload.top_k_ids else "abort" for payload in payloads],
                )
        except Exception as e:  # noqa: BLE001
            wait_ms = (time.perf_counter() - zmq_wait_start) * 1000.0
            logger.warning(
                "[TGSOPD][student-lp] batch_exchange channel error after %.3fms rows=%s steps=%s; "
                "forcing EOS for this LP batch because channel failed: %s",
                wait_ms,
                len(zmq_items),
                sorted({step for _, _, step in zmq_items}),
                e,
            )
            for req_id, _, _ in zmq_items:
                self._mark_eos_once(ch, req_id)
            for i, eos in zip(zmq_row_indices, zmq_eos_per_row):
                self._force_eos(logits, i, eos)
            self.__class__._record_profile(
                bs=bs,
                zmq_rows=len(zmq_items),
                collect_ms=collect_ms,
                zmq_wait_ms=wait_ms,
                zmq_mask_ms=0.0,
                total_ms=(time.perf_counter() - profile_start) * 1000.0,
                step_outcomes=[(step, "error", wait_ms) for _, _, step in zmq_items],
            )
            return logits

        # 3. 对每行 mask logits 到 top-K 内
        zmq_mask_start = time.perf_counter()
        for row, eos in zip(terminal_row_indices, terminal_eos_per_row):
            self._force_eos(logits, row, eos)
        req_ids_in_batch = [req_id for req_id, _, _ in zmq_items]
        step_outcomes = [(0, "terminal", 0.0) for _ in terminal_row_indices]
        for row, payload, eos, req_id, (_, _, step) in zip(
            zmq_row_indices, payloads, zmq_eos_per_row, req_ids_in_batch, zmq_items
        ):
            if not payload.top_k_ids:
                self._mark_eos_once(ch, req_id)
                self._force_eos(logits, row, eos)
                step_outcomes.append((step, "timeout" if getattr(payload, "is_timeout", False) else "abort", zmq_wait_ms))
                continue
            self._mask_to_topk(logits, row, payload.top_k_ids, eos)
            step_outcomes.append((step, "normal", zmq_wait_ms))
        zmq_mask_ms = (time.perf_counter() - zmq_mask_start) * 1000.0
        self.__class__._record_profile(
            bs=bs,
            zmq_rows=len(zmq_items),
            collect_ms=collect_ms,
            zmq_wait_ms=zmq_wait_ms,
            zmq_mask_ms=zmq_mask_ms,
            total_ms=(time.perf_counter() - profile_start) * 1000.0,
            step_outcomes=step_outcomes,
        )

        return logits

    # ------------------------------------------------------------------
    # 工具：mask 操作
    # ------------------------------------------------------------------
    @staticmethod
    def _mask_to_topk(
        logits: torch.Tensor,
        row: int,
        top_k_ids: List[int],
        eos_token_id: Optional[int],
    ):
        """把 logits[row] 中不在 top_k_ids 的位置设为 -inf。"""
        allow = {int(t) for t in top_k_ids}
        if not allow:
            TGSOPDStudentLogitProcessor._force_eos(logits, row, eos_token_id)
            return
        idx = torch.tensor(sorted(allow), dtype=torch.long, device=logits.device)
        row_logits = logits[row]
        kept = row_logits.index_select(0, idx).clone()
        row_logits.fill_(float("-inf"))
        row_logits.index_copy_(0, idx, kept)

    @staticmethod
    def _force_eos(logits: torch.Tensor, row: int, eos_token_id: Optional[int]):
        """强制只允许 EOS。"""
        if eos_token_id is None:
            return
        logits[row] = float("-inf")
        if 0 <= eos_token_id < logits.size(-1):
            logits[row, eos_token_id] = 0.0
