# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Monkey-patch SGLang ``Scheduler.process_batch_result_decode`` so paired
native requests stay alive across decode steps with teacher-prefetched top-K.

Must be called inside the SGLang **scheduler subprocess** after
:func:`relax.algorithms.tgsopd.sglang_req_patch.apply_patch`.

Pattern: same monkey-patch approach as ``sglang_req_patch.py``.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _extract_topk_from_teacher_output(
    teacher_output: dict[str, Any], top_k: int
) -> tuple[list[int], list[float] | None]:
    """Extract top-K token ids from teacher /generate response.

    Supports ``output_top_logprobs``, ``input_top_logprobs``, and
    ``input_top_logprobs_token_ids`` (matching
    :func:`relax.algorithms.tgsopd.paired_decode_http_backend._extract_teacher_topk`).
    """
    meta = teacher_output.get("meta_info", {}) or {}

    # Fast path: input_top_logprobs_token_ids
    token_id_rows = meta.get("input_top_logprobs_token_ids")
    if token_id_rows is not None:
        rows = [row for row in token_id_rows if row]
        if not rows:
            raise RuntimeError("teacher response has input_top_logprobs_token_ids but no top-K rows")
        return [int(t) for t in rows[-1][:top_k]], None

    # Slow path: output_top_logprobs / input_top_logprobs triples
    for field in ("output_top_logprobs", "input_top_logprobs"):
        rows = meta.get(field)
        if rows is None:
            continue
        rows = [row for row in rows if row]
        if not rows:
            continue
        top_k_ids: list[int] = []
        top_k_logprobs: list[float] = []
        for item in rows[-1][:top_k]:
            if isinstance(item, dict):
                tid = item.get("token_id", item.get("id"))
                lp = item.get("logprob", item.get("log_prob"))
                if tid is None:
                    raise RuntimeError(f"teacher top-k item missing token id: {item!r}")
                top_k_ids.append(int(tid))
                if lp is not None:
                    top_k_logprobs.append(float(lp))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                top_k_ids.append(int(item[1]))
                top_k_logprobs.append(float(item[0]))
            else:
                raise RuntimeError(f"unsupported teacher top-k item shape: {item!r}")
        return top_k_ids, top_k_logprobs if len(top_k_logprobs) == len(top_k_ids) else None

    raise RuntimeError(
        "teacher response missing top-K logprobs; expected one of "
        "meta_info.output_top_logprobs, meta_info.input_top_logprobs, "
        "or meta_info.input_top_logprobs_token_ids"
    )


def apply_paired_scheduler_patch() -> None:
    """Apply the paired-decode patch to ``Scheduler.process_batch_result_decode``.

    Must be called once per scheduler subprocess, after ``apply_patch()``.
    """
    try:
        from sglang.srt.managers.scheduler import Scheduler
    except ImportError:
        logger.warning("[TGSOPD] cannot import Scheduler; paired scheduler patch skipped")
        return

    import requests

    if getattr(Scheduler.process_batch_result_decode, "_tgsopd_paired_patched", False):
        return

    from relax.algorithms.tgsopd.sglang_req_patch import is_paired_native_request

    _orig_decode = Scheduler.process_batch_result_decode

    def _patched_decode(self, batch, result):
        # 1. Run original decode logic (updates output_ids, checks EOS/finish)
        _orig_decode(self, batch, result)

        # 2. Lazy-init teacher HTTP session on scheduler instance
        if not hasattr(self, "_tgsopd_teacher_session"):
            self._tgsopd_teacher_session = requests.Session()
            self._tgsopd_teacher_session.headers.update({"Connection": "keep-alive"})

        # 3. Post-decode: for paired native reqs, call teacher and keep alive
        for req in batch.reqs:
            if not is_paired_native_request(req):
                continue
            if req.finished():
                continue

            custom = req.sampling_params.custom_params
            teacher_url = custom.get("tgsopd_teacher_url")
            top_k = int(custom.get("tgsopd_top_k", 16))

            if not teacher_url:
                logger.error("[TGSOPD] paired native req missing tgsopd_teacher_url; aborting")
                req.finished_reason = "abort"
                continue

            try:
                # Build teacher payload
                prefix_ids = list(req.origin_input_ids) + list(req.output_ids)
                teacher_payload = {
                    "input_ids": [int(t) for t in prefix_ids],
                    "sampling_params": {
                        "max_new_tokens": 1,
                        "temperature": 0.0,
                        "top_k": 1,
                    },
                    "return_logprob": True,
                    "logprob_start_len": max(len(prefix_ids) - 1, 0),
                    "top_logprobs_num": top_k,
                }

                resp = self._tgsopd_teacher_session.post(
                    teacher_url, json=teacher_payload, timeout=5
                )
                resp.raise_for_status()
                teacher_output = resp.json()

                top_k_ids, _ = _extract_topk_from_teacher_output(teacher_output, top_k)
                if not top_k_ids:
                    raise RuntimeError("teacher returned empty top-K")

                # Cache for next forward step
                custom["tgsopd_allowed_token_ids"] = top_k_ids

            except Exception as exc:
                logger.error(
                    "[TGSOPD] paired native teacher call failed for req %s step %s: %s",
                    getattr(req, "rid", "?"),
                    getattr(req, "_tgsopd_paired_step", 0),
                    exc,
                )
                req.finished_reason = "abort"
                continue

            # Keep req alive for next decode step
            if not hasattr(req, "_tgsopd_paired_step"):
                req._tgsopd_paired_step = 0
            req._tgsopd_paired_step += 1
            if req._tgsopd_paired_step < req.sampling_params.max_new_tokens:
                req.finished_reason = None

    _patched_decode._tgsopd_paired_patched = True
    Scheduler.process_batch_result_decode = _patched_decode
    logger.warning("[TGSOPD] applied SGLang Scheduler paired-native patch")
