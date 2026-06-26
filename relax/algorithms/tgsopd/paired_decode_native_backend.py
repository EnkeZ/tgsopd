# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Native scheduler paired decode backend for TGSOPD.

Sends a single /generate request with ``tgsopd_paired_native: true`` in
custom_params.  The student SGLang scheduler (patched via
:mod:`relax.algorithms.tgsopd.sglang_scheduler_patch`) calls teacher
inline from ``process_batch_result_decode`` and keeps the request alive
across all decode steps — zero per-token student HTTP.
"""

from __future__ import annotations

from argparse import Namespace
from typing import Any

from relax.algorithms.tgsopd.paired_decode_http_backend import (
    _resolve_req_id,
    _update_status_from_finish_reason,
)
from relax.algorithms.tgsopd.sglang_req_patch import encode_tgsopd_paired_rid
from relax.algorithms.tgsopd.static_topk_logit_processor import TGSOPDStaticTopKLogitProcessor
from relax.engine.rollout.sglang_rollout import GenerateState
from relax.utils.http_utils import post
from relax.utils.types import Sample


def _build_native_paired_payload(
    prefix_ids: list[int],
    sampling_params: dict[str, Any],
    req_id: str,
    teacher_url: str,
    top_k: int,
    eos_token_id: int | None,
) -> dict[str, Any]:
    """Build a single /generate payload for native paired decode.

    The scheduler patch consumes ``tgsopd_paired_native`` and ``tgsopd_teacher_url``.
    """
    step_sampling_params = dict(sampling_params)
    step_sampling_params["top_k"] = -1
    custom_params = dict(step_sampling_params.get("custom_params") or {})
    custom_params["tgsopd_paired_native"] = True
    custom_params["tgsopd_teacher_url"] = teacher_url
    custom_params["tgsopd_top_k"] = int(top_k)
    custom_params["tgsopd_req_id"] = req_id
    if eos_token_id is not None:
        custom_params["eos_token_id"] = int(eos_token_id)
    step_sampling_params["custom_params"] = custom_params
    rid = encode_tgsopd_paired_rid(req_id, [], eos_token_id)
    return {
        "input_ids": [int(t) for t in prefix_ids],
        "sampling_params": step_sampling_params,
        "return_logprob": True,
        "custom_logit_processor": TGSOPDStaticTopKLogitProcessor.to_str(),
        "rid": rid,
        "routing_key": req_id,
    }


async def generate_paired_decode_native_tgsopd(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    """Generate via native scheduler paired decode.

    One /generate request with ``max_new_tokens=N``. The scheduler handles
    the decode loop internally.
    """
    if evaluation:
        raise RuntimeError("TGSOPD paired native backend does not support evaluation")

    teacher_router_url = getattr(args, "tgsopd_teacher_router_url", None)
    if not teacher_router_url:
        raise RuntimeError("TGSOPD paired native backend requires --tgsopd-teacher-router-url")

    state = GenerateState(args)
    tokenizer = state.tokenizer
    student_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    teacher_url = teacher_router_url.rstrip("/") + "/generate"
    req_id = _resolve_req_id(sample)
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata["tgsopd_req_id"] = req_id

    prompt_ids = tokenizer.encode(sample.prompt, add_special_tokens=False)
    if len(sample.response) > 0:
        prefix_ids = list(sample.rollout_tokens)
        max_new_tokens = int(sampling_params.get("max_new_tokens", 0) or 0) - max(0, len(sample.tokens) - len(prompt_ids))
    else:
        prefix_ids = list(sample.rollout_tokens or prompt_ids)
        if not sample.tokens:
            sample.tokens = list(prompt_ids)
        if not sample.rollout_tokens:
            sample.rollout_tokens = list(prompt_ids)
        max_new_tokens = int(sampling_params.get("max_new_tokens", 0) or 0)
    if max_new_tokens <= 0:
        sample.status = Sample.Status.TRUNCATED
        return sample

    eos_token_id = getattr(args, "eos_token_id", None)
    if eos_token_id is None:
        eos_token_id = getattr(tokenizer, "eos_token_id", None)

    headers = None
    if getattr(args, "sglang_router_policy", None) == "consistent_hashing" and sample.session_id:
        headers = {"X-SMG-Routing-Key": sample.session_id}

    payload = _build_native_paired_payload(
        prefix_ids=prefix_ids,
        sampling_params=sampling_params,
        req_id=req_id,
        teacher_url=teacher_url,
        top_k=int(getattr(args, "tgsopd_top_k", 16)),
        eos_token_id=eos_token_id,
    )
    payload["sampling_params"]["max_new_tokens"] = max_new_tokens

    student_output = await post(student_url, payload, headers=headers)

    # Parse the complete response
    meta = student_output.get("meta_info", {}) or {}
    output_ids = student_output.get("output_ids") or []
    text = str(student_output.get("text", ""))

    rollout_log_probs: list[float] = []
    output_token_logprobs = meta.get("output_token_logprobs") or []
    for item in output_token_logprobs:
        if isinstance(item, dict):
            lp = item.get("logprob", item.get("log_prob"))
            if lp is not None:
                rollout_log_probs.append(float(lp))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            rollout_log_probs.append(float(item[0]))

    accepted_tokens = list(output_ids)
    sample.tokens = sample.tokens + accepted_tokens
    sample.rollout_tokens = sample.rollout_tokens + accepted_tokens
    sample.response_length += len(accepted_tokens)
    sample.response += text
    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.rollout_log_probs += rollout_log_probs

    stopped_by_token = bool(accepted_tokens and accepted_tokens[-1] == eos_token_id)
    _update_status_from_finish_reason(sample, meta, stopped_by_token)
    sample.metadata["tgsopd_paired_decode"] = {
        "backend": "native_scheduler_paired",
        "req_id": req_id,
        "steps": len(accepted_tokens),
        "student_url": student_url,
        "teacher_url": teacher_url,
        "accepted_token_ids": accepted_tokens,
    }
    return sample
