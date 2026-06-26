# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Direct-worker strict paired decode backend for TGSOPD.

Student per-token /generate requests go directly to a single SGLang worker
(discovered from the router) instead of through the router, eliminating one
router hop per step.  Teacher top-K still comes via HTTP (teacher router URL).

No server-side SGLang patches are required beyond the standard /generate
endpoint + the ``tgsopd-paired:`` rid fallback already applied by
:mod:`relax.algorithms.tgsopd.sglang_req_patch`.
"""

from __future__ import annotations

import time
from argparse import Namespace
from typing import Any

from relax.algorithms.tgsopd.paired_decode_adapter import PairedDecodeAdapter
from relax.algorithms.tgsopd.paired_decode_http_backend import (
    _build_teacher_step_payload,
    _elapsed_ms,
    _extract_student_token,
    _extract_teacher_topk,
    _finalize_timing,
    _new_timing,
    _resolve_req_id,
    _timed_add,
    _update_status_from_finish_reason,
)
from relax.algorithms.tgsopd.sglang_req_patch import encode_tgsopd_paired_rid
from relax.algorithms.tgsopd.static_topk_logit_processor import TGSOPDStaticTopKLogitProcessor
from relax.algorithms.tgsopd.zmq_draft_verify_generate import select_sticky_worker_url
from relax.engine.rollout.sglang_rollout import GenerateState
from relax.utils.http_utils import get as http_get, post
from relax.utils.types import Sample


def _build_direct_student_step_payload(
    prefix_ids: list[int],
    sampling_params: dict[str, Any],
    req_id: str,
    allowed_token_ids: list[int],
    eos_token_id: int | None,
) -> dict[str, Any]:
    """Build a one-token /generate payload targeting a direct student worker."""
    step_sampling_params = dict(sampling_params)
    step_sampling_params["max_new_tokens"] = 1
    step_sampling_params["top_k"] = -1
    custom_params = dict(step_sampling_params.get("custom_params") or {})
    custom_params["tgsopd_req_id"] = req_id
    custom_params["tgsopd_allowed_token_ids"] = [int(token_id) for token_id in allowed_token_ids]
    if eos_token_id is not None:
        custom_params["eos_token_id"] = int(eos_token_id)
    step_sampling_params["custom_params"] = custom_params
    rid = encode_tgsopd_paired_rid(req_id, allowed_token_ids, eos_token_id)
    return {
        "input_ids": [int(token_id) for token_id in prefix_ids],
        "sampling_params": step_sampling_params,
        "return_logprob": True,
        "custom_logit_processor": TGSOPDStaticTopKLogitProcessor.to_str(),
        "rid": rid,
        "routing_key": req_id,
    }


async def _discover_worker_urls(args: Namespace) -> list[str]:
    router_base = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    try:
        response = await http_get(f"{router_base}/workers")
        return [str(w.get("url")).rstrip("/") for w in response.get("workers", []) if w.get("url")]
    except Exception:
        pass
    try:
        response = await http_get(f"{router_base}/list_workers")
        return [str(url).rstrip("/") for url in response.get("urls", []) if url]
    except Exception:
        pass
    return []


async def _resolve_student_worker_url(args: Namespace, sample: Sample, req_id: str) -> str:
    # 1. Explicit override from sample metadata or CLI arg
    override = None
    if isinstance(getattr(sample, "metadata", None), dict):
        override = sample.metadata.get("tgsopd_direct_worker_url") or sample.metadata.get("sglang_worker_url")
    override = override or getattr(args, "tgsopd_paired_student_worker_url", None)
    if override:
        return str(override).rstrip("/")

    # 2. Auto-discover from SGLang router
    worker_urls = await _discover_worker_urls(args)
    if worker_urls:
        return select_sticky_worker_url(worker_urls, req_id)

    raise RuntimeError(
        "TGSOPD paired direct backend requires a direct student worker URL. "
        "Set --tgsopd-paired-student-worker-url or ensure the SGLang router is reachable "
        "at http://{args.sglang_router_ip}:{args.sglang_router_port}."
    )


async def generate_paired_decode_direct_tgsopd(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    """Generate with teacher HTTP top-K and student direct-worker per-token /generate calls.

    Student requests bypass the SGLang router and go directly to a sticky worker
    discovered from the router, while teacher top-K still comes via the teacher
    router URL.  This eliminates one router hop per decode step compared to the
    HTTP baseline.
    """
    if evaluation:
        raise RuntimeError("TGSOPD paired direct backend does not support evaluation")
    teacher_router_url = getattr(args, "tgsopd_teacher_router_url", None)
    if not teacher_router_url:
        raise RuntimeError("TGSOPD paired direct backend requires --tgsopd-teacher-router-url")

    total_start = time.perf_counter()
    timing = _new_timing()
    timing["discovery_ms"] = 0.0

    state = GenerateState(args)
    tokenizer = state.tokenizer
    teacher_url = teacher_router_url.rstrip("/") + "/generate"
    req_id = _resolve_req_id(sample)
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    sample.metadata["tgsopd_req_id"] = req_id

    section_start = time.perf_counter()
    student_worker_url = await _resolve_student_worker_url(args, sample, req_id)
    _timed_add(timing, "discovery_ms", section_start)
    student_url = student_worker_url + "/generate"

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
    stop_token_ids = {int(t) for t in (sampling_params.get("stop_token_ids") or [])}
    if eos_token_id is not None:
        stop_token_ids.add(int(eos_token_id))

    headers = None
    if getattr(args, "sglang_router_policy", None) == "consistent_hashing" and sample.session_id:
        headers = {"X-SMG-Routing-Key": sample.session_id}

    adapter = PairedDecodeAdapter(step_timeout_ms=int(getattr(args, "tgsopd_step_timeout_ms", 5000)), now_ms=0)
    adapter.add_request(req_id, now_ms=0)

    accepted_tokens: list[int] = []
    accepted_text_parts: list[str] = []
    rollout_log_probs: list[float] = []
    teacher_topk_token_ids: list[list[int]] = []
    teacher_log_probs: list[float] = []
    last_student_meta: dict[str, Any] = {}

    for step in range(max_new_tokens):
        teacher_payload = _build_teacher_step_payload(prefix_ids, sampling_params, int(getattr(args, "tgsopd_top_k", 32)))
        section_start = time.perf_counter()
        teacher_output = await post(teacher_url, teacher_payload, headers=headers)
        _timed_add(timing, "teacher_http_ms", section_start)

        section_start = time.perf_counter()
        top_k_ids, top_k_log_probs = _extract_teacher_topk(teacher_output, top_k=int(getattr(args, "tgsopd_top_k", 32)))
        _timed_add(timing, "teacher_topk_parse_ms", section_start)
        if not top_k_ids:
            raise RuntimeError(f"teacher returned empty top-K for request {req_id} step {step}")

        section_start = time.perf_counter()
        adapter.teacher_topk_ready(
            req_id,
            step=step,
            top_k_ids=top_k_ids,
            top_k_log_probs=top_k_log_probs,
            now_ms=step * 2,
        )
        work = adapter.pop_student_work()
        _timed_add(timing, "adapter_ms", section_start)
        if len(work) != 1 or work[0].req_id != req_id or work[0].step != step:
            raise RuntimeError(f"paired direct backend did not produce student work for request {req_id} step {step}")

        student_payload = _build_direct_student_step_payload(
            prefix_ids=prefix_ids,
            sampling_params=sampling_params,
            req_id=req_id,
            allowed_token_ids=work[0].top_k_ids,
            eos_token_id=eos_token_id,
        )
        section_start = time.perf_counter()
        student_output = await post(student_url, student_payload, headers=headers)
        _timed_add(timing, "student_http_ms", section_start)

        section_start = time.perf_counter()
        token_id, student_log_prob, token_text = _extract_student_token(student_output, tokenizer)
        _timed_add(timing, "student_token_parse_ms", section_start)

        section_start = time.perf_counter()
        adapter.student_token_ready(req_id, step=step, token_id=token_id, now_ms=step * 2 + 1)
        _timed_add(timing, "adapter_ms", section_start)

        accepted_tokens.append(token_id)
        accepted_text_parts.append(token_text)
        teacher_topk_token_ids.append(list(top_k_ids))
        if student_log_prob is not None:
            rollout_log_probs.append(student_log_prob)
        if top_k_log_probs is not None:
            teacher_log_probs.append(float(top_k_log_probs[top_k_ids.index(token_id)]))
        prefix_ids.append(token_id)
        last_student_meta = student_output.get("meta_info", {}) or {}

        if token_id in stop_token_ids:
            break

    adapter.finish_request(req_id, now_ms=len(accepted_tokens) * 2)
    section_start = time.perf_counter()
    sample.tokens = sample.tokens + accepted_tokens
    sample.rollout_tokens = sample.rollout_tokens + accepted_tokens
    sample.response_length += len(accepted_tokens)
    sample.response += "".join(accepted_text_parts)
    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.rollout_log_probs += rollout_log_probs
    sample.teacher_topk_token_ids = teacher_topk_token_ids
    sample.teacher_log_probs = teacher_log_probs
    stopped_by_token = bool(accepted_tokens and accepted_tokens[-1] in stop_token_ids)
    _update_status_from_finish_reason(sample, last_student_meta, stopped_by_token)
    sample.metadata["tgsopd_paired_decode"] = {
        "backend": "direct_strict",
        "req_id": req_id,
        "steps": len(accepted_tokens),
        "teacher_url": teacher_url,
        "student_worker_url": student_worker_url,
        "accepted_token_ids": list(accepted_tokens),
        "teacher_topk_token_ids": teacher_topk_token_ids,
    }
    _timed_add(timing, "sample_update_ms", section_start)
    sample.metadata["tgsopd_paired_decode"]["timing"] = _finalize_timing(timing, total_start, len(accepted_tokens))
    return sample
