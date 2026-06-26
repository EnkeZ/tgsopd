# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""HTTP-level strict paired decode backend for TGSOPD."""

from __future__ import annotations

import time
from argparse import Namespace
from typing import Any

from relax.algorithms.tgsopd.paired_decode_adapter import PairedDecodeAdapter
from relax.algorithms.tgsopd.sglang_req_patch import encode_tgsopd_paired_rid
from relax.algorithms.tgsopd.static_topk_logit_processor import TGSOPDStaticTopKLogitProcessor
from relax.engine.rollout.sglang_rollout import GenerateState
from relax.utils.http_utils import post
from relax.utils.types import Sample


def _resolve_req_id(sample: Sample) -> str:
    if isinstance(sample.metadata, dict) and sample.metadata.get("tgsopd_req_id"):
        return str(sample.metadata["tgsopd_req_id"])
    if getattr(sample, "session_id", None):
        return str(sample.session_id)
    return f"paired-http-{id(sample)}"


def _extract_token_id_and_logprob(item: Any) -> tuple[int, float | None]:
    if isinstance(item, dict):
        token_id = item.get("token_id", item.get("id"))
        log_prob = item.get("logprob", item.get("log_prob"))
        if token_id is None:
            raise RuntimeError(f"teacher top-k item missing token id: {item!r}")
        return int(token_id), float(log_prob) if log_prob is not None else None
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return int(item[1]), float(item[0])
    raise RuntimeError(f"unsupported teacher top-k item shape: {item!r}")


def _extract_teacher_topk(teacher_output: dict[str, Any], top_k: int) -> tuple[list[int], list[float] | None]:
    meta = teacher_output.get("meta_info", {}) or {}

    token_id_rows = meta.get("input_top_logprobs_token_ids")
    if token_id_rows is not None:
        rows = [row for row in token_id_rows if row]
        if not rows:
            raise RuntimeError("teacher response has input_top_logprobs_token_ids but no top-K rows")
        return [int(token_id) for token_id in rows[-1][:top_k]], None

    for field in ("output_top_logprobs", "input_top_logprobs"):
        rows = meta.get(field)
        if rows is None:
            continue
        rows = [row for row in rows if row]
        if not rows:
            continue
        top_k_ids: list[int] = []
        top_k_log_probs: list[float] = []
        for item in rows[-1][:top_k]:
            token_id, log_prob = _extract_token_id_and_logprob(item)
            top_k_ids.append(token_id)
            if log_prob is not None:
                top_k_log_probs.append(log_prob)
        return top_k_ids, top_k_log_probs if len(top_k_log_probs) == len(top_k_ids) else None

    raise RuntimeError(
        "teacher response missing top-K logprobs; expected one of "
        "meta_info.output_top_logprobs, meta_info.input_top_logprobs, "
        "or meta_info.input_top_logprobs_token_ids"
    )


def _extract_student_token(student_output: dict[str, Any], tokenizer: Any) -> tuple[int, float | None, str]:
    text = str(student_output.get("text", ""))
    meta = student_output.get("meta_info", {}) or {}
    output_token_logprobs = meta.get("output_token_logprobs") or []
    if output_token_logprobs:
        item = output_token_logprobs[0]
        if isinstance(item, dict):
            token_id = item.get("token_id", item.get("id"))
            log_prob = item.get("logprob", item.get("log_prob"))
            if token_id is None:
                raise RuntimeError(f"student output_token_logprobs item missing token id: {item!r}")
            return int(token_id), float(log_prob) if log_prob is not None else None, text
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            return int(item[1]), float(item[0]), text
        raise RuntimeError(f"unsupported student output_token_logprobs item shape: {item!r}")

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        raise RuntimeError("student response did not include output_token_logprobs and text encoded to no tokens")
    return int(token_ids[0]), None, text


def _build_teacher_step_payload(prefix_ids: list[int], sampling_params: dict[str, Any], top_k: int) -> dict[str, Any]:
    return {
        "input_ids": list(prefix_ids),
        "sampling_params": {
            "max_new_tokens": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "skip_special_tokens": sampling_params.get("skip_special_tokens", True),
            "no_stop_trim": True,
        },
        "return_logprob": True,
        "logprob_start_len": max(len(prefix_ids) - 1, 0),
        "top_logprobs_num": int(top_k),
    }


def _build_student_step_payload(
    prefix_ids: list[int],
    sampling_params: dict[str, Any],
    req_id: str,
    allowed_token_ids: list[int],
    eos_token_id: int | None,
) -> dict[str, Any]:
    step_sampling_params = dict(sampling_params)
    step_sampling_params["max_new_tokens"] = 1
    step_sampling_params["top_k"] = -1
    custom_params = dict(step_sampling_params.get("custom_params") or {})
    custom_params["tgsopd_req_id"] = req_id
    custom_params["tgsopd_allowed_token_ids"] = list(allowed_token_ids)
    if eos_token_id is not None:
        custom_params["eos_token_id"] = int(eos_token_id)
    step_sampling_params["custom_params"] = custom_params
    rid = encode_tgsopd_paired_rid(req_id, allowed_token_ids, eos_token_id)
    payload = {
        "input_ids": list(prefix_ids),
        "sampling_params": step_sampling_params,
        "return_logprob": True,
        "custom_logit_processor": TGSOPDStaticTopKLogitProcessor.to_str(),
        "rid": rid,
        "routing_key": req_id,
    }
    return payload


def _update_status_from_finish_reason(sample: Sample, meta_info: dict[str, Any], stopped_by_token: bool) -> None:
    finish_reason = (meta_info or {}).get("finish_reason") or {}
    finish_type = finish_reason.get("type")
    if stopped_by_token or finish_type == "stop":
        sample.status = Sample.Status.COMPLETED
    elif finish_type == "abort":
        sample.status = Sample.Status.ABORTED
    else:
        sample.status = Sample.Status.TRUNCATED


def _new_timing() -> dict[str, float]:
    return {
        "teacher_http_ms": 0.0,
        "student_http_ms": 0.0,
        "teacher_topk_parse_ms": 0.0,
        "student_token_parse_ms": 0.0,
        "adapter_ms": 0.0,
        "sample_update_ms": 0.0,
    }


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _timed_add(timing: dict[str, float], key: str, start: float) -> None:
    timing[key] = timing.get(key, 0.0) + _elapsed_ms(start)


def _finalize_timing(timing: dict[str, float], total_start: float, steps: int) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = dict(timing)
    result["total_ms"] = _elapsed_ms(total_start)
    result["steps"] = int(steps)
    result["teacher_http_ms_per_step"] = timing["teacher_http_ms"] / steps if steps else None
    result["student_http_ms_per_step"] = timing["student_http_ms"] / steps if steps else None
    return result


async def generate_paired_decode_tgsopd(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample:
    """Generate a sample through per-token teacher top-K and constrained student calls."""
    if evaluation:
        raise RuntimeError("TGSOPD paired HTTP backend does not support evaluation")
    teacher_router_url = getattr(args, "tgsopd_teacher_router_url", None)

    total_start = time.perf_counter()
    timing = _new_timing()

    if not teacher_router_url:
        raise RuntimeError("TGSOPD paired HTTP backend requires --tgsopd-teacher-router-url")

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
            raise RuntimeError(f"paired HTTP backend did not produce student work for request {req_id} step {step}")

        student_payload = _build_student_step_payload(prefix_ids, sampling_params, req_id, work[0].top_k_ids, eos_token_id)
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
        "backend": "http_strict",
        "req_id": req_id,
        "steps": len(accepted_tokens),
        "teacher_url": teacher_url,
        "student_url": student_url,
        "accepted_token_ids": list(accepted_tokens),
        "teacher_topk_token_ids": teacher_topk_token_ids,
    }
    _timed_add(timing, "sample_update_ms", section_start)
    sample.metadata["tgsopd_paired_decode"]["timing"] = _finalize_timing(timing, total_start, len(accepted_tokens))
    return sample
