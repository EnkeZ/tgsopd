# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Client helpers for the opt-in TGSOPD SGLang Phase 1 session API."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def is_student_draft_stateful_session_enabled(args: Any) -> bool:
    value = getattr(args, "tgsopd_zmq_draft_stateful_session", None)
    if value is None:
        return _env_flag("TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION", default=False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


@dataclass
class TgsopdStatefulSessionClient:
    worker_url: str
    session_id: str
    mode: str
    enabled: bool = True
    fallback_reason: str | None = None

    @property
    def base_url(self) -> str:
        return self.worker_url.rstrip("/")

    @property
    def generate_url(self) -> str:
        return f"{self.base_url}/tgsopd_session_generate"

    @property
    def reset_url(self) -> str:
        return f"{self.base_url}/tgsopd_session_reset"

    @property
    def close_url(self) -> str:
        return f"{self.base_url}/tgsopd_session_close"


def build_tgsopd_session_generate_payload(
    *,
    session_id: str,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    fallback_to_generate: bool = True,
    base_input_ids: list[int] | None = None,
    append_input_ids: list[int] | None = None,
    expected_prefix_len: int | None = None,
    accepted_token_ids: list[int] | None = None,
    recovery_token_id: int | None = None,
) -> dict[str, Any]:
    payload = {
        "session_id": str(session_id),
        "input_ids": [int(x) for x in prefix_ids],
        "sampling_params": {
            "max_new_tokens": int(current_draft_len),
            "temperature": float(sampling_params.get("temperature", 1.0)),
            "top_p": float(sampling_params.get("top_p", 1.0)),
            "top_k": int(sampling_params.get("top_k", -1)),
        },
        "fallback_to_generate": bool(fallback_to_generate),
        "return_logprob": True,
    }
    if base_input_ids is not None:
        payload["base_input_ids"] = [int(x) for x in base_input_ids]
    if append_input_ids is not None:
        payload["append_input_ids"] = [int(x) for x in append_input_ids]
    if expected_prefix_len is not None:
        payload["expected_prefix_len"] = int(expected_prefix_len)
    if accepted_token_ids is not None:
        payload["accepted_token_ids"] = [int(x) for x in accepted_token_ids]
    if recovery_token_id is not None:
        payload["recovery_token_id"] = int(recovery_token_id)
    return payload


def unwrap_tgsopd_session_generate_response(response: dict[str, Any]) -> dict[str, Any]:
    if not bool(response.get("success", False)):
        reasons = response.get("reasons") or []
        message = response.get("message") or "TGSOPD session generate failed"
        reason_text = ",".join(str(x) for x in reasons) if reasons else "unknown"
        raise RuntimeError(f"{message}: {reason_text}")
    output = response.get("output")
    if not isinstance(output, dict):
        raise RuntimeError("TGSOPD session generate returned no output")
    return output


async def probe_tgsopd_stateful_session(worker_url: str, post_fn: Any) -> tuple[bool, str, list[str]]:
    response = await post_fn(f"{worker_url.rstrip('/')}/tgsopd/direct_worker/probe", {}, headers=None)
    available = bool(response.get("available", False))
    mode = str(response.get("mode", "unavailable") or "unavailable")
    reasons = [str(x) for x in (response.get("reasons") or [])]
    return available, mode, reasons


async def create_tgsopd_stateful_session(
    worker_url: str,
    post_fn: Any,
    *,
    session_id: str,
) -> TgsopdStatefulSessionClient:
    base_url = worker_url.rstrip("/")
    response = await post_fn(
        f"{base_url}/tgsopd_session_create",
        {"session_id": str(session_id), "fallback_to_generate": True},
        headers=None,
    )
    if not bool(response.get("success", False)):
        reasons = response.get("reasons") or []
        message = response.get("message") or "TGSOPD session create failed"
        raise RuntimeError(f"{message}: {','.join(str(x) for x in reasons)}")
    created_session_id = str(response.get("session_id") or session_id)
    mode = str(response.get("mode", "phase1_fallback_only") or "phase1_fallback_only")
    return TgsopdStatefulSessionClient(worker_url=base_url, session_id=created_session_id, mode=mode)


async def generate_tgsopd_stateful_session(
    client: TgsopdStatefulSessionClient,
    post_fn: Any,
    *,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    headers: dict[str, str] | None = None,
    base_input_ids: list[int] | None = None,
    append_input_ids: list[int] | None = None,
    expected_prefix_len: int | None = None,
    accepted_token_ids: list[int] | None = None,
    recovery_token_id: int | None = None,
) -> dict[str, Any]:
    payload = build_tgsopd_session_generate_payload(
        session_id=client.session_id,
        prefix_ids=prefix_ids,
        current_draft_len=current_draft_len,
        sampling_params=sampling_params,
        fallback_to_generate=True,
        base_input_ids=base_input_ids,
        append_input_ids=append_input_ids,
        expected_prefix_len=expected_prefix_len,
        accepted_token_ids=accepted_token_ids,
        recovery_token_id=recovery_token_id,
    )
    response = await post_fn(client.generate_url, payload, headers=headers)
    return unwrap_tgsopd_session_generate_response(response)


def _json_payload_size(payload: Any) -> int:
    return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def build_stateless_generate_payload(
    *,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
) -> dict[str, Any]:
    return {
        "input_ids": [int(x) for x in prefix_ids],
        "sampling_params": {
            "max_new_tokens": int(current_draft_len),
            "temperature": float(sampling_params.get("temperature", 1.0)),
            "top_p": float(sampling_params.get("top_p", 1.0)),
            "top_k": int(sampling_params.get("top_k", -1)),
        },
        "return_logprob": True,
    }


async def measure_stateless_generate_once(
    *,
    worker_url: str,
    post_fn: Any,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    payload = build_stateless_generate_payload(
        prefix_ids=prefix_ids,
        current_draft_len=current_draft_len,
        sampling_params=sampling_params,
    )
    start_time = time.perf_counter()
    response = await post_fn(f"{worker_url.rstrip('/')}/generate", payload, headers=headers)
    latency_ms = (time.perf_counter() - start_time) * 1000.0
    output_ids = response.get("output_ids") or []
    return {
        "ok": True,
        "mode": "stateless_generate",
        "latency_ms": latency_ms,
        "payload_bytes": _json_payload_size(payload),
        "response_bytes": _json_payload_size(response),
        "returned_tokens": len(output_ids),
        "prompt_tokens": (response.get("meta_info") or {}).get("prompt_tokens"),
        "cached_tokens": (response.get("meta_info") or {}).get("cached_tokens"),
    }


async def measure_stateful_session_once(
    *,
    worker_url: str,
    post_fn: Any,
    session_id: str,
    prefix_ids: list[int],
    current_draft_len: int,
    sampling_params: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    start_time = time.perf_counter()
    client = None
    try:
        client = await create_tgsopd_stateful_session(worker_url, post_fn, session_id=session_id)
        output = await generate_tgsopd_stateful_session(
            client,
            post_fn,
            prefix_ids=prefix_ids,
            current_draft_len=current_draft_len,
            sampling_params=sampling_params,
            headers=headers,
        )
        await close_tgsopd_stateful_session(client, post_fn)
    except Exception as exc:
        if client is not None:
            try:
                await close_tgsopd_stateful_session(client, post_fn)
            except Exception:
                pass
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return {
            "ok": False,
            "mode": "stateful_session",
            "latency_ms": latency_ms,
            "error": str(exc),
        }
    latency_ms = (time.perf_counter() - start_time) * 1000.0
    output_ids = output.get("output_ids") or []
    return {
        "ok": True,
        "mode": "stateful_session",
        "latency_ms": latency_ms,
        "payload_bytes": _json_payload_size(
            build_tgsopd_session_generate_payload(
                session_id=session_id,
                prefix_ids=prefix_ids,
                current_draft_len=current_draft_len,
                sampling_params=sampling_params,
                fallback_to_generate=True,
            )
        ),
        "response_bytes": _json_payload_size(output),
        "returned_tokens": len(output_ids),
        "prompt_tokens": (output.get("meta_info") or {}).get("prompt_tokens"),
        "cached_tokens": (output.get("meta_info") or {}).get("cached_tokens"),
    }


async def reset_tgsopd_stateful_session(client: TgsopdStatefulSessionClient, post_fn: Any) -> bool:
    response = await post_fn(client.reset_url, {"session_id": client.session_id}, headers=None)
    return bool(response.get("success", False))


async def close_tgsopd_stateful_session(client: TgsopdStatefulSessionClient, post_fn: Any) -> bool:
    response = await post_fn(client.close_url, {"session_id": client.session_id}, headers=None)
    return bool(response.get("success", False))
