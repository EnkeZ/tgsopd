# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Client helpers for the opt-in TGSOPD SGLang Phase 1 session API."""

from __future__ import annotations

import os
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
) -> dict[str, Any]:
    return {
        "session_id": str(session_id),
        "input_ids": [int(x) for x in prefix_ids],
        "sampling_params": {
            "max_new_tokens": int(current_draft_len),
            "temperature": float(sampling_params.get("temperature", 1.0)),
            "top_p": float(sampling_params.get("top_p", 1.0)),
            "top_k": int(sampling_params.get("top_k", -1)),
        },
        "fallback_to_generate": bool(fallback_to_generate),
    }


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
