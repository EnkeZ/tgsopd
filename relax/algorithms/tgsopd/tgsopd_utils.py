# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Shared TGSOPD helpers for LP / payload integration."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, Optional


logger = logging.getLogger(__name__)

_DEFAULT_STEP_TIMEOUT_MS = 5000
_ENV_STEP_TIMEOUT_MS = "TGSOPD_STEP_TIMEOUT_MS"


def get_step_timeout_ms(default: int = _DEFAULT_STEP_TIMEOUT_MS) -> int:
    """Per-step ZMQ sync timeout (ms).

    Set via CLI → env in ``apply_tgsopd_server_args``.
    """
    raw = os.environ.get(_ENV_STEP_TIMEOUT_MS)
    if raw is None or raw == "":
        return int(default)
    try:
        return max(1, int(raw))
    except ValueError:
        return int(default)


def notify_coordinator_eos(endpoint: str, req_id: str, timeout_ms: int = 2000) -> None:
    """Tell coordinator the student finished so the teacher LP stops
    waiting."""
    if not endpoint or not req_id:
        return
    from relax.algorithms.tgsopd.channel import StudentChannel

    worker_id = f"eos_notify_{os.getpid()}_{threading.get_ident()}"
    ch = StudentChannel(endpoint, worker_id=worker_id, timeout_ms=timeout_ms)
    try:
        ch.connect()
        ch.notify_eos_and_wait(req_id)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[TGSOPD] notify_coordinator_eos failed req={req_id}: {e}")
    finally:
        ch.close()


def resolve_tgsopd_req_id(param: Optional[Dict[str, Any]]) -> Optional[str]:
    """Resolve coordinator pairing id from LP ``custom_params`` row."""
    if not param:
        return None
    req_id = param.get("tgsopd_req_id")
    if req_id:
        return str(req_id)
    req = param.get("__req__")
    if req is not None:
        rid = getattr(req, "rid", None)
        if rid:
            return str(rid)
    return None


def resolve_eos_token_id(param: Optional[Dict[str, Any]], default: Optional[int] = None) -> Optional[int]:
    """Best-effort EOS id for LP fallback paths."""
    if param:
        eos = param.get("eos_token_id")
        if eos is not None:
            return int(eos)
        req = param.get("__req__")
        if req is not None:
            eos_token_ids = getattr(req, "eos_token_ids", None)
            if eos_token_ids:
                return int(next(iter(eos_token_ids)))
    if default is None:
        return None
    return int(default)
