# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Monkey-patch SGLang ``Req`` so TGSOPD custom_params survive router
forwarding.

Problem:

Student rollout posts to the SGLang **router**, while the teacher fanout posts
directly to the teacher engine. In practice the router may drop nested
``sampling_params.custom_params`` while still forwarding top-level
``custom_logit_processor``. The student LP then connects to the coordinator but
never sends ``STU`` (``items`` is empty), leaving ``paired_steps=0``.

Mitigation:

When a request carries ``custom_logit_processor``, ensure
``sampling_params.custom_params`` is a dict and seed ``tgsopd_req_id`` from
``rid`` (set by :func:`inject_tgsopd_payload` to ``sample.session_id``).

Must run inside the SGLang **scheduler subprocess** before any ``Req`` is
created — see :func:`relax.backends.sglang.sglang_engine.launch_server_process`.
"""

from __future__ import annotations

import base64
import copy
import json
import logging
from typing import Any


logger = logging.getLogger(__name__)

_TGSOPD_PAIRED_RID_PREFIX = "tgsopd-paired:"


def encode_tgsopd_paired_rid(
    req_id: str,
    allowed_token_ids: list[int],
    eos_token_id: int | None = None,
) -> str:
    """Encode paired static-topK params into ``rid`` as a router-safe fallback."""
    payload: dict[str, Any] = {
        "tgsopd_req_id": str(req_id),
        "tgsopd_allowed_token_ids": [int(token_id) for token_id in allowed_token_ids],
    }
    if eos_token_id is not None:
        payload["eos_token_id"] = int(eos_token_id)
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{_TGSOPD_PAIRED_RID_PREFIX}{encoded}"


def decode_tgsopd_paired_rid(rid: str) -> dict[str, Any] | None:
    """Decode paired static-topK params from ``rid`` when present."""
    if not isinstance(rid, str) or not rid.startswith(_TGSOPD_PAIRED_RID_PREFIX):
        return None
    encoded = rid[len(_TGSOPD_PAIRED_RID_PREFIX) :]
    padding = "=" * (-len(encoded) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode((encoded + padding).encode("ascii")).decode("utf-8"))
    except Exception:
        logger.warning("[TGSOPD] failed to decode paired rid fallback", exc_info=True)
        return None
    if not isinstance(payload, dict) or "tgsopd_allowed_token_ids" not in payload:
        return None
    return payload


def apply_patch() -> None:
    """Patch ``schedule_batch.Req.__init__`` once per process."""
    from sglang.srt.managers import schedule_batch

    if getattr(schedule_batch.Req.__init__, "_tgsopd_patched", False):
        return

    _orig_init = schedule_batch.Req.__init__

    def _patched_init(self, *args, **kwargs):
        sampling_params = kwargs.get("sampling_params")
        if sampling_params is None and len(args) >= 4:
            sampling_params = args[3]

        rid = kwargs.get("rid")
        if rid is None and args:
            rid = args[0]

        custom_logit_processor = kwargs.get("custom_logit_processor")
        if custom_logit_processor is None and len(args) >= 15:
            custom_logit_processor = args[14]

        if custom_logit_processor is not None and sampling_params is not None:
            if not isinstance(getattr(sampling_params, "custom_params", None), dict):
                sampling_params = copy.copy(sampling_params)
                sampling_params.custom_params = {}
                if "sampling_params" in kwargs:
                    kwargs["sampling_params"] = sampling_params
                else:
                    args = list(args)
                    args[3] = sampling_params
                    args = tuple(args)
            paired_params = decode_tgsopd_paired_rid(str(rid)) if rid else None
            if paired_params is not None:
                sampling_params.custom_params = sampling_params.custom_params | paired_params
            elif rid and "tgsopd_req_id" not in sampling_params.custom_params:
                sampling_params.custom_params = sampling_params.custom_params | {
                    "tgsopd_req_id": str(rid),
                }

        return _orig_init(self, *args, **kwargs)

    _patched_init._tgsopd_patched = True  # type: ignore[attr-defined]
    schedule_batch.Req.__init__ = _patched_init  # type: ignore[method-assign]
    logger.warning("[TGSOPD] applied SGLang Req custom_params/rid patch")


def is_paired_native_request(req: Any) -> bool:
    """Return True if *req* was sent by the native scheduler paired backend."""
    if not hasattr(req, "sampling_params"):
        return False
    custom = getattr(req.sampling_params, "custom_params", None)
    if not isinstance(custom, dict):
        return False
    return bool(custom.get("tgsopd_paired_native"))
