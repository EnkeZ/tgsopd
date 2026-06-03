# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Monkey-patch SGLang ``Req`` so TGSOPD custom_params survive router forwarding.

Problem
=======

Student rollout posts to the SGLang **router**, while the teacher fanout posts
directly to the teacher engine. In practice the router may drop nested
``sampling_params.custom_params`` while still forwarding top-level
``custom_logit_processor``. The student LP then connects to the coordinator but
never sends ``STU`` (``items`` is empty), leaving ``paired_steps=0``.

Mitigation
==========

When a request carries ``custom_logit_processor``, ensure
``sampling_params.custom_params`` is a dict and seed ``tgsopd_req_id`` from
``rid`` (set by :func:`inject_tgsopd_payload` to ``sample.session_id``).

Must run inside the SGLang **scheduler subprocess** before any ``Req`` is
created — see :func:`relax.backends.sglang.sglang_engine.launch_server_process`.
"""

from __future__ import annotations

import copy
import logging

logger = logging.getLogger(__name__)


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
            if rid and "tgsopd_req_id" not in sampling_params.custom_params:
                sampling_params.custom_params = sampling_params.custom_params | {
                    "tgsopd_req_id": str(rid),
                }

        return _orig_init(self, *args, **kwargs)

    _patched_init._tgsopd_patched = True  # type: ignore[attr-defined]
    schedule_batch.Req.__init__ = _patched_init  # type: ignore[method-assign]
    logger.warning("[TGSOPD] applied SGLang Req custom_params/rid patch")
