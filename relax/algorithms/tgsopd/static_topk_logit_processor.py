# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Static top-K ``CustomLogitProcessor`` for TGSOPD paired HTTP backend."""

from __future__ import annotations

from typing import Any

import torch
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor

from relax.algorithms.tgsopd.student_logit_processor import TGSOPDStudentLogitProcessor


class TGSOPDStaticTopKLogitProcessor(CustomLogitProcessor):
    """Mask each student row to the allowed token ids carried in ``custom_params``.

    This processor is intentionally stateless: the paired HTTP backend computes
    teacher top-K outside SGLang and sends those ids with the one-token student
    request as ``sampling_params.custom_params.tgsopd_allowed_token_ids``.
    """

    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: list[dict[str, Any]] | None = None,
    ) -> torch.Tensor:
        if custom_param_list is None or not custom_param_list:
            raise ValueError("TGSOPDStaticTopKLogitProcessor requires tgsopd_allowed_token_ids in custom_params")
        if len(custom_param_list) != logits.size(0):
            raise ValueError(
                "TGSOPDStaticTopKLogitProcessor custom_params batch size mismatch: "
                f"logits.size(0)={logits.size(0)} custom_params={len(custom_param_list)}"
            )

        for row, params in enumerate(custom_param_list):
            if params is None or "tgsopd_allowed_token_ids" not in params:
                raise ValueError("TGSOPDStaticTopKLogitProcessor requires tgsopd_allowed_token_ids in custom_params")
            allowed_token_ids = params.get("tgsopd_allowed_token_ids")
            eos_token_id = params.get("eos_token_id")
            TGSOPDStudentLogitProcessor._mask_to_topk(logits, row, allowed_token_ids, eos_token_id)
        return logits
