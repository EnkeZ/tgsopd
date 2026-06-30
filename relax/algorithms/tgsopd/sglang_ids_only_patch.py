# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in compact logprob response patch for TGSOPD teacher replay."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _compact_top_logprobs_to_token_ids(input_top_logprobs: list[Any]) -> list[Any]:
    compact_rows = []
    for row in input_top_logprobs:
        if not row:
            compact_rows.append(row)
            continue
        compact_rows.append([int(item[1]) for item in row if item is not None and len(item) >= 2])
    return compact_rows


def apply_patch() -> None:
    """Patch SGLang tokenizer-manager to emit compact top-K token-id rows.

    The request flag is top-level for API compatibility.  SGLang's pydantic
    request model keeps the extra attribute, but its strict ``SamplingParams``
    rejects unknown keys, so the flag is copied into ``custom_params`` after
    request validation and before tokenization.  The response patch then removes
    detokenized ``input_top_logprobs`` and emits ``input_top_logprobs_token_ids``.
    """

    from sglang.srt.managers import tokenizer_manager

    manager_cls = tokenizer_manager.TokenizerManager
    if getattr(manager_cls.add_logprob_to_meta_info, "_tgsopd_ids_only_patched", False):
        return

    original_create = manager_cls._create_tokenized_object
    original_add = manager_cls.add_logprob_to_meta_info

    def _create_tokenized_object_with_ids_only(
        self,
        obj,
        input_text,
        input_ids,
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
    ):
        requested = bool(getattr(obj, "return_input_top_logprobs_token_ids_only", False))
        if requested:
            sampling_params = getattr(obj, "sampling_params", None)
            if sampling_params is None:
                sampling_params = {}
                obj.sampling_params = sampling_params
            if isinstance(sampling_params, dict):
                custom_params = sampling_params.get("custom_params")
                if not isinstance(custom_params, dict):
                    custom_params = {}
                sampling_params = dict(sampling_params)
                sampling_params["custom_params"] = {
                    **custom_params,
                    "return_input_top_logprobs_token_ids_only": True,
                }
                obj.sampling_params = sampling_params
        return original_create(self, obj, input_text, input_ids, input_embeds, mm_inputs, token_type_ids)

    def _add_logprob_to_meta_info_ids_only(
        self,
        meta_info,
        state,
        top_logprobs_num,
        token_ids_logprob,
        return_text_in_logprobs,
    ):
        original_add(self, meta_info, state, top_logprobs_num, token_ids_logprob, return_text_in_logprobs)
        obj = getattr(state, "obj", None)
        requested = bool(getattr(obj, "return_input_top_logprobs_token_ids_only", False))
        sampling_params = getattr(obj, "sampling_params", None)
        custom_params = None
        if isinstance(sampling_params, dict):
            custom_params = sampling_params.get("custom_params")
        else:
            custom_params = getattr(sampling_params, "custom_params", None)
        requested = requested or bool(
            isinstance(custom_params, dict) and custom_params.get("return_input_top_logprobs_token_ids_only")
        )
        if not requested:
            return
        input_top_logprobs = meta_info.pop("input_top_logprobs", None)
        if input_top_logprobs is None:
            return
        meta_info["input_top_logprobs_token_ids"] = _compact_top_logprobs_to_token_ids(input_top_logprobs)

    _add_logprob_to_meta_info_ids_only._tgsopd_ids_only_patched = True  # type: ignore[attr-defined]
    manager_cls._create_tokenized_object = _create_tokenized_object_with_ids_only
    manager_cls.add_logprob_to_meta_info = _add_logprob_to_meta_info_ids_only
    logger.warning("[TGSOPD] applied SGLang input_top_logprobs ids-only patch")
