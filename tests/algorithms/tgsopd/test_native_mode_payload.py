# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import pytest

from relax.algorithms.tgsopd.sglang_integration import (
    inject_tgsopd_payload,
    is_tgsopd_legacy_mode,
    is_tgsopd_native_mode,
)
from relax.algorithms.tgsopd.teacher_fanout import has_tgsopd_teacher


def _sample():
    return SimpleNamespace(metadata={}, session_id="session-a", uid="uid-a", id="id-a")


def _args(mode: str) -> Namespace:
    return Namespace(
        use_tgsopd=True,
        tgsopd_mode=mode,
        tgsopd_top_k=16,
        tgsopd_teacher_temperature=1.0,
        tgsopd_teacher_load="/models/teacher",
        eos_token_id=151643,
    )


def test_mode_predicates():
    assert is_tgsopd_legacy_mode(_args("legacy-zmq"))
    assert not is_tgsopd_native_mode(_args("legacy-zmq"))
    assert is_tgsopd_native_mode(_args("native-sglang"))
    assert not is_tgsopd_legacy_mode(_args("native-sglang"))


def test_native_payload_uses_tgsopd_field_and_no_custom_logit_processor():
    payload = {"sampling_params": {}}
    sampling_params = payload["sampling_params"]

    inject_tgsopd_payload(payload, sampling_params, _args("native-sglang"), _sample(), role="student")

    assert "custom_logit_processor" not in payload
    assert "custom_params" not in sampling_params
    assert payload["tgsopd"] == {
        "enabled": True,
        "mode": "native_sglang",
        "teacher_model_path": "/models/teacher",
        "top_k": 16,
        "teacher_temperature": 1.0,
        "require_same_tokenizer": True,
        "return_teacher_logprobs": True,
        "return_teacher_topk": True,
    }


def test_native_payload_requires_teacher_model_path():
    args = _args("native-sglang")
    args.tgsopd_teacher_load = None

    with pytest.raises(ValueError, match="requires --tgsopd-teacher-load"):
        inject_tgsopd_payload({}, {}, args, _sample(), role="student")


def test_sample_update_from_meta_info_extracts_native_teacher_topk():
    from relax.utils.types import Sample

    sample = Sample()
    sample.update_from_meta_info(
        Namespace(sglang_speculative_algorithm=None),
        {
            "finish_reason": {"type": "stop"},
            "tgsopd_teacher_topk_token_ids": [[220, 5], [16, 17]],
        },
    )

    assert sample.teacher_topk_token_ids == [[220, 5], [16, 17]]
    assert sample.status == Sample.Status.COMPLETED


def test_convert_samples_to_train_data_carries_native_teacher_topk():
    from relax.utils.types import Sample
    from relax.utils.utils import convert_samples_to_train_data

    args = SimpleNamespace(
        custom_reward_post_process_path=None,
        advantage_estimator="grpo",
        rewards_normalization=False,
        reward_key=None,
        multimodal_keys=None,
        debug_train_only=True,
    )
    sample = Sample(
        tokens=[10, 11, 220, 16],
        response_length=2,
        reward=1.0,
        teacher_topk_token_ids=[[220, 5], [16, 17]],
    )

    train_data = convert_samples_to_train_data(args, [sample])

    assert train_data["teacher_topk_token_ids"] == [[220, 5, 16, 17]]
    assert train_data["teacher_topk_k"] == [2]


def test_teacher_fanout_disabled_for_native_mode():
    args = _args("native-sglang")
    args.tgsopd_teacher_router_url = "http://127.0.0.1:30010"

    assert not has_tgsopd_teacher(args)


def test_teacher_fanout_enabled_for_legacy_mode_with_url():
    args = _args("legacy-zmq")
    args.tgsopd_teacher_router_url = "http://127.0.0.1:30010"

    assert has_tgsopd_teacher(args)
