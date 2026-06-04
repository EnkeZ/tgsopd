# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import argparse
from argparse import Namespace

from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments
from relax.algorithms.tgsopd.native_engine_actor import _draft_replay_result_to_dict
from relax.algorithms.tgsopd.native_engine_generate import apply_draft_replay_result_to_sample


class FakeSample:
    def __init__(self):
        self.tokens = [10]
        self.rollout_tokens = [10]
        self.response_length = 0
        self.response = ""
        self.rollout_log_probs = None
        self.teacher_topk_token_ids = []
        self.metadata = {}


class FakeTokenizer:
    def decode(self, token_ids, skip_special_tokens=True):
        return "|".join(str(x) for x in token_ids)


def test_tgsopd_native_teacher_forced_replay_cli_defaults():
    parser = argparse.ArgumentParser()
    add_tgsopd_arguments(parser)

    args = parser.parse_args([])

    assert args.tgsopd_native_decode_mode == "strict"
    assert args.tgsopd_native_student_draft_len == 4


def test_tgsopd_native_teacher_forced_replay_cli_parses_mode():
    parser = argparse.ArgumentParser()
    add_tgsopd_arguments(parser)

    args = parser.parse_args(
        [
            "--tgsopd-native-decode-mode",
            "student-draft-replay",
            "--tgsopd-native-student-draft-len",
            "8",
        ]
    )

    assert args.tgsopd_native_decode_mode == "student-draft-replay"
    assert args.tgsopd_native_student_draft_len == 8


def test_draft_replay_result_to_dict_shape_from_fake_result():
    trace = Namespace(
        chunk_index=0,
        prefix_ids=[10],
        candidate_token_ids=[2, 3],
        accepted_token_ids=[2, 3],
        rejected_token_id=None,
        recovery_token_id=None,
        teacher_topk_token_ids=[[2, 8], [3, 8]],
        student_draft_logprobs=[-0.2, -0.3],
        accepted_logprobs=[-0.2, -0.3],
        recovery_logprob=None,
        student_draft_ms=12.0,
        teacher_replay_ms=20.0,
        recovery_ms=0.0,
    )
    result = Namespace(
        prompt_ids=[10],
        generated_ids=[2, 3],
        student_logprobs=[-0.2, -0.3],
        teacher_topk_token_ids=[[2, 8], [3, 8]],
        total_tokens_per_second=10.0,
        acceptance_rate=1.0,
        drafted_tokens=2,
        accepted_tokens=2,
        recovery_tokens=0,
        rejected_chunks=0,
        traces=[trace],
    )

    as_dict = _draft_replay_result_to_dict(result)

    assert as_dict["generated_ids"] == [2, 3]
    assert as_dict["teacher_topk_token_ids"] == [[2, 8], [3, 8]]
    assert as_dict["acceptance_rate"] == 1.0
    assert as_dict["traces"][0]["candidate_token_ids"] == [2, 3]
    assert as_dict["traces"][0]["teacher_replay_ms"] == 20.0


def test_apply_draft_replay_result_to_sample_records_metrics():
    sample = FakeSample()
    result = Namespace(
        prompt_ids=[10],
        generated_ids=[2, 3],
        student_logprobs=[-0.2, -0.3],
        teacher_topk_token_ids=[[2, 8], [3, 8]],
        total_tokens_per_second=12.5,
        acceptance_rate=1.0,
        drafted_tokens=2,
        accepted_tokens=2,
        recovery_tokens=0,
        rejected_chunks=0,
        traces=[],
    )

    updated = apply_draft_replay_result_to_sample(sample, result, FakeTokenizer())

    assert updated.tokens == [10, 2, 3]
    assert updated.rollout_tokens == [10, 2, 3]
    assert updated.response_length == 2
    assert updated.response == "2|3"
    assert updated.rollout_log_probs == [-0.2, -0.3]
    assert updated.teacher_topk_token_ids == [[2, 8], [3, 8]]
    assert updated.metadata["tgsopd_native"]["mode"] == "student-draft-replay"
    assert updated.metadata["tgsopd_native"]["acceptance_rate"] == 1.0
    assert updated.metadata["tgsopd_native"]["teacher_replay_chunks"] == 0
