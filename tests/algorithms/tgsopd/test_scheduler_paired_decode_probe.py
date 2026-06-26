# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
import types
from argparse import ArgumentParser, Namespace
from types import SimpleNamespace

from relax.algorithms.tgsopd.arguments import add_tgsopd_arguments
from relax.algorithms.tgsopd.sglang_integration import inject_tgsopd_payload, validate_tgsopd_tokenizer_compatibility
from relax.algorithms.tgsopd.sglang_req_patch import apply_patch
from relax.algorithms.tgsopd.tgsopd_utils import resolve_eos_token_id, resolve_tgsopd_req_id
from relax.engine.rollout.sglang_rollout import (
    _record_tgsopd_scheduler_probe_metadata,
    _run_paired_decode_generate,
    _should_use_tgsopd_paired_scheduler,
)
from relax.utils.types import Sample


def test_paired_backend_function_path_argument_is_registered():
    parser = add_tgsopd_arguments(ArgumentParser())

    default_args = parser.parse_args([])
    enabled_args = parser.parse_args(
        ["--tgsopd-paired-backend-function-path", "tests.fake_paired_backend.generate"]
    )

    assert default_args.tgsopd_paired_backend_function_path is None
    assert enabled_args.tgsopd_paired_backend_function_path == "tests.fake_paired_backend.generate"


def test_validate_tgsopd_tokenizer_compatibility_rejects_mismatched_probe_encoding(monkeypatch):
    class FakeTokenizer:
        def __init__(self, name):
            self.name_or_path = name
            self.vocab_size = 4
            self.eos_token = "<eos>"
            self.eos_token_id = 3
            self.pad_token = "<pad>"
            self.pad_token_id = 0
            self.bos_token = "<bos>"
            self.bos_token_id = 1
            self.unk_token = "<unk>"
            self.unk_token_id = 2

        def encode(self, text, add_special_tokens=False):
            if self.name_or_path == "student":
                return [ord(ch) for ch in text]
            return [ord(ch) + 1 for ch in text]

    monkeypatch.setattr(
        "relax.algorithms.tgsopd.sglang_integration.AutoTokenizer.from_pretrained",
        lambda path, trust_remote_code=True: FakeTokenizer(path),
    )
    args = Namespace(use_tgsopd=True, hf_checkpoint="student", tgsopd_teacher_load="teacher")

    try:
        validate_tgsopd_tokenizer_compatibility(args)
    except ValueError as e:
        assert "requires tokenizer-compatible" in str(e)
        assert "probe_text" in str(e)
    else:
        raise AssertionError("expected tokenizer compatibility check to reject mismatched encodings")


def test_validate_tgsopd_tokenizer_compatibility_allows_matching_probe_encoding(monkeypatch):
    class FakeTokenizer:
        vocab_size = 4
        eos_token = "<eos>"
        eos_token_id = 3
        pad_token = "<pad>"
        pad_token_id = 0
        bos_token = "<bos>"
        bos_token_id = 1
        unk_token = "<unk>"
        unk_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return [ord(ch) for ch in text]

    monkeypatch.setattr(
        "relax.algorithms.tgsopd.sglang_integration.AutoTokenizer.from_pretrained",
        lambda path, trust_remote_code=True: FakeTokenizer(),
    )
    args = Namespace(use_tgsopd=True, hf_checkpoint="student", tgsopd_teacher_load="teacher")

    validate_tgsopd_tokenizer_compatibility(args)


def test_inject_tgsopd_payload_sets_student_scheduler_metadata():
    payload = {}
    sampling_params = {"temperature": 0.7}
    args = Namespace(use_tgsopd=True, eos_token_id=2)
    sample = SimpleNamespace(metadata={}, session_id="req-1")

    inject_tgsopd_payload(payload, sampling_params, args, sample, role="student")

    assert payload["rid"] == "req-1"
    assert payload["routing_key"] == "req-1"
    assert payload["custom_logit_processor"]
    assert sampling_params["custom_params"]["tgsopd_req_id"] == "req-1"
    assert sampling_params["custom_params"]["eos_token_id"] == 2
    assert sample.metadata["tgsopd_req_id"] == "req-1"


def test_inject_tgsopd_payload_omits_eos_token_id_when_args_do_not_define_it():
    payload = {}
    sampling_params = {"temperature": 0.7}
    args = Namespace(use_tgsopd=True)
    sample = SimpleNamespace(metadata={}, session_id="req-1")

    inject_tgsopd_payload(payload, sampling_params, args, sample, role="student")

    assert "eos_token_id" not in sampling_params["custom_params"]
    assert resolve_eos_token_id(
        {
            **sampling_params["custom_params"],
            "__req__": SimpleNamespace(eos_token_ids={151645}),
        }
    ) == 151645


def test_inject_tgsopd_payload_sets_teacher_scheduler_metadata_and_forces_greedy():
    payload = {}
    sampling_params = {"temperature": 0.7, "top_k": 20, "top_p": 0.9}
    args = Namespace(
        use_tgsopd=True,
        eos_token_id=2,
        tgsopd_top_k=16,
        tgsopd_teacher_temperature=0.8,
    )
    sample = SimpleNamespace(metadata={}, session_id="req-1")

    inject_tgsopd_payload(payload, sampling_params, args, sample, role="teacher")

    assert payload["rid"] == "req-1"
    assert payload["routing_key"] == "req-1"
    assert payload["custom_logit_processor"]
    assert sampling_params["temperature"] == 0.0
    assert sampling_params["top_k"] == 1
    assert sampling_params["top_p"] == 1.0
    assert sampling_params["custom_params"]["tgsopd_req_id"] == "req-1"
    assert sampling_params["custom_params"]["tgsopd_top_k"] == 16
    assert sampling_params["custom_params"]["tgsopd_teacher_temperature"] == 0.8
    assert sampling_params["custom_params"]["eos_token_id"] == 2


def _install_fake_sglang_req(monkeypatch):
    calls = []

    class FakeReq:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

    schedule_batch = types.ModuleType("sglang.srt.managers.schedule_batch")
    schedule_batch.Req = FakeReq
    managers = types.ModuleType("sglang.srt.managers")
    managers.schedule_batch = schedule_batch
    srt = types.ModuleType("sglang.srt")
    srt.managers = managers
    sglang = types.ModuleType("sglang")
    sglang.srt = srt

    monkeypatch.setitem(sys.modules, "sglang", sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", managers)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_batch", schedule_batch)
    return schedule_batch, calls


def test_sglang_req_patch_seeds_tgsopd_req_id_from_rid_when_custom_params_are_missing(monkeypatch):
    schedule_batch, calls = _install_fake_sglang_req(monkeypatch)
    apply_patch()
    sampling_params = SimpleNamespace(custom_params=None)

    schedule_batch.Req(rid="req-1", sampling_params=sampling_params, custom_logit_processor="lp")

    patched_sampling_params = calls[0][1]["sampling_params"]
    assert patched_sampling_params is not sampling_params
    assert patched_sampling_params.custom_params == {"tgsopd_req_id": "req-1"}


def test_sglang_req_patch_preserves_existing_tgsopd_req_id(monkeypatch):
    schedule_batch, calls = _install_fake_sglang_req(monkeypatch)
    apply_patch()
    sampling_params = SimpleNamespace(custom_params={"tgsopd_req_id": "explicit", "eos_token_id": 2})

    schedule_batch.Req(rid="req-1", sampling_params=sampling_params, custom_logit_processor="lp")

    patched_sampling_params = calls[0][1]["sampling_params"]
    assert patched_sampling_params.custom_params == {"tgsopd_req_id": "explicit", "eos_token_id": 2}


def test_sglang_req_patch_does_not_touch_request_without_custom_logit_processor(monkeypatch):
    schedule_batch, calls = _install_fake_sglang_req(monkeypatch)
    apply_patch()
    sampling_params = SimpleNamespace(custom_params=None)

    schedule_batch.Req(rid="req-1", sampling_params=sampling_params, custom_logit_processor=None)

    patched_sampling_params = calls[0][1]["sampling_params"]
    assert patched_sampling_params is sampling_params
    assert patched_sampling_params.custom_params is None


def test_sglang_req_patch_supports_positional_req_init_signature(monkeypatch):
    schedule_batch, calls = _install_fake_sglang_req(monkeypatch)
    apply_patch()
    sampling_params = SimpleNamespace(custom_params=None)
    args = ["req-1", None, None, sampling_params]
    args.extend([None] * 10)
    args.append("lp")

    schedule_batch.Req(*args)

    patched_args = calls[0][0]
    patched_sampling_params = patched_args[3]
    assert patched_sampling_params is not sampling_params
    assert patched_sampling_params.custom_params == {"tgsopd_req_id": "req-1"}


def test_resolve_tgsopd_req_id_falls_back_to_scheduler_req_rid():
    assert resolve_tgsopd_req_id({"tgsopd_req_id": "custom"}) == "custom"
    assert resolve_tgsopd_req_id({"__req__": SimpleNamespace(rid="rid-1")}) == "rid-1"
    assert resolve_tgsopd_req_id({}) is None
    assert resolve_tgsopd_req_id(None) is None


def test_resolve_eos_token_id_does_not_default_to_token_zero_when_unknown():
    assert resolve_eos_token_id({}) is None
    assert resolve_eos_token_id(None) is None
    assert resolve_eos_token_id({"__req__": SimpleNamespace(eos_token_ids=set())}) is None
    assert resolve_eos_token_id({"__req__": SimpleNamespace(eos_token_ids={151645})}) == 151645
    assert resolve_eos_token_id({"eos_token_id": 2}) == 2



def test_student_mask_to_topk_does_not_allow_eos_unless_teacher_allows_it():
    import torch

    from relax.algorithms.tgsopd.student_logit_processor import TGSOPDStudentLogitProcessor

    logits = torch.tensor([[0.0, 1.0, 2.0, 100.0]])

    TGSOPDStudentLogitProcessor._mask_to_topk(logits, row=0, top_k_ids=[1, 2], eos_token_id=3)

    assert torch.isneginf(logits[0, 0])
    assert logits[0, 1].item() == 1.0
    assert logits[0, 2].item() == 2.0
    assert torch.isneginf(logits[0, 3])


def test_student_mask_to_topk_keeps_eos_when_teacher_allows_it():
    import torch

    from relax.algorithms.tgsopd.student_logit_processor import TGSOPDStudentLogitProcessor

    logits = torch.tensor([[0.0, 1.0, 2.0, 100.0]])

    TGSOPDStudentLogitProcessor._mask_to_topk(logits, row=0, top_k_ids=[1, 3], eos_token_id=3)

    assert torch.isneginf(logits[0, 0])
    assert logits[0, 1].item() == 1.0
    assert torch.isneginf(logits[0, 2])
    assert logits[0, 3].item() == 100.0


def test_extract_teacher_data_uses_output_token_logprobs_for_fanout_generate_response():
    from relax.algorithms.tgsopd.teacher_fanout import extract_teacher_data_to_sample

    sample = SimpleNamespace(metadata={})
    teacher_output = {
        "meta_info": {
            "output_token_logprobs": [
                [-1.0, 101, " A"],
                [-2.0, 102, " B"],
                [-3.0, 103, " C"],
            ]
        }
    }

    extract_teacher_data_to_sample(sample, teacher_output, response_length=2, top_k=0)

    assert sample.teacher_log_probs == [-2.0, -3.0]
    assert sample.teacher_topk_token_ids == []
    assert "tgsopd_teacher_fallback" not in sample.metadata

def test_should_use_tgsopd_paired_scheduler_is_disabled_for_evaluation_and_custom_generate():
    assert _should_use_tgsopd_paired_scheduler(
        Namespace(use_tgsopd=True, tgsopd_paired_scheduler=True, custom_generate_function_path=None),
        SimpleNamespace(generate_function_path=None),
        evaluation=False,
    )
    assert not _should_use_tgsopd_paired_scheduler(
        Namespace(use_tgsopd=True, tgsopd_paired_scheduler=True, custom_generate_function_path=None),
        SimpleNamespace(generate_function_path=None),
        evaluation=True,
    )
    assert not _should_use_tgsopd_paired_scheduler(
        Namespace(use_tgsopd=True, tgsopd_paired_scheduler=True, custom_generate_function_path="custom.generate"),
        SimpleNamespace(generate_function_path=None),
        evaluation=False,
    )
    assert not _should_use_tgsopd_paired_scheduler(
        Namespace(use_tgsopd=True, tgsopd_paired_scheduler=True, custom_generate_function_path=None),
        SimpleNamespace(generate_function_path="sample.generate"),
        evaluation=False,
    )
    assert not _should_use_tgsopd_paired_scheduler(
        Namespace(use_tgsopd=True, tgsopd_paired_scheduler=False, custom_generate_function_path=None),
        SimpleNamespace(generate_function_path=None),
        evaluation=False,
    )


async def test_run_paired_decode_generate_calls_injected_backend(monkeypatch):
    sample = Sample(prompt="prompt", metadata={"tgsopd_req_id": "req-1"})
    args = Namespace(tgsopd_step_timeout_ms=1000, tgsopd_paired_backend_function_path="tests.fake_backend")
    sampling_params = {"max_new_tokens": 3}
    calls = []

    async def fake_backend(backend_args, backend_sample, backend_sampling_params, evaluation=False):
        calls.append((backend_args, backend_sample, backend_sampling_params, evaluation))
        backend_sample.response = " backend"
        backend_sample.response_length = 3
        backend_sample.metadata["tgsopd_paired_decode"] = {"backend": "injected"}
        return backend_sample

    monkeypatch.setattr("relax.engine.rollout.sglang_rollout.load_function", lambda path: fake_backend)

    result = await _run_paired_decode_generate(args, sample, sampling_params, evaluation=True)

    assert result is sample
    assert sample.response == " backend"
    assert sample.response_length == 3
    assert sample.metadata["tgsopd_paired_decode"] == {"backend": "injected"}
    assert calls == [(args, sample, sampling_params, True)]


async def test_run_paired_decode_generate_supports_metadata_dry_run_backend():
    sample = Sample(prompt="prompt", metadata={"tgsopd_req_id": "req-1"})
    sample.tokens = [1, 2]
    sample.rollout_tokens = [1, 2]
    sample.metadata["tgsopd_paired_dry_run"] = {
        "teacher_topk_token_ids": [[10, 11], [12, 13]],
        "teacher_topk_log_probs": [[-0.1, -0.2], [-0.3, -0.4]],
        "student_token_ids": [11, 13],
        "text": " dry-run",
    }
    args = Namespace(tgsopd_step_timeout_ms=1000)

    result = await _run_paired_decode_generate(args, sample, {"max_new_tokens": 2}, evaluation=False)

    assert result is sample
    assert sample.response == " dry-run"
    assert sample.response_length == 2
    assert sample.tokens == [1, 2, 11, 13]
    assert sample.rollout_tokens == [1, 2, 11, 13]
    assert sample.teacher_topk_token_ids == [[10, 11], [12, 13]]
    assert sample.teacher_log_probs == [-0.2, -0.4]
    assert sample.metadata["tgsopd_paired_decode"]["backend"] == "metadata_dry_run"
    assert sample.metadata["tgsopd_paired_decode"]["steps"] == 2


async def test_run_paired_decode_generate_fails_fast_without_execution_backend():
    sample = Sample(prompt="prompt", metadata={"tgsopd_req_id": "req-1"})
    args = Namespace(tgsopd_step_timeout_ms=1000)

    try:
        await _run_paired_decode_generate(args, sample, {"max_new_tokens": 1}, evaluation=False)
    except NotImplementedError as e:
        assert "paired-decode scheduler execution is not implemented" in str(e)
        assert "TGSOPD_PAIRED_SCHEDULER=1" in str(e)
    else:
        raise AssertionError("expected paired scheduler execution skeleton to fail fast")


def test_record_tgsopd_scheduler_probe_metadata_marks_normal_generate_path(monkeypatch):
    monkeypatch.setenv("TGSOPD_SCHEDULER_PROBE", "1")
    args = Namespace(use_tgsopd=True, tgsopd_zmq_draft_verify=False, custom_generate_function_path=None)
    payload = {
        "rid": "req-1",
        "routing_key": "req-1",
        "custom_logit_processor": "lp",
        "sampling_params": {"custom_params": {"tgsopd_req_id": "req-1"}},
    }
    sample = SimpleNamespace(metadata={"tgsopd_req_id": "req-1"}, response_length=7)

    _record_tgsopd_scheduler_probe_metadata(
        sample,
        args,
        payload,
        evaluation=False,
        teacher_fanout_enabled=True,
        teacher_output_received=True,
    )

    probe = sample.metadata["tgsopd_scheduler_probe"]
    assert probe == {
        "path": "sglang_rollout.generate",
        "draft_verify": False,
        "custom_generate_function_path": None,
        "req_id": "req-1",
        "payload_has_rid": True,
        "payload_has_routing_key": True,
        "payload_has_custom_logit_processor": True,
        "payload_custom_params_has_req_id": True,
        "teacher_fanout_enabled": True,
        "teacher_output_received": True,
        "response_length": 7,
    }


def test_record_tgsopd_scheduler_probe_metadata_marks_paired_scheduler_path(monkeypatch):
    monkeypatch.setenv("TGSOPD_SCHEDULER_PROBE", "1")
    args = Namespace(
        use_tgsopd=True,
        tgsopd_zmq_draft_verify=False,
        tgsopd_paired_scheduler=True,
        custom_generate_function_path=None,
    )
    payload = {
        "rid": "req-1",
        "routing_key": "req-1",
        "custom_logit_processor": "lp",
        "sampling_params": {"custom_params": {"tgsopd_req_id": "req-1"}},
    }
    sample = SimpleNamespace(metadata={"tgsopd_req_id": "req-1"}, response_length=7)

    _record_tgsopd_scheduler_probe_metadata(
        sample,
        args,
        payload,
        evaluation=False,
        teacher_fanout_enabled=True,
        teacher_output_received=True,
    )

    probe = sample.metadata["tgsopd_scheduler_probe"]
    assert probe == {
        "path": "sglang_rollout.generate",
        "draft_verify": False,
        "custom_generate_function_path": None,
        "req_id": "req-1",
        "payload_has_rid": True,
        "payload_has_routing_key": True,
        "payload_has_custom_logit_processor": True,
        "payload_custom_params_has_req_id": True,
        "teacher_fanout_enabled": True,
        "teacher_output_received": True,
        "response_length": 7,
        "scheduler_control_plane": "paired_decode_scheduler",
        "control_plane_preview": True,
        "execution_enabled": False,
        "stateful": True,
        "row_level_unblock": True,
        "legacy_lp_path": True,
    }


def test_record_tgsopd_scheduler_probe_metadata_is_disabled_without_env(monkeypatch):
    monkeypatch.delenv("TGSOPD_SCHEDULER_PROBE", raising=False)
    args = Namespace(use_tgsopd=True, tgsopd_zmq_draft_verify=False, custom_generate_function_path=None)
    sample = SimpleNamespace(metadata={"tgsopd_req_id": "req-1"}, response_length=7)

    _record_tgsopd_scheduler_probe_metadata(
        sample,
        args,
        {"sampling_params": {}},
        evaluation=False,
        teacher_fanout_enabled=True,
        teacher_output_received=True,
    )

    assert "tgsopd_scheduler_probe" not in sample.metadata
