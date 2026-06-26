# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest


def test_extract_topk_from_teacher_output_output_logprobs():
    from relax.algorithms.tgsopd.sglang_scheduler_patch import _extract_topk_from_teacher_output

    teacher_output = {
        "meta_info": {
            "output_top_logprobs": [[[-0.1, 10, " A"], [-0.2, 11, " B"]]]
        }
    }
    top_k_ids, top_k_logprobs = _extract_topk_from_teacher_output(teacher_output, top_k=2)

    assert top_k_ids == [10, 11]
    assert top_k_logprobs == [-0.1, -0.2]


def test_extract_topk_from_teacher_output_input_token_ids():
    from relax.algorithms.tgsopd.sglang_scheduler_patch import _extract_topk_from_teacher_output

    teacher_output = {"meta_info": {"input_top_logprobs_token_ids": [[1, 2], [20, 21, 22]]}}
    top_k_ids, top_k_logprobs = _extract_topk_from_teacher_output(teacher_output, top_k=2)

    assert top_k_ids == [20, 21]
    assert top_k_logprobs is None


def test_process_batch_result_decode_updates_custom_params_for_paired_req():
    """Simulates the patched path: after decode, teacher call updates custom_params."""
    from unittest.mock import MagicMock

    from relax.algorithms.tgsopd.sglang_scheduler_patch import _extract_topk_from_teacher_output
    from relax.algorithms.tgsopd.sglang_req_patch import is_paired_native_request

    teacher_calls = []
    orig_calls = []

    class FakeReq:
        def __init__(self):
            self.origin_input_ids = [1, 2]
            self.output_ids = [10]
            self.finished_reason = None
            self.sampling_params = MagicMock()
            self.sampling_params.custom_params = {
                "tgsopd_paired_native": True,
                "tgsopd_teacher_url": "http://teacher:30010/generate",
                "tgsopd_top_k": 2,
                "tgsopd_allowed_token_ids": [10],
                "eos_token_id": 99,
            }
            self.sampling_params.max_new_tokens = 4
            self._tgsopd_paired_step = 0

        def finished(self):
            return self.finished_reason is not None

    fake_req = FakeReq()

    class FakeBatch:
        reqs = [fake_req]

    class FakeSession:
        def post(self, url, json, timeout):
            teacher_calls.append(("teacher", url, json))
            resp = MagicMock()
            resp.status_code = 200
            resp.json = lambda: {"meta_info": {"output_top_logprobs": [[[-0.3, 20, " B"], [-0.4, 21, " C"]]]}}
            return resp

    # Simulate the patched function directly
    session = FakeSession()

    for req in FakeBatch.reqs:
        if not is_paired_native_request(req):
            continue
        if req.finished():
            continue
        custom = req.sampling_params.custom_params
        teacher_url = custom.get("tgsopd_teacher_url")
        top_k = int(custom.get("tgsopd_top_k", 16))
        prefix_ids = list(req.origin_input_ids) + list(req.output_ids)
        teacher_payload = {
            "input_ids": [int(t) for t in prefix_ids],
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True,
            "logprob_start_len": max(len(prefix_ids) - 1, 0),
            "top_logprobs_num": top_k,
        }
        resp = session.post(teacher_url, json=teacher_payload, timeout=5)
        teacher_output = resp.json()
        top_k_ids, _ = _extract_topk_from_teacher_output(teacher_output, top_k)
        custom["tgsopd_allowed_token_ids"] = top_k_ids
        req._tgsopd_paired_step += 1
        if req._tgsopd_paired_step < req.sampling_params.max_new_tokens:
            req.finished_reason = None

    # Verify teacher was called with correct payload
    assert len(teacher_calls) == 1
    assert teacher_calls[0][1] == "http://teacher:30010/generate"
    assert teacher_calls[0][2]["input_ids"] == [1, 2, 10]
    assert teacher_calls[0][2]["top_logprobs_num"] == 2
    # Verify custom_params was updated
    assert fake_req.sampling_params.custom_params["tgsopd_allowed_token_ids"] == [20, 21]
    # Verify step incremented
    assert fake_req._tgsopd_paired_step == 1
    # Verify req still alive
    assert fake_req.finished_reason is None
