# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""TGSOPD 教师 fanout 集成测试（Step 4 验收）。

验证：

1. ``build_teacher_payload(student_payload, args, sample)``：
   - 教师 sampling_params 强制 ``temperature=0`` / ``top_k=1``
   - 教师 ``custom_logit_processor`` = TeacherLP.to_str()
   - 教师 ``custom_params.tgsopd_req_id`` 与学生**一致**
   - 教师 ``return_logprob`` = False

2. ``has_tgsopd_teacher(args)``: 正确判断 fanout 是否启用

3. ``fanout_teacher_request(args, sample, student_payload)``: 启动一个 mock
   HTTP server 模拟教师 router，验证 fanout 真的发了请求 + payload 正确

运行::

    cd /loukang_data/codes/Relax
    /usr/bin/python3 -m relax.algorithms.tgsopd.tgsopd_fanout_test
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Dict, List


# ---------------------------------------------------------------------------
# Mock sample + args
# ---------------------------------------------------------------------------
@dataclass
class _MockSample:
    metadata: Dict[str, Any] = field(default_factory=dict)
    session_id: str = "sess_abc"
    uid: str = "uid_xyz"


def _mock_args(**kwargs):
    base = {
        "use_tgsopd": True,
        "tgsopd_top_k": 16,
        "tgsopd_teacher_temperature": 0.8,
        "tgsopd_teacher_router_url": "http://127.0.0.1:30099",
        "eos_token_id": 2,
    }
    base.update(kwargs)
    return types.SimpleNamespace(**base)


# ---------------------------------------------------------------------------
# Test 1: build_teacher_payload 正确性
# ---------------------------------------------------------------------------
def test_build_teacher_payload():
    print("\n[test 1] build_teacher_payload 派生正确的教师 payload")
    from relax.algorithms.tgsopd.teacher_fanout import build_teacher_payload

    args = _mock_args()
    sample = _MockSample(metadata={"tgsopd_req_id": "req_pair_123"})

    student_payload = {
        "input_ids": [1, 2, 3, 4, 5],
        "sampling_params": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 50,
            "max_new_tokens": 100,
            "custom_params": {"tgsopd_req_id": "req_pair_123", "eos_token_id": 2},
            "custom_logit_processor": "STUDENT_LP_STR_PLACEHOLDER",  # 模拟学生 LP 已注入
        },
        "return_logprob": True,
        "custom_logit_processor": "STUDENT_LP_STR_PLACEHOLDER",
    }

    teacher_payload = build_teacher_payload(student_payload, args, sample)

    # 1. input_ids 一致
    assert teacher_payload["input_ids"] == student_payload["input_ids"], (
        "教师必须用相同 input_ids（prompt token）"
    )

    # 2. sampling_params 强制 greedy
    sp = teacher_payload["sampling_params"]
    assert sp["temperature"] == 0.0, f"教师 temperature 应为 0，实际 {sp['temperature']}"
    assert sp["top_k"] == 1, f"教师 top_k 应为 1，实际 {sp['top_k']}"
    assert sp["top_p"] == 1.0, f"教师 top_p 应为 1.0，实际 {sp['top_p']}"
    assert sp["max_new_tokens"] == 100, "教师 max_new_tokens 必须与学生一致"

    # 3. custom_params 配对 id 与学生一致
    assert sp["custom_params"]["tgsopd_req_id"] == "req_pair_123", (
        "教师必须用同样的 tgsopd_req_id 才能在 coord 配对"
    )
    assert sp["custom_params"]["tgsopd_top_k"] == 16
    assert sp["custom_params"]["tgsopd_teacher_temperature"] == 0.8

    # 4. custom_logit_processor 已被教师 LP 替换（不是学生的）
    assert teacher_payload["custom_logit_processor"] != "STUDENT_LP_STR_PLACEHOLDER", (
        "教师的 LP str 必须被替换为 TeacherLP"
    )
    assert len(teacher_payload["custom_logit_processor"]) > 100  # dill 序列化后的字符串

    # 5. return_logprob = True（为下游 OPD KL loss 抽取 teacher_log_probs）
    assert teacher_payload["return_logprob"] is True

    # 6. 不污染学生 payload
    assert student_payload["sampling_params"]["temperature"] == 1.0
    assert student_payload["return_logprob"] is True
    assert student_payload["custom_logit_processor"] == "STUDENT_LP_STR_PLACEHOLDER"

    print("  OK: 教师 payload 派生正确 + 学生 payload 未污染")


# ---------------------------------------------------------------------------
# Test 2: has_tgsopd_teacher 判断逻辑
# ---------------------------------------------------------------------------
def test_has_tgsopd_teacher():
    print("\n[test 2] has_tgsopd_teacher 判断逻辑")
    from relax.algorithms.tgsopd.teacher_fanout import has_tgsopd_teacher

    # use_tgsopd=False → 关
    args = types.SimpleNamespace(use_tgsopd=False)
    assert not has_tgsopd_teacher(args)
    print("  OK: use_tgsopd=False → 关")

    # use_tgsopd=True 但没 URL → 关
    args = types.SimpleNamespace(use_tgsopd=True)
    assert not has_tgsopd_teacher(args)
    print("  OK: use_tgsopd=True 但缺 URL → 关")

    # 都有 → 开
    args = types.SimpleNamespace(
        use_tgsopd=True,
        tgsopd_teacher_router_url="http://127.0.0.1:30099",
    )
    assert has_tgsopd_teacher(args)
    print("  OK: 配齐 → 开")

    # 空字符串 URL → 关
    args = types.SimpleNamespace(use_tgsopd=True, tgsopd_teacher_router_url="")
    assert not has_tgsopd_teacher(args)
    print("  OK: 空 URL → 关")


# ---------------------------------------------------------------------------
# Test 3: fanout_teacher_request 真的发了 HTTP 请求
# ---------------------------------------------------------------------------
def test_fanout_actual_http():
    print("\n[test 3] fanout_teacher_request 起 mock 教师 server + 验证收到的 payload")

    # 简单的 aiohttp server 收集教师收到的 payload
    received_payloads: List[Dict[str, Any]] = []

    async def teacher_handler(request):
        body = await request.json()
        received_payloads.append(body)
        # 返回一个 fake SGLang 响应（与真 server 一致结构）
        return _aiohttp_json_response(
            {
                "text": "fake teacher output",
                "meta_info": {
                    "finish_reason": {"type": "length", "length": 5},
                    "completion_tokens": 5,
                    "prompt_tokens": 3,
                },
            }
        )

    port = 30099
    server_task, runner = asyncio.get_event_loop().run_until_complete(
        _start_mock_server(teacher_handler, port=port)
    )

    try:
        # 初始化 Relax 的全局 httpx client（post() 依赖它）
        import httpx
        from relax.utils import http_utils

        http_utils._http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=8),
            timeout=httpx.Timeout(10.0),
        )

        from relax.algorithms.tgsopd.teacher_fanout import fanout_teacher_request

        args = _mock_args(tgsopd_teacher_router_url=f"http://127.0.0.1:{port}")
        sample = _MockSample(metadata={"tgsopd_req_id": "req_fanout_test"})
        student_payload = {
            "input_ids": [10, 20, 30],
            "sampling_params": {
                "temperature": 0.7,
                "max_new_tokens": 50,
                "custom_params": {"tgsopd_req_id": "req_fanout_test"},
            },
            "return_logprob": True,
        }

        # 发 fanout 请求并 await
        result = asyncio.get_event_loop().run_until_complete(
            fanout_teacher_request(args, sample, student_payload, headers=None)
        )

        # 验证 mock server 收到了请求 + 内容正确
        assert len(received_payloads) == 1, f"教师应收到 1 个请求，实际 {len(received_payloads)}"
        p = received_payloads[0]
        assert p["input_ids"] == [10, 20, 30]
        assert p["sampling_params"]["temperature"] == 0.0  # 强制 greedy
        assert p["sampling_params"]["top_k"] == 1
        assert p["sampling_params"]["custom_params"]["tgsopd_req_id"] == "req_fanout_test"
        assert "custom_logit_processor" in p
        assert p["return_logprob"] is True

        # 验证返回了 mock server 的响应
        assert result is not None
        assert result["text"] == "fake teacher output"

        print("  OK: 教师收到 1 个请求 + payload 内容正确 + 返回值正确")
    finally:
        asyncio.get_event_loop().run_until_complete(runner.cleanup())


# ---------------------------------------------------------------------------
# Helper: 起一个最小 aiohttp server
# ---------------------------------------------------------------------------
def _aiohttp_json_response(data):
    from aiohttp import web

    return web.json_response(data)


# ---------------------------------------------------------------------------
# Test 4: extract_teacher_data_to_sample 抽取规则
# ---------------------------------------------------------------------------
def test_extract_teacher_data():
    print("\n[test 4] extract_teacher_data_to_sample 从 mock 教师响应抽取 teacher_log_probs")
    from relax.algorithms.tgsopd.teacher_fanout import extract_teacher_data_to_sample

    # 模拟一个完整 SGLang generate 响应
    # 假设 prompt 长度 3，response 长度 4，total tokens=7
    # input_token_logprobs: list[ (logp, token_id) ] 长度 7（含第 0 个）
    mock_resp = {
        "text": "fake",
        "meta_info": {
            "input_token_logprobs": [
                [0.0, 100, ""],       # prompt[0]（会被 [1:] 跳过）
                [-1.0, 101, ""],
                [-2.0, 102, ""],
                [-3.0, 103, ""],
                [-4.0, 200, ""],      # response[0]
                [-5.0, 201, ""],      # response[1]
                [-6.0, 202, ""],      # response[2]
                [-7.0, 203, ""],      # response[3]
            ],
            "input_top_logprobs": [
                None,
                [(-1.0, 101, ""), (-1.5, 999, "")],
                [(-2.0, 102, ""), (-2.5, 998, "")],
                [(-3.0, 103, ""), (-3.5, 997, "")],
                [(-4.0, 200, ""), (-4.5, 888, "")],
                [(-5.0, 201, ""), (-5.5, 887, "")],
                [(-6.0, 202, ""), (-6.5, 886, "")],
                [(-7.0, 203, ""), (-7.5, 885, "")],
            ],
        },
    }
    sample = _MockSample()

    extract_teacher_data_to_sample(sample, mock_resp, response_length=4, top_k=2)

    # 验证 teacher_log_probs 取最后 4 个 = [-4, -5, -6, -7]
    assert sample.teacher_log_probs == [-4.0, -5.0, -6.0, -7.0], (
        f"teacher_log_probs={sample.teacher_log_probs}"
    )
    # 验证 teacher_topk_token_ids 取最后 4 步、每步 top-2
    expected_topk = [[200, 888], [201, 887], [202, 886], [203, 885]]
    assert sample.teacher_topk_token_ids == expected_topk, (
        f"teacher_topk_token_ids={sample.teacher_topk_token_ids}"
    )
    print("  OK: teacher_log_probs + teacher_topk_token_ids 抽取正确")

    # 兜底测试：教师响应缺失 input_token_logprobs → fallback
    sample2 = _MockSample()
    extract_teacher_data_to_sample(sample2, {"meta_info": {}}, response_length=4, top_k=2)
    assert sample2.teacher_log_probs == [0.0, 0.0, 0.0, 0.0]
    assert "tgsopd_teacher_fallback" in sample2.metadata
    print("  OK: 缺失 input_token_logprobs 触发 fallback")

    # 兜底测试：teacher_output=None
    sample3 = _MockSample()
    extract_teacher_data_to_sample(sample3, None, response_length=4, top_k=2)
    assert sample3.teacher_log_probs == [0.0, 0.0, 0.0, 0.0]
    assert "tgsopd_teacher_fallback" in sample3.metadata
    print("  OK: teacher_output=None 触发 fallback")


async def _start_mock_server(handler, port: int):
    from aiohttp import web

    app = web.Application()
    app.router.add_post("/generate", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()
    return None, runner


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("TGSOPD Step 4 Fanout Test")
    print("=" * 70)

    all_ok = True

    for name, fn in [
        ("test_has_tgsopd_teacher", test_has_tgsopd_teacher),
        ("test_build_teacher_payload", test_build_teacher_payload),
        ("test_extract_teacher_data", test_extract_teacher_data),
        ("test_fanout_actual_http", test_fanout_actual_http),
    ]:
        try:
            fn()
            print(f"[{name}] PASSED")
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAILED: {e}")
            import traceback
            traceback.print_exc()
            all_ok = False

    print()
    print("=" * 70)
    print("OVERALL PASSED" if all_ok else "OVERALL FAILED")
    print("=" * 70)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
