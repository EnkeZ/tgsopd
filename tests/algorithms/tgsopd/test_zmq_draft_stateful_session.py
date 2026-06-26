# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.algorithms.tgsopd.stateful_session import (
    TgsopdStatefulSessionClient,
    build_stateless_generate_payload,
    build_tgsopd_session_generate_payload,
    close_tgsopd_stateful_session,
    create_tgsopd_stateful_session,
    generate_tgsopd_stateful_session,
    is_student_draft_stateful_session_enabled,
    probe_tgsopd_stateful_session,
    reset_tgsopd_stateful_session,
    unwrap_tgsopd_session_generate_response,
)


def test_stateful_session_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION", raising=False)
    args = Namespace()

    assert is_student_draft_stateful_session_enabled(args) is False


def test_stateful_session_can_be_enabled_by_args():
    args = Namespace(tgsopd_zmq_draft_stateful_session=True)

    assert is_student_draft_stateful_session_enabled(args) is True


def test_stateful_session_can_be_enabled_by_env(monkeypatch):
    monkeypatch.setenv("TGSOPD_ZMQ_DRAFT_STATEFUL_SESSION", "1")
    args = Namespace(tgsopd_zmq_draft_stateful_session=None)

    assert is_student_draft_stateful_session_enabled(args) is True


def test_build_tgsopd_session_generate_payload_uses_full_prefix_ids_and_sampling_params():
    payload = build_tgsopd_session_generate_payload(
        session_id="sess-1",
        prefix_ids=[1, 2, 3],
        current_draft_len=8,
        sampling_params={"temperature": 0.7, "top_p": 0.9, "top_k": 20},
        fallback_to_generate=True,
    )

    assert payload == {
        "session_id": "sess-1",
        "input_ids": [1, 2, 3],
        "sampling_params": {
            "max_new_tokens": 8,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 20,
        },
        "fallback_to_generate": True,
        "return_logprob": True,
    }


def test_build_tgsopd_session_generate_payload_can_send_incremental_state():
    payload = build_tgsopd_session_generate_payload(
        session_id="sess-1",
        prefix_ids=[1, 2, 3, 4, 5],
        current_draft_len=8,
        sampling_params={"temperature": 0.7, "top_p": 0.9, "top_k": 20},
        fallback_to_generate=True,
        base_input_ids=[1, 2, 3],
        append_input_ids=[4, 5],
        expected_prefix_len=5,
        accepted_token_ids=[6, 7],
        recovery_token_id=8,
    )

    assert payload["input_ids"] == [1, 2, 3, 4, 5]
    assert payload["base_input_ids"] == [1, 2, 3]
    assert payload["append_input_ids"] == [4, 5]
    assert payload["expected_prefix_len"] == 5
    assert payload["accepted_token_ids"] == [6, 7]
    assert payload["recovery_token_id"] == 8
    assert payload["fallback_to_generate"] is True
    assert payload["return_logprob"] is True


def test_unwrap_tgsopd_session_generate_response_returns_inner_generate_output():
    response = {
        "success": True,
        "session_id": "sess-1",
        "mode": "fallback_generate",
        "output": {"output_ids": [11, 22], "meta_info": {"completion_tokens": 2}},
    }

    output = unwrap_tgsopd_session_generate_response(response)

    assert output == {"output_ids": [11, 22], "meta_info": {"completion_tokens": 2}}


def test_unwrap_tgsopd_session_generate_response_rejects_failed_wrapper():
    response = {
        "success": False,
        "session_id": "sess-1",
        "mode": "unavailable",
        "message": "TGSOPD session does not exist",
        "reasons": ["session_not_found"],
    }

    with pytest.raises(RuntimeError, match="session_not_found"):
        unwrap_tgsopd_session_generate_response(response)


def test_stateful_session_client_generate_url_points_to_session_endpoint():
    client = TgsopdStatefulSessionClient(worker_url="http://worker-a:30000", session_id="sess-1", mode="phase1")

    assert client.generate_url == "http://worker-a:30000/tgsopd_session_generate"
    assert client.reset_url == "http://worker-a:30000/tgsopd_session_reset"
    assert client.close_url == "http://worker-a:30000/tgsopd_session_close"


@pytest.mark.asyncio
async def test_probe_tgsopd_stateful_session_posts_to_probe_endpoint():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"available": True, "mode": "phase1_fallback_only", "reasons": []}

    available, mode, reasons = await probe_tgsopd_stateful_session("http://worker-a:30000/", fake_post)

    assert available is True
    assert mode == "phase1_fallback_only"
    assert reasons == []
    assert calls == [("http://worker-a:30000/tgsopd/direct_worker/probe", {}, None)]


@pytest.mark.asyncio
async def test_probe_tgsopd_stateful_session_returns_unavailable_reasons():
    async def fake_post(url, payload, headers=None):
        return {"available": False, "mode": "unavailable", "reasons": ["tp_size must be 1"]}

    available, mode, reasons = await probe_tgsopd_stateful_session("http://worker-a:30000", fake_post)

    assert available is False
    assert mode == "unavailable"
    assert reasons == ["tp_size must be 1"]


@pytest.mark.asyncio
async def test_create_tgsopd_stateful_session_returns_client():
    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"success": True, "session_id": "sess-1", "mode": "phase1_fallback_only"}

    client = await create_tgsopd_stateful_session("http://worker-a:30000/", fake_post, session_id="sess-1")

    assert client == TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000",
        session_id="sess-1",
        mode="phase1_fallback_only",
    )
    assert calls == [
        (
            "http://worker-a:30000/tgsopd_session_create",
            {"session_id": "sess-1", "fallback_to_generate": True},
            None,
        )
    ]


@pytest.mark.asyncio
async def test_create_tgsopd_stateful_session_raises_on_failure():
    async def fake_post(url, payload, headers=None):
        return {"success": False, "message": "create failed", "reasons": ["unavailable"]}

    with pytest.raises(RuntimeError, match="unavailable"):
        await create_tgsopd_stateful_session("http://worker-a:30000", fake_post, session_id="sess-1")


@pytest.mark.asyncio
async def test_generate_tgsopd_stateful_session_wraps_session_response_into_generate_output():
    calls = []
    client = TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000",
        session_id="sess-1",
        mode="phase1_fallback_only",
    )

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {
            "success": True,
            "session_id": "sess-1",
            "mode": "phase1_fallback_only",
            "output": {"output_ids": [4, 5], "meta_info": {"completion_tokens": 2}},
        }

    output = await generate_tgsopd_stateful_session(
        client,
        fake_post,
        prefix_ids=[1, 2, 3],
        current_draft_len=2,
        sampling_params={"temperature": 0.8, "top_p": 0.95, "top_k": 10},
        headers={"x-test": "1"},
    )

    assert output == {"output_ids": [4, 5], "meta_info": {"completion_tokens": 2}}
    assert calls == [
        (
            "http://worker-a:30000/tgsopd_session_generate",
            {
                "session_id": "sess-1",
                "input_ids": [1, 2, 3],
                "sampling_params": {
                    "max_new_tokens": 2,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 10,
                },
                "fallback_to_generate": True,
                "return_logprob": True,
            },
            {"x-test": "1"},
        )
    ]


@pytest.mark.asyncio
async def test_generate_tgsopd_stateful_session_forwards_incremental_state():
    calls = []
    client = TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000",
        session_id="sess-1",
        mode="phase1_fallback_only",
    )

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {
            "success": True,
            "session_id": "sess-1",
            "mode": "phase1_fallback_only",
            "output": {"output_ids": [6, 7], "meta_info": {"completion_tokens": 2}},
        }

    output = await generate_tgsopd_stateful_session(
        client,
        fake_post,
        prefix_ids=[1, 2, 3, 4, 5],
        current_draft_len=2,
        sampling_params={"temperature": 0.8, "top_p": 0.95, "top_k": 10},
        headers={"x-test": "1"},
        base_input_ids=[1, 2, 3],
        append_input_ids=[4, 5],
        expected_prefix_len=5,
        accepted_token_ids=[6],
        recovery_token_id=7,
    )

    assert output == {"output_ids": [6, 7], "meta_info": {"completion_tokens": 2}}
    assert calls == [
        (
            "http://worker-a:30000/tgsopd_session_generate",
            {
                "session_id": "sess-1",
                "input_ids": [1, 2, 3, 4, 5],
                "sampling_params": {
                    "max_new_tokens": 2,
                    "temperature": 0.8,
                    "top_p": 0.95,
                    "top_k": 10,
                },
                "fallback_to_generate": True,
                "return_logprob": True,
                "base_input_ids": [1, 2, 3],
                "append_input_ids": [4, 5],
                "expected_prefix_len": 5,
                "accepted_token_ids": [6],
                "recovery_token_id": 7,
            },
            {"x-test": "1"},
        )
    ]


@pytest.mark.asyncio
async def test_reset_and_close_tgsopd_stateful_session_return_success_flags():
    calls = []
    client = TgsopdStatefulSessionClient(
        worker_url="http://worker-a:30000/",
        session_id="sess-1",
        mode="phase1_fallback_only",
    )

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/tgsopd_session_reset"):
            return {"success": True}
        return {"success": False}

    reset_success = await reset_tgsopd_stateful_session(client, fake_post)
    close_success = await close_tgsopd_stateful_session(client, fake_post)

    assert reset_success is True
    assert close_success is False
    assert calls == [
        ("http://worker-a:30000/tgsopd_session_reset", {"session_id": "sess-1"}, None),
        ("http://worker-a:30000/tgsopd_session_close", {"session_id": "sess-1"}, None),
    ]


def test_build_stateless_generate_payload_requests_logprobs():
    payload = build_stateless_generate_payload(
        prefix_ids=[1, 2, 3],
        current_draft_len=4,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )

    assert payload["return_logprob"] is True


@pytest.mark.asyncio
async def test_measure_stateless_generate_once_returns_latency_and_sizes():
    from relax.algorithms.tgsopd.stateful_session import measure_stateless_generate_once

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        return {"output_ids": [1, 2], "meta_info": {"completion_tokens": 2}}

    result = await measure_stateless_generate_once(
        worker_url="http://worker-a:30000",
        post_fn=fake_post,
        prefix_ids=[10, 11],
        current_draft_len=2,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )

    assert result["ok"] is True
    assert result["mode"] == "stateless_generate"
    assert result["latency_ms"] >= 0.0
    assert result["payload_bytes"] > 0
    assert result["response_bytes"] > 0
    assert result["returned_tokens"] == 2
    assert calls[0][0] == "http://worker-a:30000/generate"


@pytest.mark.asyncio
async def test_measure_stateful_session_once_reports_unsupported_create_failure():
    from relax.algorithms.tgsopd.stateful_session import measure_stateful_session_once

    async def fake_post(url, payload, headers=None):
        if url.endswith("/tgsopd_session_create"):
            return {"success": False, "message": "unavailable", "reasons": ["missing endpoint"]}
        raise AssertionError(f"unexpected url {url}")

    result = await measure_stateful_session_once(
        worker_url="http://worker-a:30000",
        post_fn=fake_post,
        session_id="sess-missing",
        prefix_ids=[10, 11],
        current_draft_len=2,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )

    assert result["ok"] is False
    assert result["mode"] == "stateful_session"
    assert "missing endpoint" in result["error"]


@pytest.mark.asyncio
async def test_measure_stateful_session_once_closes_session_after_successful_generate():
    from relax.algorithms.tgsopd.stateful_session import measure_stateful_session_once

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/tgsopd_session_create"):
            return {"success": True, "session_id": "sess-1", "mode": "phase1_fallback_only"}
        if url.endswith("/tgsopd_session_generate"):
            return {
                "success": True,
                "session_id": "sess-1",
                "mode": "phase1_fallback_only",
                "output": {"output_ids": [1, 2], "meta_info": {"completion_tokens": 2}},
            }
        if url.endswith("/tgsopd_session_close"):
            return {"success": True}
        raise AssertionError(f"unexpected url {url}")

    result = await measure_stateful_session_once(
        worker_url="http://worker-a:30000",
        post_fn=fake_post,
        session_id="sess-1",
        prefix_ids=[10, 11],
        current_draft_len=2,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )

    assert result["ok"] is True
    assert result["mode"] == "stateful_session"
    assert calls[-1][0] == "http://worker-a:30000/tgsopd_session_close"
    assert any(url == "http://worker-a:30000/tgsopd_session_close" for url, _, _ in calls)


@pytest.mark.asyncio
async def test_measure_stateful_session_once_closes_session_after_generate_failure():
    from relax.algorithms.tgsopd.stateful_session import measure_stateful_session_once

    calls = []

    async def fake_post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if url.endswith("/tgsopd_session_create"):
            return {"success": True, "session_id": "sess-1", "mode": "phase1_fallback_only"}
        if url.endswith("/tgsopd_session_generate"):
            raise RuntimeError("generate boom")
        if url.endswith("/tgsopd_session_close"):
            return {"success": True}
        raise AssertionError(f"unexpected url {url}")

    result = await measure_stateful_session_once(
        worker_url="http://worker-a:30000",
        post_fn=fake_post,
        session_id="sess-1",
        prefix_ids=[10, 11],
        current_draft_len=2,
        sampling_params={"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    )

    assert result["ok"] is False
    assert result["mode"] == "stateful_session"
    assert "generate boom" in result["error"]
    assert calls[-1][0] == "http://worker-a:30000/tgsopd_session_close"
    assert any(url == "http://worker-a:30000/tgsopd_session_close" for url, _, _ in calls)


def test_bench_stateful_session_summarize_reports_errors():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[3] / "examples" / "tgsopd" / "bench_stateful_session.py"
    spec = importlib.util.spec_from_file_location("bench_stateful_session", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    summary = module.summarize(
        [
            {"ok": True, "mode": "stateful_session", "latency_ms": 10.0},
            {"ok": False, "mode": "stateful_session", "error": "stateful endpoint unsupported"},
            {"ok": False, "mode": "stateless_generate", "error": "stateless generate failed"},
        ],
        "stateful_session",
    )

    assert summary["errors"] == ["stateful endpoint unsupported"]


def test_bench_stateful_session_summarize_reports_percentiles_and_cache_metrics():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[3] / "examples" / "tgsopd" / "bench_stateful_session.py"
    spec = importlib.util.spec_from_file_location("bench_stateful_session", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    summary = module.summarize(
        [
            {
                "ok": True,
                "mode": "stateless_generate",
                "latency_ms": 10.0,
                "payload_bytes": 100,
                "response_bytes": 200,
                "prompt_tokens": 5,
                "cached_tokens": 2,
            },
            {
                "ok": True,
                "mode": "stateless_generate",
                "latency_ms": 30.0,
                "payload_bytes": 120,
                "response_bytes": 240,
                "prompt_tokens": 5,
                "cached_tokens": 4,
            },
        ],
        "stateless_generate",
    )

    assert summary["latency_ms_p50"] == 20.0
    assert summary["latency_ms_p90"] == 28.0
    assert summary["payload_bytes_avg"] == 110.0
    assert summary["response_bytes_avg"] == 220.0
    assert summary["prompt_tokens_avg"] == 5.0
    assert summary["cached_tokens_avg"] == 3.0
    assert summary["cached_token_ratio_avg"] == 0.6


def test_bench_stateful_session_parse_args_defaults():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[3] / "examples" / "tgsopd" / "bench_stateful_session.py"
    spec = importlib.util.spec_from_file_location("bench_stateful_session", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    args = module.parse_args(["--worker-url", "http://worker-a:30000", "--input-ids", "1,2,3"])

    assert args.worker_url == "http://worker-a:30000"
    assert args.input_ids == "1,2,3"
    assert args.draft_len == 32
    assert args.repeat == 3
    assert args.timeout_ms == 30000
    assert args.temperature == 1.0
    assert args.top_p == 1.0
    assert args.top_k == -1


def test_bench_stateful_session_can_run_help_without_pythonpath(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[3] / "examples" / "tgsopd" / "bench_stateful_session.py"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Benchmark SGLang stateless generate" in result.stdout
