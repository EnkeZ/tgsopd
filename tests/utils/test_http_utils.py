# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import asyncio

import httpx
import pytest

from relax.utils.http_utils import _post, _post_with_timing, build_http_client_limits_kwargs


def test_build_http_client_limits_kwargs_matches_concurrency_for_keepalive():
    assert build_http_client_limits_kwargs(8) == {
        "max_connections": 8,
        "max_keepalive_connections": 8,
    }


def test_build_http_client_limits_kwargs_clamps_to_one():
    assert build_http_client_limits_kwargs(0) == {
        "max_connections": 1,
        "max_keepalive_connections": 1,
    }


class _StubClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    async def post(self, url, json=None, headers=None):
        self.calls += 1
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _response(status_code: int, *, body: str | dict):
    request = httpx.Request("POST", "http://test/post")
    if isinstance(body, dict):
        return httpx.Response(status_code, request=request, json=body)
    return httpx.Response(status_code, request=request, text=body)


def test_post_does_not_retry_non_retryable_400():
    client = _StubClient(
        [
            _response(
                400,
                body={"error": {"message": "Requested token count exceeds the model's maximum context length."}},
            )
        ]
    )

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(_post(client, "http://test/post", {}, max_retries=5))

    assert client.calls == 1


def test_post_retries_retryable_503_then_succeeds():
    client = _StubClient(
        [
            _response(503, body={"error": {"message": "No available workers"}}),
            _response(200, body={"ok": True}),
        ]
    )

    result = asyncio.run(_post(client, "http://test/post", {}, max_retries=5))

    assert result == {"ok": True}
    assert client.calls == 2


def test_post_with_timing_matches_post_response_and_records_retry_breakdown(monkeypatch):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr("relax.utils.http_utils.asyncio.sleep", no_sleep)
    client = _StubClient(
        [
            _response(503, body={"error": {"message": "No available workers"}}),
            _response(200, body={"ok": True}),
        ]
    )

    result, timing = asyncio.run(_post_with_timing(client, "http://test/post", {}, max_retries=5))

    assert result == {"ok": True}
    assert client.calls == 2
    assert timing["retry_count"] == 1
    assert timing["total_ms"] >= 0.0
    assert timing["body_read_ms"] >= 0.0
    assert timing["json_parse_ms"] >= 0.0


def test_post_with_timing_logs_exception_type_and_repr_when_retry_error_string_is_empty(monkeypatch, caplog):
    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr("relax.utils.http_utils.asyncio.sleep", no_sleep)
    client = _StubClient(
        [
            httpx.ReadTimeout(""),
            _response(200, body={"ok": True}),
        ]
    )

    result, timing = asyncio.run(_post_with_timing(client, "http://test/post", {}, max_retries=5))

    assert result == {"ok": True}
    assert client.calls == 2
    assert timing["retry_count"] == 1
    retry_logs = [record.getMessage() for record in caplog.records if "retrying..." in record.getMessage()]
    assert retry_logs
    assert "Error: ReadTimeout:" in retry_logs[0]
    assert "ReadTimeout('')" in retry_logs[0]


def test_post_with_timing_preserves_non_json_response_behavior():
    client = _StubClient([_response(200, body="plain text")])

    result, timing = asyncio.run(_post_with_timing(client, "http://test/post", {}, max_retries=5))

    assert result == "plain text"
    assert client.calls == 1
    assert timing["retry_count"] == 0
    assert set(timing) >= {"total_ms", "body_read_ms", "json_parse_ms", "retry_count"}
