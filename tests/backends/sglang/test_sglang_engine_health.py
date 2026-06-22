# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

from relax.backends.sglang.sglang_engine import SGLangEngine


def test_runtime_health_generate_uses_read_only_health_endpoint(monkeypatch):
    engine = object.__new__(SGLangEngine)
    engine.node_rank = 0
    engine.server_host = "127.0.0.1"
    engine.server_port = 30000

    calls = []

    def fake_get(url, timeout):
        calls.append((url, timeout))
        return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr("relax.backends.sglang.sglang_engine.requests.get", fake_get)

    assert engine.health_generate(timeout=7.0) is True

    assert calls == [("http://127.0.0.1:30000/health", 7.0)]
