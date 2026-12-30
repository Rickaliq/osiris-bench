"""Mocked HTTP unit tests for OpenAICompatAdapter and hosted OpenAI API hardening."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from osiris_bench.adapters.openai_compat import (
    OpenAICompatAdapter,
    _needs_max_completion_tokens,
    is_openai_hosted_url,
)
from osiris_bench.gates.preflight import PreflightRequest, run_preflight


def test_openai_hosted_url_and_max_completion_tokens_detection() -> None:
    assert is_openai_hosted_url("https://api.openai.com/v1") is True
    assert is_openai_hosted_url("https://us.api.openai.com/v1") is True
    assert is_openai_hosted_url("http://127.0.0.1:8080/v1") is False
    assert is_openai_hosted_url("https://api.openai.com.evil.example/v1") is False

    assert _needs_max_completion_tokens("https://api.openai.com/v1", "o3-mini") is True
    assert _needs_max_completion_tokens("https://api.openai.com/v1", "gpt-5-mini") is True
    assert _needs_max_completion_tokens("https://api.openai.com/v1", "gpt-4o-mini") is False
    assert _needs_max_completion_tokens("http://127.0.0.1:8080/v1", "o3-mini") is False


def test_preflight_warns_when_openai_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_MISSING_OPENAI_KEY", raising=False)
    dossier = run_preflight(
        PreflightRequest(
            model_id="gpt-4o-mini",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            base_url="https://api.openai.com/v1",
            api_key_env="TEST_MISSING_OPENAI_KEY",
            hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        )
    )
    assert dossier["status"] == "PASS"
    assert dossier["target"]["hardware_signature"] == "remote-openai-api"
    assert any(w["code"] == "missing_api_key_env" for w in dossier["warnings"])

    local_dossier = run_preflight(
        PreflightRequest(
            model_id="demo-local",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            base_url="http://127.0.0.1:8080/v1",
            hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        )
    )
    assert local_dossier["target"]["hardware_signature"] == "cpu-test"


def test_openai_compat_http_round_trip() -> None:
    captured: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "demo-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            req_json = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": req_json,
                }
            )
            resp = {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                "timings": {"prompt_per_second": 120.0, "predicted_per_second": 45.0, "prompt_ms": 100.0},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        adapter = OpenAICompatAdapter(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="demo-model",
            api_key="test-token",
            stream=False,
        )
        health = adapter.probe_health()
        assert health["ok"] is True
        assert health["models"] == ["demo-model"]

        res = adapter.execute_request(
            {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 64}
        )
        assert res.error is None
        assert res.content == '{"ok":true}'
        assert res.prompt_tokens == 12
        assert res.completion_tokens == 6
        assert res.decode_tps == 45.0
        assert res.prefill_tps == 120.0
        assert res.ttft_ms == 100.0
        assert captured[0]["path"] == "/v1/chat/completions"
        assert captured[0]["auth"] == "Bearer test-token"
        assert captured[0]["body"]["max_tokens"] == 64
        assert captured[0]["body"]["stream"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compat_rewrites_max_tokens_for_hosted_reasoning_model(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = OpenAICompatAdapter(
        base_url="https://api.openai.com/v1",
        model="o3-mini",
        api_key="test-key",
        stream=False,
    )
    sent_bodies: list[dict[str, Any]] = []

    def fake_post(url: str, body: dict[str, Any], *, timeout_s: float | None = None) -> tuple[dict[str, Any], float]:
        sent_bodies.append(dict(body))
        return (
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
            25.0,
        )

    monkeypatch.setattr(adapter, "_post_json", fake_post)
    res = adapter.execute_request({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 128})
    assert res.error is None
    assert "max_tokens" not in sent_bodies[0]
    assert sent_bodies[0]["max_completion_tokens"] == 128
