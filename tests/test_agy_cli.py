"""Deterministic mocked tests for AgyCliAdapter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from osiris_bench.adapters.agy_cli import AgyCliAdapter
from osiris_bench.gates.remediation import classify_failure
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.plugins import discover_runtime_adapters
from osiris_bench.receipts.verify import verify_receipt_bundle


def _make_fake_bin(tmp_path: Path, name: str = "fake-agy") -> Path:
    path = tmp_path / name
    path.write_text("#!/bin/sh\necho fake\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_agy_cli_registered_in_plugin_discovery() -> None:
    adapters = discover_runtime_adapters()
    assert "agy_cli" in adapters
    assert adapters["agy_cli"] is AgyCliAdapter


def test_agy_cli_command_flags_and_envelope_parsing(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)
    seen_cmds: list[list[str]] = []

    def runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="1.6.3\n", stderr="")
        envelope = {
            "response": '{"tier":"fast","reason":"short"}',
            "conversation_id": "conv-123",
            "duration_ms": 300,
            "usage": {"prompt_tokens": 25, "completion_tokens": 15},
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

    adapter = AgyCliAdapter(
        model="gemini-2.5-pro",
        cli_bin=str(fake_bin),
        effort="high",
        timeout_s=45.0,
        runner=runner,
    )
    obs = adapter.observe_runtime_config()
    assert obs["harness_meta"]["cli_version"] == "1.6.3"
    assert obs["harness_meta"]["adapter_id"] == "agy_cli"
    assert obs["harness_meta"]["isolation_mode"] == "sandbox_no_server"

    res = adapter.execute_request(
        {
            "messages": [
                {"role": "system", "content": "Return JSON only."},
                {"role": "user", "content": "Classify this log."},
            ],
            "response_format": {"type": "json_object"},
        }
    )
    assert res.error is None
    assert res.content == '{"tier":"fast","reason":"short"}'
    assert res.prompt_tokens == 25
    assert res.completion_tokens == 15
    assert res.api_duration_ms == 300.0
    assert res.decode_tps == 50.0
    assert res.metadata["conversation_id"] == "conv-123"
    assert res.metadata["isolation_mode"] == "sandbox_no_server"
    assert res.metadata["translation_mode"] == "json_object_prompt"

    call_cmd = seen_cmds[-1]
    assert call_cmd[1] == "--print"
    assert "[SYSTEM]" in call_cmd[2]
    assert "Return JSON only." in call_cmd[2]
    assert "[PROMPT]" in call_cmd[2]
    assert "--output-format" in call_cmd and "json" in call_cmd
    assert "--disable-slash-commands" in call_cmd
    assert "--no-server" in call_cmd
    assert "--sandbox" in call_cmd
    assert "--model" in call_cmd and "gemini-2.5-pro" in call_cmd
    assert "--effort" in call_cmd and "high" in call_cmd
    assert "--json-schema" in call_cmd
    assert "--print-timeout" in call_cmd and "45s" in call_cmd


def test_agy_cli_auth_error_detection_and_remediation(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)

    def runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="1.6.3\n", stderr="")
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="Authentication required. Please visit the URL to log in:\n",
        )

    adapter = AgyCliAdapter(model="default", cli_bin=str(fake_bin), runner=runner)
    res = adapter.execute_request({"messages": [{"role": "user", "content": "ping"}]})
    assert res.error is not None
    assert "Authentication required" in res.error

    cls, reason = classify_failure(
        {"mode": "remote", "verdict": "FAILED", "checks": {}, "reasons": ["first_pass_accuracy (0.0000) < role SLA (1.0000)"]},
        [{"error": res.error}],
    )
    assert cls == "auth_required"
    assert "agy login" in reason


def test_agy_cli_pipeline_receipts_and_strict_block(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)

    def runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="1.6.3\n", stderr="")
        prompt = cmd[2]
        if "dry-run benchmark" in prompt:
            body: dict[str, Any] = {
                "tool_calls": [
                    {
                        "name": "run_benchmark_dry_run",
                        "arguments": {"model_id": "demo-8b-q4", "role": "coding_worker"},
                    }
                ]
            }
        elif "tier" in prompt:
            body = {"result": '{"tier":"fast","reason":"short summary task"}'}
        else:
            body = {
                "result": (
                    '{"root_cause":"division by zero",'
                    '"failing_files":["metrics.py"],'
                    '"recommended_action":"guard total_seconds <= 0"}'
                )
            }
        envelope = {
            "duration_api_ms": 200,
            "usage": {"input_tokens": 40, "output_tokens": 18},
            **body,
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    blocked = pipe.run(
        model_id="gemini-2.5-pro",
        runtime_id="agy_cli",
        role_id="router_triage",
        mode="strict",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
    )
    assert blocked["ok"] is False
    assert blocked["stage"] == "preflight"
    assert any(b["code"] == "strict_requires_conformance_runtime" for b in blocked["dossier"]["blockers"])

    adapter = AgyCliAdapter(model="gemini-2.5-pro", cli_bin=str(fake_bin), runner=runner)
    res = pipe.run(
        model_id="gemini-2.5-pro",
        runtime_id="agy_cli",
        role_id="router_triage",
        mode="remote",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=adapter,
        run_id="run-agy-cli-1",
    )
    assert res["ok"] is True
    assert res["verdict"]["verdict"] == "OBSERVED_UNVERIFIED_RUNTIME"
    assert res["verdict"]["promotion_eligible"] is False
    assert "|remote-cli-harness|" in res["verdict"]["target_key"]
    assert res["resolved_config"]["settings"] == {}
    assert verify_receipt_bundle(tmp_path / "runs" / "run-agy-cli-1")["ok"] is True

    campaign = json.loads((tmp_path / "runs" / "run-agy-cli-1" / "campaign.json").read_text(encoding="utf-8"))
    assert campaign["runtime_obs_summary"]["harness_meta"]["runtime_kind"] == "cli_harness"
    assert campaign["runtime_obs_summary"]["harness_meta"]["adapter_id"] == "agy_cli"


def test_agy_cli_live_envelope_shape_duration_seconds_and_thinking(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)

    def runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="1.6.3\n", stderr="")
        envelope = {
            "conversation_id": "conv-live-1",
            "status": "SUCCESS",
            "response": '{"ok":true}\n{"ok":true}\n',
            "duration_seconds": 10.0,
            "num_turns": 2,
            "structured_output": {"ok": True},
            "usage": {
                "input_tokens": 17269,
                "output_tokens": 100,
                "thinking_tokens": 73,
                "cache_read_tokens": 12328,
                "total_tokens": 17369,
            },
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

    adapter = AgyCliAdapter(model="gemini-helium-low", cli_bin=str(fake_bin), runner=runner)
    res = adapter.execute_request(
        {
            "messages": [{"role": "user", "content": "Return ok"}],
            "response_format": {"type": "json_object"},
        }
    )
    assert res.error is None
    assert res.content == '{"ok": true}'
    assert res.prompt_tokens == 17269
    assert res.completion_tokens == 100
    assert res.api_duration_ms == 10000.0
    assert res.decode_tps == 10.0
    assert res.metadata["status"] == "SUCCESS"
    assert res.metadata["num_turns"] == 2
    assert res.metadata["thinking_tokens"] == 73
    assert res.metadata["cache_read_tokens"] == 12328

    def fail_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="1.6.3\n", stderr="")
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"status": "ERROR", "response": "quota exhausted"}),
            stderr="",
        )

    f_adapter = AgyCliAdapter(model="gemini-helium-low", cli_bin=str(fake_bin), runner=fail_runner)
    f_res = f_adapter.execute_request({"messages": [{"role": "user", "content": "hi"}]})
    assert f_res.error is not None and "quota exhausted" in f_res.error
