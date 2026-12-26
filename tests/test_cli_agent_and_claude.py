"""Deterministic mocked tests for BaseCliAgentAdapter and ClaudeCliAdapter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from osiris_bench.adapters.claude_cli import ClaudeCliAdapter
from osiris_bench.adapters.cli_agent import (
    normalize_tool_calls_from_json,
    translate_openai_payload,
)
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.plugins import discover_runtime_adapters
from osiris_bench.receipts.verify import verify_receipt_bundle


def _make_fake_bin(tmp_path: Path, name: str = "fake-claude") -> Path:
    path = tmp_path / name
    path.write_text("#!/bin/sh\necho fake\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_claude_cli_registered_in_plugin_discovery() -> None:
    adapters = discover_runtime_adapters()
    assert "claude_cli" in adapters
    assert adapters["claude_cli"] is ClaudeCliAdapter


def test_translate_openai_payload_tool_schema_and_system() -> None:
    payload = {
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Run a dry-run benchmark."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "run_benchmark_dry_run",
                    "description": "Dry-run only.",
                    "parameters": {"type": "object", "properties": {"model_id": {"type": "string"}}},
                },
            }
        ],
    }
    tr = translate_openai_payload(payload)
    assert tr.is_tool_call is True
    assert tr.translation_mode == "structured_tool_prompt"
    assert tr.tool_names == ("run_benchmark_dry_run",)
    assert "Be concise." in tr.system_prompt
    assert "run_benchmark_dry_run" in tr.system_prompt
    assert tr.prompt == "Run a dry-run benchmark."
    assert tr.json_schema is not None
    assert tr.json_schema["required"] == ["tool_calls"]

    calls = normalize_tool_calls_from_json(
        {"tool_calls": [{"name": "run_benchmark_dry_run", "arguments": {"model_id": "demo"}}]}
    )
    assert calls == [
        {
            "type": "function",
            "function": {"name": "run_benchmark_dry_run", "arguments": '{"model_id": "demo"}'},
        }
    ]


def test_claude_cli_safe_mode_flags_and_no_fallback_model(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)
    seen_cmds: list[list[str]] = []

    def runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="2.1.347 (Claude Code)\n", stderr="")
        envelope = {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": '{"tier":"fast","reason":"short"}',
            "duration_ms": 420,
            "duration_api_ms": 250,
            "total_cost_usd": 0.0012,
            "num_turns": 1,
            "session_id": "sess-1",
            "usage": {"input_tokens": 30, "output_tokens": 10},
            "modelUsage": {"claude-sonnet": {}},
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

    adapter = ClaudeCliAdapter(
        model="sonnet",
        cli_bin=str(fake_bin),
        effort="medium",
        max_budget_usd=0.25,
        runner=runner,
    )
    obs = adapter.observe_runtime_config()
    assert obs["harness_meta"]["cli_version"] == "2.1.347 (Claude Code)"
    assert obs["harness_meta"]["isolation_mode"] == "safe_mode"

    res = adapter.execute_request(
        {
            "messages": [
                {"role": "system", "content": "JSON only"},
                {"role": "user", "content": "-leading dash prompt"},
            ],
            "response_format": {"type": "json_object"},
        }
    )
    assert res.error is None
    assert res.content == '{"tier":"fast","reason":"short"}'
    assert res.prompt_tokens == 30
    assert res.completion_tokens == 10
    assert res.cost_usd == 0.0012
    assert res.api_duration_ms == 250.0
    assert res.decode_tps == 40.0
    assert res.metadata["tps_basis"] == "duration_api_ms"
    assert res.metadata["translation_mode"] == "json_object_prompt"

    call_cmd = seen_cmds[-1]
    assert "--safe-mode" in call_cmd
    assert "--bare" not in call_cmd
    assert "--fallback-model" not in call_cmd
    assert "--strict-mcp-config" in call_cmd
    assert "--no-session-persistence" in call_cmd
    assert "--permission-prompts" in call_cmd
    assert "--tools" in call_cmd
    assert "--effort" in call_cmd and "medium" in call_cmd
    assert "--max-budget-usd" in call_cmd and "0.25" in call_cmd
    assert "--json-schema" in call_cmd
    assert call_cmd[-2] == "--"
    assert call_cmd[-1] == "-leading dash prompt"


def test_claude_cli_bare_mode_and_error_paths(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)

    def error_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="2.1.347\n", stderr="")
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout=json.dumps({"is_error": True, "result": "model not available"}),
            stderr="",
        )

    adapter = ClaudeCliAdapter(model="opus", cli_bin=str(fake_bin), bare=True, runner=error_runner)
    assert "--bare" in adapter.isolation_flags()
    res = adapter.execute_request({"messages": [{"role": "user", "content": "hi"}]})
    assert res.error is not None and "model not available" in res.error

    def timeout_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

    t_adapter = ClaudeCliAdapter(model="opus", cli_bin=str(fake_bin), runner=timeout_runner)
    t_res = t_adapter.execute_request({"messages": [{"role": "user", "content": "hi"}]}, timeout_s=1.0)
    assert t_res.error == "cli_timeout:1.0s"


def test_claude_cli_pipeline_receipts_and_strict_block(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)

    def runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="2.1.347 (Claude Code)\n", stderr="")
        prompt = cmd[-1]
        if "dry-run benchmark" in prompt:
            body: dict[str, Any] = {
                "structured_output": {
                    "tool_calls": [
                        {
                            "name": "run_benchmark_dry_run",
                            "arguments": {"model_id": "demo-8b-q4", "role": "coding_worker"},
                        }
                    ]
                }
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
            "is_error": False,
            "duration_api_ms": 200,
            "total_cost_usd": 0.002,
            "usage": {"input_tokens": 50, "output_tokens": 20},
            **body,
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    blocked = pipe.run(
        model_id="sonnet",
        runtime_id="claude_cli",
        role_id="router_triage",
        mode="strict",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
    )
    assert blocked["ok"] is False
    assert blocked["stage"] == "preflight"
    assert any(b["code"] == "strict_requires_conformance_runtime" for b in blocked["dossier"]["blockers"])

    adapter = ClaudeCliAdapter(model="sonnet", cli_bin=str(fake_bin), runner=runner)
    res = pipe.run(
        model_id="sonnet",
        runtime_id="claude_cli",
        role_id="router_triage",
        mode="remote",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=adapter,
        run_id="run-claude-cli-1",
    )
    assert res["ok"] is True
    assert res["verdict"]["verdict"] == "OBSERVED_UNVERIFIED_RUNTIME"
    assert res["verdict"]["promotion_eligible"] is False
    assert verify_receipt_bundle(tmp_path / "runs" / "run-claude-cli-1")["ok"] is True

    campaign = json.loads((tmp_path / "runs" / "run-claude-cli-1" / "campaign.json").read_text(encoding="utf-8"))
    assert campaign["runtime_obs_summary"]["harness_meta"]["runtime_kind"] == "cli_harness"
    warm_samples = [s for s in campaign["samples"] if s["phase"] == "warm"]
    assert all(s["normalized_result"]["cost_usd"] == 0.002 for s in warm_samples)
    assert all(s["normalized_result"]["api_duration_ms"] == 200.0 for s in warm_samples)


def test_remediation_classifies_auth_error_and_remote_accuracy_failure() -> None:
    from osiris_bench.gates.remediation import classify_failure

    auth_verdict = {
        "mode": "remote",
        "verdict": "FAILED",
        "checks": {
            "applied_config_conformance": {"status": "APPLIED_UNVERIFIED"},
            "first_pass_grading": {"status": "FAILED"},
        },
        "reasons": ["first_pass_accuracy (0.0000) < role SLA (1.0000)"],
    }
    cls, reason = classify_failure(
        auth_verdict,
        [{"error": "claude_error: Not logged in · Please run /login"}],
    )
    assert cls == "auth_required"
    assert "Not logged in" in reason

    acc_cls, _ = classify_failure(auth_verdict, [{"error": None}])
    assert acc_cls == "accuracy_below_sla"

    missing_cls, _ = classify_failure(auth_verdict, [{"error": "cli_not_found: 'claude'"}])
    assert missing_cls == "cli_not_found"
