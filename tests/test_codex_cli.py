"""Deterministic mocked tests for CodexCliAdapter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from osiris_bench.adapters.codex_cli import CodexCliAdapter, is_strict_codex_schema
from osiris_bench.gates.remediation import classify_failure
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.plugins import discover_runtime_adapters
from osiris_bench.receipts.verify import verify_receipt_bundle


def _make_fake_bin(tmp_path: Path, name: str = "fake-codex") -> Path:
    path = tmp_path / name
    path.write_text("#!/bin/sh\necho fake\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _jsonl(*events: dict[str, Any]) -> str:
    return "\n".join(json.dumps(ev) for ev in events) + "\n"


def test_codex_cli_registered_in_plugin_discovery() -> None:
    adapters = discover_runtime_adapters()
    assert "codex_cli" in adapters
    assert adapters["codex_cli"] is CodexCliAdapter


def test_strict_codex_schema_check() -> None:
    assert is_strict_codex_schema(None) is False
    assert is_strict_codex_schema({"type": "object"}) is False
    assert (
        is_strict_codex_schema(
            {
                "type": "object",
                "properties": {"tier": {"type": "string", "enum": ["fast", "heavy"]}},
                "required": ["tier"],
                "additionalProperties": False,
            }
        )
        is True
    )
    # Missing additionalProperties: false -> rejected by Codex strict schema validator.
    assert (
        is_strict_codex_schema(
            {
                "type": "object",
                "properties": {"tier": {"type": "string"}},
                "required": ["tier"],
            }
        )
        is False
    )
    # Nested bare object (e.g., tool-call arguments) -> fallback to prompt hint.
    assert (
        is_strict_codex_schema(
            {
                "type": "object",
                "properties": {
                    "tool_calls": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "arguments": {"type": "object"},
                            },
                            "required": ["name", "arguments"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["tool_calls"],
                "additionalProperties": False,
            }
        )
        is False
    )


def test_codex_cli_flags_stdin_output_schema_and_jsonl_parsing(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)
    seen_cmds: list[list[str]] = []
    seen_inputs: list[str] = []
    seen_schema_contents: list[dict[str, Any]] = []

    def runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="codex-cli 0.177.4\n", stderr="")
        seen_inputs.append(str(kwargs.get("input") or ""))
        if "--output-schema" in cmd:
            idx = cmd.index("--output-schema")
            seen_schema_contents.append(json.loads(Path(cmd[idx + 1]).read_text(encoding="utf-8")))
        stdout = _jsonl(
            {"type": "thread.started", "thread_id": "thr-123"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "item_0", "type": "agent_message", "text": '{"tier":"fast","reason":"short"}', "phase": "final_answer"},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 12704,
                    "cached_input_tokens": 9088,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 19,
                    "reasoning_output_tokens": 4,
                },
            },
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    adapter = CodexCliAdapter(
        model="gpt-6-luna",
        cli_bin=str(fake_bin),
        effort="low",
        timeout_s=30.0,
        runner=runner,
    )
    obs = adapter.observe_runtime_config()
    assert obs["harness_meta"]["cli_version"] == "codex-cli 0.177.4"
    assert obs["harness_meta"]["adapter_id"] == "codex_cli"
    assert obs["harness_meta"]["isolation_mode"] == "read_only_ephemeral"

    schema = {
        "type": "object",
        "properties": {"tier": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["tier", "reason"],
        "additionalProperties": False,
    }
    res = adapter.execute_request(
        {
            "messages": [
                {"role": "system", "content": "Return JSON only."},
                {"role": "user", "content": "Classify this log."},
            ],
            "response_format": {"type": "json_schema", "json_schema": {"name": "triage", "schema": schema}},
        }
    )
    assert res.error is None
    assert res.content == '{"tier":"fast","reason":"short"}'
    assert res.prompt_tokens == 12704
    assert res.completion_tokens == 19
    assert res.api_duration_ms is None
    assert res.metadata["thread_id"] == "thr-123"
    assert res.metadata["isolation_mode"] == "read_only_ephemeral"
    assert res.metadata["used_output_schema"] is True
    assert res.metadata["cached_input_tokens"] == 9088
    assert res.metadata["reasoning_output_tokens"] == 4
    assert res.metadata["tps_basis"] == "wall_clock_ms"

    call_cmd = seen_cmds[-1]
    assert call_cmd[1] == "exec"
    assert "--ephemeral" in call_cmd
    assert "--ignore-user-config" in call_cmd
    assert "--ignore-rules" in call_cmd
    assert "--skip-git-repo-check" in call_cmd
    assert "-s" in call_cmd and "read-only" in call_cmd
    assert "--color" in call_cmd and "never" in call_cmd
    assert "--json" in call_cmd
    assert 'approval_policy="never"' in call_cmd
    assert 'model_reasoning_effort="low"' in call_cmd
    assert "-m" in call_cmd and "gpt-6-luna" in call_cmd
    assert "--output-schema" in call_cmd
    assert call_cmd[-1] == "-"
    assert seen_schema_contents == [schema]
    assert "[SYSTEM]" in seen_inputs[0]
    assert "Return JSON only." in seen_inputs[0]
    assert "[PROMPT]" in seen_inputs[0]


def test_codex_cli_turn_failed_and_auth_remediation(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)

    def model_fail_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="codex-cli 0.177.4\n", stderr="")
        stdout = _jsonl(
            {"type": "thread.started", "thread_id": "thr-err"},
            {"type": "item.completed", "item": {"id": "item_0", "type": "error", "message": "Model metadata not found."}},
            {"type": "turn.started"},
            {"type": "error", "message": "The 'bad-model' model is not supported."},
            {"type": "turn.failed", "error": {"message": "The 'bad-model' model is not supported."}},
        )
        return subprocess.CompletedProcess(cmd, 1, stdout=stdout, stderr="")

    adapter = CodexCliAdapter(model="bad-model", cli_bin=str(fake_bin), runner=model_fail_runner)
    res = adapter.execute_request({"messages": [{"role": "user", "content": "hi"}]})
    assert res.error is not None
    assert "not supported" in res.error
    assert res.metadata["item_errors"] == ["Model metadata not found."]

    def auth_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="codex-cli 0.177.4\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Not logged in. Please run codex login.\n")

    auth_adapter = CodexCliAdapter(cli_bin=str(fake_bin), runner=auth_runner)
    auth_res = auth_adapter.execute_request({"messages": [{"role": "user", "content": "hi"}]})
    assert auth_res.error is not None and "codex login" in auth_res.error
    cls, reason = classify_failure(
        {"mode": "remote", "verdict": "FAILED", "checks": {}, "reasons": ["first_pass_accuracy (0.0000) < role SLA (1.0000)"]},
        [{"error": auth_res.error}],
    )
    assert cls == "auth_required"
    assert "codex login" in reason


def test_codex_cli_bare_object_schema_falls_back_to_prompt_and_advisory_item_error(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)
    seen_cmd: list[str] = []
    seen_input: list[str] = []

    def runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="codex-cli 0.177.4\n", stderr="")
        seen_cmd.extend(cmd)
        seen_input.append(str(kwargs.get("input") or ""))
        stdout = _jsonl(
            {"type": "thread.started", "thread_id": "thr-ok"},
            {"type": "item.completed", "item": {"id": "item_0", "type": "error", "message": "Advisory metadata warning."}},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"id": "item_1", "type": "agent_message", "text": '{"ok": true}', "phase": "final_answer"}},
            {"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 5}},
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    adapter = CodexCliAdapter(cli_bin=str(fake_bin), runner=runner)
    res = adapter.execute_request(
        {
            "messages": [{"role": "user", "content": "Return ok"}],
            "response_format": {"type": "json_object"},
        }
    )
    assert res.error is None
    assert res.content == '{"ok": true}'
    assert res.metadata["used_output_schema"] is False
    assert res.metadata["item_errors"] == ["Advisory metadata warning."]
    assert "--output-schema" not in seen_cmd
    assert "[OUTPUT FORMAT]" in seen_input[0]


def test_codex_cli_pipeline_receipts_and_strict_block(tmp_path: Path) -> None:
    fake_bin = _make_fake_bin(tmp_path)

    def runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="codex-cli 0.177.4\n", stderr="")
        prompt = str(kwargs.get("input") or "")
        if "dry-run benchmark" in prompt:
            text = json.dumps(
                {
                    "tool_calls": [
                        {
                            "name": "run_benchmark_dry_run",
                            "arguments": {"model_id": "demo-8b-q4", "role": "coding_worker"},
                        }
                    ]
                }
            )
        elif "tier" in prompt:
            text = '{"tier":"fast","reason":"short summary task"}'
        else:
            text = (
                '{"root_cause":"division by zero",'
                '"failing_files":["metrics.py"],'
                '"recommended_action":"guard total_seconds <= 0"}'
            )
        stdout = _jsonl(
            {"type": "thread.started", "thread_id": "thr-pipe"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"id": "item_0", "type": "agent_message", "text": text, "phase": "final_answer"}},
            {"type": "turn.completed", "usage": {"input_tokens": 120, "output_tokens": 22}},
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    blocked = pipe.run(
        model_id="default",
        runtime_id="codex_cli",
        role_id="router_triage",
        mode="strict",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
    )
    assert blocked["ok"] is False
    assert blocked["stage"] == "preflight"
    assert any(b["code"] == "strict_requires_conformance_runtime" for b in blocked["dossier"]["blockers"])

    adapter = CodexCliAdapter(cli_bin=str(fake_bin), runner=runner)
    res = pipe.run(
        model_id="default",
        runtime_id="codex_cli",
        role_id="router_triage",
        mode="remote",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=adapter,
        run_id="run-codex-cli-1",
    )
    assert res["ok"] is True
    assert res["verdict"]["verdict"] == "OBSERVED_UNVERIFIED_RUNTIME"
    assert res["verdict"]["promotion_eligible"] is False
    assert "|remote-cli-harness|" in res["verdict"]["target_key"]
    assert res["resolved_config"]["settings"] == {}
    assert verify_receipt_bundle(tmp_path / "runs" / "run-codex-cli-1")["ok"] is True

    campaign = json.loads((tmp_path / "runs" / "run-codex-cli-1" / "campaign.json").read_text(encoding="utf-8"))
    assert campaign["runtime_obs_summary"]["harness_meta"]["runtime_kind"] == "cli_harness"
    assert campaign["runtime_obs_summary"]["harness_meta"]["adapter_id"] == "codex_cli"
    assert campaign["runtime_obs_summary"]["harness_meta"]["isolation_mode"] == "read_only_ephemeral"


def test_postflight_wall_clock_tps_advisory_only_for_cli_harnesses() -> None:
    from osiris_bench.gates.postflight import _check_repetition_stability

    role_spec = {"slas": {"min_decode_tps": 20.0, "max_tps_cv_pct": 25.0}}
    cli_probes = [
        {
            "phase": "warm",
            "probe_id": "p1",
            "decode_tps": 11.35,
            "metadata": {"runtime_kind": "cli_harness", "tps_basis": "wall_clock_ms"},
        }
    ]
    cli_chk = _check_repetition_stability(role_spec, cli_probes)
    assert cli_chk["status"] == "VERIFIED"
    assert cli_chk["tps_sla_enforced"] is False
    assert cli_chk["tps_basis"] == "wall_clock_ms"
    assert cli_chk["avg_decode_tps"] == 11.35
    assert cli_chk["errors"] == []
    assert any("advisory only" in w for w in cli_chk["warnings"])

    local_probes = [
        {
            "phase": "warm",
            "probe_id": "p1",
            "decode_tps": 11.35,
            "metadata": {},
        }
    ]
    local_chk = _check_repetition_stability(role_spec, local_probes)
    assert local_chk["status"] == "FAILED"
    assert local_chk["tps_sla_enforced"] is True
    assert any("avg_decode_tps" in e for e in local_chk["errors"])
