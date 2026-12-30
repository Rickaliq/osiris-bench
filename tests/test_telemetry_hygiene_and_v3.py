"""Unit tests for OSIRIS_INDEX_DB anchoring, expanded thinking_tokens extraction, and calibration_v3."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from osiris_bench.adapters.agy_cli import AgyCliAdapter
from osiris_bench.adapters.cli_agent import TranslatedPrompt
from osiris_bench.adapters.openai_compat import OpenAICompatAdapter
from osiris_bench.config.schema import build_default_config
from osiris_bench.packs.registry import load_probe_pack, validate_probe_pack
from osiris_bench.store.index import default_index_db, default_runs_dir


def test_default_index_db_respects_env_and_avoids_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OSIRIS_INDEX_DB", raising=False)
    resolved = default_index_db()
    assert resolved.is_absolute()
    assert ".local/share/0-Osiris/osiris.sqlite3" in resolved.as_posix()

    custom = tmp_path / "custom.sqlite3"
    monkeypatch.setenv("OSIRIS_INDEX_DB", str(custom))
    assert default_index_db() == custom
    cfg = build_default_config(hardware={"hardware_signature": "test"})
    assert cfg["defaults"]["index_db"] == str(custom)


def test_default_runs_dir_respects_env_and_avoids_stray_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OSIRIS_RUNS_DIR", raising=False)
    resolved = default_runs_dir(cwd=tmp_path)
    assert resolved.is_absolute()
    assert resolved.as_posix().endswith(".local/share/0-Osiris/runs")

    repo_like = tmp_path / "repo"
    (repo_like / "src" / "osiris_bench").mkdir(parents=True)
    (repo_like / "runs").mkdir()
    assert default_runs_dir(cwd=repo_like) == repo_like / "runs"

    custom = tmp_path / "custom_runs"
    monkeypatch.setenv("OSIRIS_RUNS_DIR", str(custom))
    assert default_runs_dir(cwd=tmp_path) == custom
    cfg = build_default_config(hardware={"hardware_signature": "test"})
    assert cfg["defaults"]["runs_dir"] == str(custom)


def test_openai_compat_expanded_thinking_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = OpenAICompatAdapter(base_url="http://127.0.0.1:18380/v1", model="local-qwen", stream=False)

    # Case 1: reasoning_output_tokens at top-level usage
    monkeypatch.setattr(
        adapter,
        "_post_json",
        lambda url, body, timeout_s=None: (
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 25, "reasoning_output_tokens": 14},
            },
            42.0,
        ),
    )
    res1 = adapter.execute_request({"messages": [{"role": "user", "content": "hi"}]})
    assert res1.metadata["thinking_tokens"] == 14
    assert res1.metadata["thinking_tokens_source"] == "usage"

    # Case 2: reasoning_content present without token count
    monkeypatch.setattr(
        adapter,
        "_post_json",
        lambda url, body, timeout_s=None: (
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "ok", "reasoning_content": "step 1"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 25},
            },
            42.0,
        ),
    )
    res2 = adapter.execute_request({"messages": [{"role": "user", "content": "hi"}]})
    assert "thinking_tokens" not in res2.metadata
    assert res2.metadata["thinking_tokens_source"] == "reasoning_content_present_unreported"


def test_agy_cli_expanded_thinking_tokens() -> None:
    adapter = AgyCliAdapter(model="gemini-helium-medium")
    translated = TranslatedPrompt(prompt="hi", system_prompt="", json_schema=None, is_tool_call=False, translation_mode="prompt")
    stdout = json.dumps({
        "status": "SUCCESS",
        "result": "ok",
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 19},
        },
    })
    res = adapter.parse_output(stdout=stdout, stderr="", returncode=0, elapsed_ms=100.0, translated=translated)
    assert res.metadata["thinking_tokens"] == 19
    assert res.metadata["thinking_tokens_source"] == "usage_details"


def test_calibration_v3_pack_valid() -> None:
    pack = load_probe_pack("calibration_v3")
    assert validate_probe_pack(pack) == []
    ids = {p["probe_id"] for p in pack["probes"]}
    assert {
        "native_schema_nested_release_plan",
        "native_schema_strict_error_envelope",
        "pytest_mutant_sliding_window",
        "dag8_2worker_optimal_schedule",
        "fsm_nested_savepoint_rollback",
        "nested_multi_constraint_release_matrix_v3",
        "truncation_headroom_manifest_v3",
    }.issubset(ids)
