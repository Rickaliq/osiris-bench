"""Contract tests for explicit config provenance and live runtime config adoption."""

from __future__ import annotations

from pathlib import Path

from osiris_bench.adapters.base import InferenceResult
from osiris_bench.config.resolver import (
    EffectiveConfigResolver,
    extract_runtime_declared_settings,
)
from osiris_bench.gates.postflight import verify_postflight
from osiris_bench.pipeline import OsirisPipeline


class _ManagedProbeAdapter:
    adapter_id = "llama_server"
    runtime_kind = "managed_server"
    supports_applied_config_probe = True

    def __init__(self, obs: dict) -> None:
        self._obs = obs

    def observe_runtime_config(self) -> dict:
        return dict(self._obs)

    def execute_request(self, payload: dict, *, timeout_s: float | None = None) -> InferenceResult:
        return InferenceResult(
            content='{"tier":"fast","reason":"ok"}',
            tool_calls=[{"function": {"name": "get_weather", "arguments": '{"city":"Denver"}'}}],
            finish_reason="stop",
            prompt_tokens=20,
            completion_tokens=10,
            total_ms=10.0,
            decode_tps=40.0,
        )


def test_extract_runtime_declared_settings_parses_live_and_rejects_synthetic() -> None:
    live_obs = {
        "source": "live",
        "config_sha256": "abc123def456",
        "argv": [
            "/usr/bin/llama-server",
            "--ctx-size", "32768",
            "--parallel", "1",
            "--batch-size", "512",
            "--ubatch-size", "512",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--flash-attn", "on",
        ],
        "server_props": {"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1},
    }
    parsed = extract_runtime_declared_settings(live_obs)
    assert parsed == {
        "ctx_size": 32768,
        "parallel": 1,
        "batch_size": 512,
        "ubatch_size": 512,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "flash_attn": True,
    }

    synthetic = dict(live_obs, source="synthetic")
    assert extract_runtime_declared_settings(synthetic) == {}
    assert extract_runtime_declared_settings({}) == {}

    # Lazy-loading stopped runtime forwarding catalog-declared ctx_size/parallel
    # without faking server_props/server_slots/argv.
    stopped_catalog_obs = {
        "state": "stopped",
        "ready": False,
        "ctx_size": 65536,
        "parallel": 1,
        "ctx_per_slot": 65536,
        "ctx_per_slot_source": "catalog",
    }
    assert extract_runtime_declared_settings(stopped_catalog_obs) == {
        "ctx_size": 65536,
        "parallel": 1,
    }
    assert extract_runtime_declared_settings(dict(stopped_catalog_obs, source="synthetic")) == {}


def test_resolver_runtime_declared_precedence_and_verified_drift_advisory() -> None:
    class _FakeStore:
        def get_verified_working_config(self, model_id, runtime_id, hw_sig):
            return {
                "run_id": "run-old-verified",
                "settings": {"cache_type_v": "q4_0", "ubatch_size": 256},
            }

    resolver = EffectiveConfigResolver(index_store=_FakeStore())
    hw = {"hardware_signature": "test-gpu-16gb", "primary_vram_gib": 16.0}
    live_obs = {
        "source": "live",
        "config_sha256": "deadbeef1234",
        "argv": [
            "llama-server",
            "--ctx-size", "32768",
            "--parallel", "1",
            "--batch-size", "512",
            "--ubatch-size", "512",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--flash-attn", "on",
        ],
    }

    cfg = resolver.resolve(
        model_id="qwen4-35b-a3b-Q4_K_XL",
        runtime_id="llama_server",
        role_id="mcp_agent",
        hardware=hw,
        runtime_obs=live_obs,
        overrides={"parallel": 2},
    )
    assert cfg.family_id == "qwen4_moe"
    # runtime_declared overrides family_prior and verified_working_config
    assert cfg.settings["cache_type_v"] == "q8_0"
    assert cfg.provenance["cache_type_v"]["source"] == "runtime_declared"
    assert cfg.settings["ubatch_size"] == 512
    assert cfg.provenance["ubatch_size"]["source"] == "runtime_declared"
    # user_override still wins over runtime_declared
    assert cfg.settings["parallel"] == 2
    assert cfg.provenance["parallel"]["source"] == "user_override"
    # origin counts make explicit vs prior transparent
    assert cfg.config_origin_counts["runtime_declared"] >= 5
    assert cfg.config_origin_counts["user_override"] == 1
    assert any(a["code"] == "runtime_differs_from_verified_config" for a in cfg.advisories)


def test_pipeline_adopts_live_runtime_declared_without_masking_user_override_drift(tmp_path: Path) -> None:
    obs = {
        "source": "live",
        "config_sha256": "cafebabe0001",
        "argv": [
            "llama-server",
            "--ctx-size", "32768",
            "--parallel", "1",
            "--batch-size", "512",
            "--ubatch-size", "512",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--flash-attn", "on",
        ],
        "server_props": {"default_generation_settings": {"n_ctx": 32768}, "total_slots": 1},
    }
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    rt = _ManagedProbeAdapter(obs)
    dossier = pipe.preflight(
        model_id="qwen4-35b-a3b-Q4_K_XL",
        runtime_id="llama_server",
        role_id="router_triage",
        mode="remote",
        adapter=rt,
        hardware={"hardware_signature": "gpu-test", "primary_vram_gib": 16.0},
    )
    assert dossier["status"] == "PASS"
    assert dossier["target"]["settings"]["cache_type_v"] == "q8_0"
    assert dossier["target"]["settings"]["ubatch_size"] == 512
    assert dossier["resolved_config"]["provenance"]["cache_type_v"]["source"] == "runtime_declared"
    assert dossier["resolved_config"]["config_origin_counts"]["runtime_declared"] >= 6

    # Without explicit override, conformance passes cleanly.
    ok_verdict = verify_postflight(
        dossier=dossier,
        probe_results=[{"phase": "warm", "first_pass_ok": True, "decode_tps": 40.0}],
        runtime_obs=obs,
    )
    assert ok_verdict["checks"]["applied_config_conformance"]["status"] == "VERIFIED"

    # With explicit user override contradicting live server, postflight MUST still fail closed.
    override_dossier = pipe.preflight(
        model_id="qwen4-35b-a3b-Q4_K_XL",
        runtime_id="llama_server",
        role_id="router_triage",
        mode="remote",
        adapter=rt,
        overrides={"cache_type_v": "q4_0"},
        hardware={"hardware_signature": "gpu-test", "primary_vram_gib": 16.0},
    )
    assert override_dossier["target"]["settings"]["cache_type_v"] == "q4_0"
    assert override_dossier["resolved_config"]["provenance"]["cache_type_v"]["source"] == "user_override"
    fail_verdict = verify_postflight(
        dossier=override_dossier,
        probe_results=[{"phase": "warm", "first_pass_ok": True, "decode_tps": 40.0}],
        runtime_obs=obs,
    )
    assert fail_verdict["verdict"] == "FAILED"
    assert any("cache_type_v" in m for m in fail_verdict["checks"]["applied_config_conformance"]["mismatches"])
