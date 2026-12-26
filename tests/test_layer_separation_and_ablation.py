"""Contract tests for 4-axis layer separation, controlled ablation, and mock-tool sandbox."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.adapters.agy_cli import AgyCliAdapter
from osiris_bench.adapters.base import BaseRuntimeAdapter, InferenceResult
from osiris_bench.adapters.claude_cli import ClaudeCliAdapter
from osiris_bench.adapters.codex_cli import CodexCliAdapter
from osiris_bench.cli import main as cli_main
from osiris_bench.explorer.builder import render_explorer_html
from osiris_bench.gates.postflight import verify_postflight
from osiris_bench.gates.preflight import PreflightRequest, run_preflight
from osiris_bench.packs.registry import load_probe_pack, resolve_suite_packs
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.scoring.calibration import calibrate_runs
from osiris_bench.store.index import IndexStore


class _ScriptedAdapter(BaseRuntimeAdapter):
    adapter_id = "scripted_http"
    runtime_kind = "runtime"
    supports_applied_config_probe = True

    def __init__(
        self,
        *,
        responses: list[InferenceResult] | None = None,
        layer_preset: str | None = None,
        layers_active: list[str] | None = None,
        runtime_kind: str = "runtime",
    ) -> None:
        super().__init__(base_url="http://127.0.0.1:8080/v1", model="mock-model")
        self._responses = list(responses or [])
        self._idx = 0
        self.layer_preset = layer_preset
        self.layers_active = layers_active
        self.runtime_kind = runtime_kind

    def probe_health(self) -> dict[str, Any]:
        return {"ok": True}

    def observe_runtime_config(self) -> dict[str, Any]:
        obs: dict[str, Any] = {
            "cli_args": "--ctx-size 16384 --cache-type-k q8_0 --cache-type-v q4_0 --flash-attn on --batch-size 512 --ubatch-size 256",
            "server_props": {"default_generation_settings": {"n_ctx": 16384}},
            "runtime_kind": self.runtime_kind,
        }
        if self.layer_preset is not None:
            obs["layer_preset"] = self.layer_preset
        if self.layers_active is not None:
            obs["layers_active"] = list(self.layers_active)
        return obs

    def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
        if self._idx < len(self._responses):
            out = self._responses[self._idx]
            self._idx += 1
            return out
        return InferenceResult(content='{"ok": true}', prompt_tokens=20, completion_tokens=10, decode_tps=40.0, total_ms=250.0)


def _strict_hw() -> dict[str, Any]:
    return {"hardware_signature": "mock-gpu-16gb", "usable_vram_gib": 14.0, "total_vram_gib": 16.0}


def test_cli_adapters_never_self_declare_bare_model() -> None:
    for cls in (ClaudeCliAdapter, AgyCliAdapter, CodexCliAdapter):
        inst = cls(model="demo")
        assert inst.default_eval_layer != "bare_model"
        assert inst.default_tool_protocol == "prompt_emulated_tool_call"
        obs = inst.observe_runtime_config()["harness_meta"]
        assert obs["eval_layer"] == "prompt_wrapped"
        assert obs["harness_id"] == inst.adapter_id


def test_preflight_rejects_invalid_eval_context_axes() -> None:
    dossier = run_preflight(
        PreflightRequest(
            model_id="demo",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            hardware=_strict_hw(),
            eval_layer="totally_fake_layer",
        )
    )
    assert dossier["status"] == "BLOCK"
    assert any(b["code"] == "invalid_eval_context" for b in dossier["blockers"])


def test_postflight_blocks_bare_model_with_active_middleware() -> None:
    dossier = run_preflight(
        PreflightRequest(
            model_id="demo",
            runtime_id="llama_server",
            role_id="router_triage",
            mode="remote",
            hardware=_strict_hw(),
            eval_layer="bare_model",
            tool_surface="none",
            tool_protocol="none",
        )
    )
    samples = [
        {"phase": "warm", "pack_id": "p", "probe_id": "q1", "first_pass_ok": True, "recovered_ok": True, "decode_tps": 30.0},
    ]
    v_preset = verify_postflight(
        dossier=dossier,
        probe_results=samples,
        runtime_obs={"layer_preset": "benchmark_hooked"},
    )
    assert v_preset["verdict"] == "FAILED"
    assert v_preset["checks"]["layer_isolation"]["status"] == "FAILED"

    v_layers = verify_postflight(
        dossier=dossier,
        probe_results=samples,
        runtime_obs={"layers_active": ["pre_turn_hooks"]},
    )
    assert v_layers["verdict"] == "FAILED"
    assert "active middleware layers" in " ".join(v_layers["reasons"])

    v_cli = verify_postflight(
        dossier=dossier,
        probe_results=samples,
        runtime_obs={"harness_meta": {"runtime_kind": "cli_harness"}},
    )
    assert v_cli["verdict"] == "FAILED"


def test_match_role_and_compare_isolate_eval_layers(tmp_path: Path) -> None:
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    triage_ok = InferenceResult(
        content='{"tier": "fast", "reason": "Short build log summary."}',
        prompt_tokens=100,
        completion_tokens=40,
        decode_tps=45.0,
        total_ms=900.0,
    )
    summary_ok = InferenceResult(
        content='{"root_cause": "ZeroDivisionError", "failing_files": ["metrics.py"], "recommended_action": "Guard total_seconds <= 0"}',
        prompt_tokens=110,
        completion_tokens=35,
        decode_tps=45.0,
        total_ms=800.0,
    )
    tool_ok = InferenceResult(
        content="",
        tool_calls=[{"type": "function", "function": {"name": "run_benchmark_dry_run", "arguments": '{"model_id":"demo-8b-q4","role":"coding_worker"}'}}],
        prompt_tokens=120,
        completion_tokens=30,
        decode_tps=45.0,
        total_ms=700.0,
    )
    # 1. Hooked run passes everything — must NOT satisfy default bare_model match_role.
    hooked = pipe.run(
        model_id="demo-model",
        runtime_id="scripted_http",
        role_id="router_triage",
        mode="remote",
        hardware=_strict_hw(),
        adapter=_ScriptedAdapter(responses=[triage_ok, summary_ok, tool_ok], layer_preset="benchmark_hooked"),
        eval_layer="hooked_runtime",
        tool_surface="narrow_tools",
        tool_protocol="native_tool_call",
        harness_id="hook_bridge",
        warmups=0,
        run_id="run-hooked",
    )
    assert hooked["ok"], hooked

    # 2. Bare run on same model/packs — passes and matches bare_model.
    bare = pipe.run(
        model_id="demo-model",
        runtime_id="scripted_http",
        role_id="router_triage",
        mode="remote",
        hardware=_strict_hw(),
        adapter=_ScriptedAdapter(responses=[triage_ok, summary_ok, tool_ok], layer_preset="benchmark_raw"),
        eval_layer="bare_model",
        tool_surface="narrow_tools",
        tool_protocol="native_tool_call",
        harness_id="none",
        warmups=0,
        run_id="run-bare",
    )
    assert bare["ok"], bare

    store = IndexStore(tmp_path / "osiris.sqlite3")
    # In remote mode neither is VERIFIED, so use include_observed=True to verify strict layer filtering.
    m_bare = store.match_role("router_triage", include_observed=True, eval_layer="bare_model")
    assert [m["run_id"] for m in m_bare["matches"]] == ["run-bare"]
    m_hook = store.match_role("router_triage", include_observed=True, eval_layer="hooked_runtime")
    assert [m["run_id"] for m in m_hook["matches"]] == ["run-hooked"]

    # Strict compare splits into 2 separate strata.
    cmp_sep = store.compare_runs()
    assert cmp_sep["group_count"] == 2
    assert not cmp_sep["allow_mixed_layers"]

    # Mixed compare pools them with an explicit confounding warning + low_repeat_power advisory.
    cmp_mix = store.compare_runs(allow_mixed_layers=True)
    assert cmp_mix["group_count"] == 1
    grp = cmp_mix["groups"][0]
    assert grp["confounded_layers_warning"] is True
    assert any("confounded_layers_warning" in a for a in grp["advisories"])
    assert any("low_repeat_power" in a for a in grp["advisories"])

    # Calibration treats bare_model and hooked_runtime as 2 distinct target buckets.
    cal = calibrate_runs(store.list_runs())
    for p in cal["probes"]:
        assert p["distinct_targets"] == 2

    # Explorer HTML includes layer & surface filter controls.
    html_out = render_explorer_html(index_db_path=tmp_path / "osiris.sqlite3", output_path=tmp_path / "report.html")
    html = html_out.read_text(encoding="utf-8")
    assert 'id="layerFilter"' in html
    assert 'id="surfaceFilter"' in html


def test_ablate_reports_paired_flips_and_deltas(tmp_path: Path) -> None:
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    bad_triage = InferenceResult(content='{"wrong": true}', prompt_tokens=100, completion_tokens=20, decode_tps=40.0, total_ms=500.0)
    ok_triage = InferenceResult(
        content='{"tier": "fast", "reason": "Short build log."}',
        prompt_tokens=110,
        completion_tokens=30,
        decode_tps=40.0,
        total_ms=650.0,
    )
    ok_summary = InferenceResult(
        content='{"root_cause": "ZeroDivisionError", "failing_files": ["metrics.py"], "recommended_action": "Guard divisor"}',
        prompt_tokens=115,
        completion_tokens=25,
        decode_tps=40.0,
        total_ms=600.0,
    )
    ok_tool = InferenceResult(
        content="",
        tool_calls=[{"type": "function", "function": {"name": "run_benchmark_dry_run", "arguments": '{"model_id":"demo-8b-q4","role":"coding_worker"}'}}],
        prompt_tokens=120,
        completion_tokens=25,
        decode_tps=40.0,
        total_ms=600.0,
    )

    def _factory(cond: dict[str, Any]) -> _ScriptedAdapter:
        if cond["label"] == "bare":
            return _ScriptedAdapter(responses=[bad_triage, ok_summary, ok_tool], layer_preset="benchmark_raw")
        return _ScriptedAdapter(responses=[ok_triage, ok_summary, ok_tool], layer_preset="benchmark_hooked")

    report = pipe.ablate(
        model_id="demo-model",
        runtime_id="scripted_http",
        role_id="router_triage",
        mode="remote",
        hardware=_strict_hw(),
        adapter_factory=_factory,
        conditions=[
            {"label": "bare", "eval_layer": "bare_model", "tool_surface": "narrow_tools", "tool_protocol": "native_tool_call"},
            {"label": "hooked", "eval_layer": "hooked_runtime", "tool_surface": "narrow_tools", "tool_protocol": "native_tool_call"},
        ],
        warmups=0,
        run_prefix="abl-test",
    )
    assert report["schema_version"] == "osiris-ablation/v1"
    comp = report["comparisons"][0]
    assert len(comp["fixed"]) == 1
    assert comp["regressed"] == []
    assert comp["first_pass_delta"] == 0.3333
    assert comp["token_delta"] == 20
    assert comp["low_repeat_power"] is True


def test_tool_loop_harness_resilience_and_factorial_packs(tmp_path: Path) -> None:
    hr_pack = load_probe_pack("harness_resilience_v1")
    tsf_pack = load_probe_pack("tool_surface_factorial_v1")
    assert len(hr_pack["probes"]) == 4
    assert len(tsf_pack["probes"]) == 6
    assert "harness_resilience_v1" in resolve_suite_packs(suite_id="harness")
    assert "tool_surface_factorial_v1" in resolve_suite_packs(suite_id="surface_factorial")
    # Confirm isolation from bare-model suites.
    for bare_suite in ("smoke", "core", "hard", "frontier", "full_v2"):
        assert "harness_resilience_v1" not in resolve_suite_packs(suite_id=bare_suite)

    # Run hr_schema_error_recovery end-to-end with scripted 3-turn recovery.
    single_probe_pack = {
        **hr_pack,
        "pack_id": "hr_mini",
        "probes": [hr_pack["probes"][0]],
    }
    mini_path = tmp_path / "hr_mini.json"
    mini_path.write_text(json.dumps(single_probe_pack), encoding="utf-8")

    # Need a role whose required_capabilities are covered by hr_pack; use mcp_agent.
    adapter = _ScriptedAdapter(
        responses=[
            InferenceResult(
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "get_quota", "arguments": '{"service":"billing"}'}}],
                prompt_tokens=50, completion_tokens=15, total_ms=100.0,
            ),
            InferenceResult(
                tool_calls=[{"id": "c2", "type": "function", "function": {"name": "get_quota", "arguments": '{"service":"billing"}'}}],
                prompt_tokens=70, completion_tokens=15, total_ms=120.0,
            ),
            InferenceResult(
                content='{"quota": 250, "status": "ok"}',
                prompt_tokens=90, completion_tokens=12, total_ms=90.0,
            ),
        ]
    )
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    res = pipe.run(
        model_id="demo-model",
        runtime_id="scripted_http",
        role_id="mcp_agent",
        mode="remote",
        hardware=_strict_hw(),
        probe_pack_ids=["harness_resilience_v1"],
        adapter=adapter,
        warmups=0,
        run_id="loop-test",
    )
    assert res["eval_context"]["eval_layer"] == "agent_harness"
    assert res["eval_context"]["tool_protocol"] == "live_tool_loop"
    store = IndexStore(tmp_path / "osiris.sqlite3")
    rec = store.list_runs()[0]
    first_sample = next(s for s in rec["samples"] if s["probe_id"] == "hr_schema_error_recovery")
    assert first_sample["scorer_receipt"]["first_pass_ok"] is False
    assert first_sample["scorer_receipt"]["recovered_ok"] is True
    assert first_sample["metadata"]["interventions"]["injected_errors"] == 1
    assert first_sample["metadata"]["tool_loop_turns"] == 3


def test_cli_compare_allow_mixed_layers_flag(tmp_path: Path, capsys: Any) -> None:
    db = tmp_path / "idx.sqlite3"
    IndexStore(db)
    rc = cli_main(["compare", "--index-db", str(db), "--allow-mixed-layers"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["allow_mixed_layers"] is True
