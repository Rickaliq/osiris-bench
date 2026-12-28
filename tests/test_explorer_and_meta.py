"""Unit tests for model/quant metadata parsing, SQLite migration, class priors rollup, and explorer."""

from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path
from typing import Any

from osiris_bench.cli import main as cli_main
from osiris_bench.explorer.builder import build_explorer_payload, render_explorer_html
from osiris_bench.scoring.calibration import load_class_priors_rollup
from osiris_bench.store.index import (
    IndexStore,
    _parse_params_b_safe,
    parse_model_quant_meta,
)


def _write_bundle(
    runs_dir: Path,
    run_id: str,
    *,
    model_id: str = "demo-8b-q4_k_m",
    runtime_id: str = "llama_server",
    hardware_signature: str = "mock-gpu-16gb",
    role_id: str = "router_triage",
    mode: str = "strict",
    verdict: str = "VERIFIED",
    promotion_eligible: bool = True,
    first_pass_accuracy: float = 1.0,
    recovered_accuracy: float | None = 1.0,
    recorded_at: str = "2026-12-27T00:00:00+00:00",
    settings: dict[str, Any] | None = None,
    eval_layer: str = "bare_model",
    tool_surface: str = "none",
    tool_protocol: str = "none",
    harness_id: str = "none",
    pack_ids: list[str] | None = None,
    samples: list[dict[str, Any]] | None = None,
    checks: dict[str, Any] | None = None,
    reasons: list[str] | None = None,
    warnings: list[str] | None = None,
) -> Path:
    rd = runs_dir / run_id
    rd.mkdir(parents=True, exist_ok=True)
    effective_settings = settings if settings is not None else {"ctx_size": 16384}
    effective_packs = pack_ids if pack_ids is not None else ["core_json_v1"]
    effective_samples = samples if samples is not None else [
        {
            "phase": "warm",
            "pack_id": effective_packs[0],
            "probe_id": "p1",
            "repeat_index": 1,
            "scorer_receipt": {"first_pass_ok": True, "recovered_ok": True, "detail": "ok"},
            "normalized_result": {"prompt_tokens": 100, "completion_tokens": 50, "total_ms": 1000.0, "decode_tps": 50.0},
            "metadata": {"tps_basis": "reported"},
        }
    ]
    dossier = {
        "mode": mode,
        "dossier_sha256": f"sha-{run_id}",
        "role_spec": {"role_id": role_id},
        "target": {
            "model_id": model_id,
            "runtime_id": runtime_id,
            "hardware_signature": hardware_signature,
            "settings_hash": f"sh-{run_id}",
            "settings": effective_settings,
            "eval_context": {
                "eval_layer": eval_layer,
                "tool_surface": tool_surface,
                "tool_protocol": tool_protocol,
                "harness_id": harness_id,
            },
        },
    }
    campaign = {
        "run_id": run_id,
        "role_id": role_id,
        "probe_pack_ids": effective_packs,
        "samples": effective_samples,
    }
    rep_check: dict[str, Any] = {"status": "PASSED", "avg_decode_tps": 50.0, "warnings": list(warnings or [])}
    verdict_obj = {
        "verdict": verdict,
        "promotion_eligible": promotion_eligible,
        "first_pass_accuracy": first_pass_accuracy,
        "recovered_accuracy": recovered_accuracy,
        "generated_at": recorded_at,
        "reasons": list(reasons or []),
        "checks": {"repetition_stability": rep_check, **(checks or {})},
    }
    (rd / "preflight_dossier.json").write_text(json.dumps(dossier), encoding="utf-8")
    (rd / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")
    (rd / "postflight_verdict.json").write_text(json.dumps(verdict_obj), encoding="utf-8")
    return rd


def test_parse_model_quant_meta_precedence_and_non_mutation() -> None:
    gpu_settings = {"ctx_size": 16384}
    snap = copy.deepcopy(gpu_settings)

    # Decimal, multi-digit integer, single-decimal hyphen precedence.
    assert _parse_params_b_safe("demo-7.5b-q4_k_m") == 7.5
    assert _parse_params_b_safe("muse-glimmer-1-5-30b-magnitude-qad-iq3-xxs") == 30.0
    assert _parse_params_b_safe("qwen3-8-27b-mtp-swift2-5-rco-igsq3-xxs") == 27.0
    assert _parse_params_b_safe("qwen4-35b-a3b-16gb-reap50-ud-q4-k-xl") == 35.0
    assert _parse_params_b_safe("lfm2-5-1-2b-thinking-q6-k") == 1.2
    assert _parse_params_b_safe("llama3-8b-q4_k_m") == 8.0
    assert _parse_params_b_safe("gemini-helium-low") is None
    assert _parse_params_b_safe("gpt-6-luna") is None

    m_muse = parse_model_quant_meta("muse-glimmer-1-5-30b-magnitude-qad-iq3-xxs", gpu_settings)
    assert m_muse["quant_recipe"] == "QAD_IQ3_XXS"
    assert m_muse["quant_tier_bits"] == 3.06
    assert m_muse["fit_regime_hint"] == "16gb_fit"
    assert m_muse["arch_class"] == "dense"

    m_qwen38 = parse_model_quant_meta("qwen3-8-27b-mtp-swift2-5-rco-igsq3-xxs", gpu_settings)
    assert m_qwen38["model_family"] == "qwen3_dense"
    assert m_qwen38["quant_recipe"] == "RCO_IGSQ3_XXS"
    assert m_qwen38["quant_tier_bits"] == 3.06
    assert m_qwen38["fit_regime_hint"] == "16gb_fit"

    m_qwen4 = parse_model_quant_meta("qwen4-35b-a3b-16gb-reap50-ud-q4-k-xl", gpu_settings)
    assert m_qwen4["model_family"] == "qwen4_moe"
    assert m_qwen4["arch_class"] == "moe"
    assert m_qwen4["quant_recipe"] == "REAP50_UD_Q4_K_XL"
    assert m_qwen4["quant_tier_bits"] == 4.9
    assert m_qwen4["fit_regime_hint"] == "explicit_16gb"

    m_lfm = parse_model_quant_meta("lfm2-5-1-2b-thinking-q6-k", gpu_settings)
    assert m_lfm["model_family"] == "lfm_dense"
    assert m_lfm["arch_class"] == "dense"
    assert m_lfm["quant_recipe"] == "Q6_K"
    assert m_lfm["quant_tier_bits"] == 6.56
    assert m_lfm["fit_regime_hint"] == "sub_8gb_fit"

    m_lfm_moe = parse_model_quant_meta("lfm2moe-8b-a1b-q4_k_m", gpu_settings)
    assert m_lfm_moe["model_family"] == "lfm_moe"
    assert m_lfm_moe["arch_class"] == "moe"
    assert parse_model_quant_meta("lfm2-8b-a1b-q4_k_m", gpu_settings)["arch_class"] == "moe"

    m_remote = parse_model_quant_meta("gemini-helium-low", {})
    assert m_remote["quant_recipe"] is None
    assert m_remote["quant_tier_bits"] is None
    assert m_remote["fit_regime_hint"] == "remote_or_unspecified"

    # Legacy CLI harness receipts with synthetic local defaults still classify as remote_or_unspecified.
    legacy_cli_settings = {"ctx_size": 16384, "n_gpu_layers": 99}
    assert (
        parse_model_quant_meta("gpt-6-luna", legacy_cli_settings, runtime_id="codex_cli")["fit_regime_hint"]
        == "remote_or_unspecified"
    )
    assert (
        parse_model_quant_meta("gemini-helium-low", legacy_cli_settings, runtime_id="agy_cli")["fit_regime_hint"]
        == "remote_or_unspecified"
    )

    assert parse_model_quant_meta("gpt-6-luna", None)["fit_regime_hint"] == "remote_or_unspecified"
    assert gpu_settings == snap


def test_idempotent_legacy_migration_and_explorer_fallback(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(str(db_path)) as con:
        con.execute(
            """
            CREATE TABLE indexed_runs (
                run_id TEXT PRIMARY KEY,
                run_dir TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                model_id TEXT NOT NULL,
                runtime_id TEXT NOT NULL,
                hardware_signature TEXT NOT NULL,
                role_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                settings_hash TEXT NOT NULL,
                settings_json TEXT NOT NULL,
                verdict TEXT NOT NULL,
                promotion_eligible INTEGER NOT NULL DEFAULT 0,
                first_pass_accuracy REAL,
                avg_decode_tps REAL,
                tps_cv_pct REAL,
                dossier_sha256 TEXT NOT NULL,
                samples_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        con.execute(
            """
            INSERT INTO indexed_runs VALUES (
                'legacy-1', '/tmp/legacy-1', '2026-12-01T00:00:00+00:00',
                'qwen3-8-27b-mtp-swift2-5-rco-igsq3-xxs', 'llama_server', 'hw-a',
                'router_triage', 'strict', 'sh-1', '{"ctx_size": 16384}',
                'VERIFIED', 1, 0.9, 40.0, 2.0, 'dos-1', '[]'
            )
            """
        )

    store = IndexStore(db_path)
    # Re-opening must be idempotent.
    IndexStore(db_path)
    with sqlite3.connect(str(db_path)) as con:
        cols = {r[1] for r in con.execute("PRAGMA table_info(indexed_runs)").fetchall()}
    for expected_col in (
        "model_family",
        "arch_class",
        "quant_recipe",
        "quant_tier_bits",
        "fit_regime_hint",
        "timeout_rate",
        "max_tool_retries",
        "memory_slices_json",
        "integrity_flags_json",
    ):
        assert expected_col in cols

    listed = store.list_runs()
    assert len(listed) == 1
    assert listed[0]["memory_slices"] == []
    assert listed[0]["integrity_flags"] == []

    # Explorer payload falls back to parse_model_quant_meta on legacy rows lacking columns.
    payload = build_explorer_payload(store)
    run_item = payload["runs"][0]
    assert run_item["model_family"] == "qwen3_dense"
    assert run_item["quant_recipe"] == "RCO_IGSQ3_XXS"
    assert run_item["fit_regime_hint"] == "16gb_fit"
    # No sibling runs/ directory in tmp_path: must NOT accidentally ingest repo runs/.
    assert payload["class_priors"]["empirical"]["runs_dir_scanned"] is False
    assert payload["class_priors"]["empirical"]["calibrations"] == []
    assert payload["class_priors"]["empirical"]["ablations"] == []


def test_load_class_priors_rollup_epistemic_separation_and_resilience(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    (runs_dir / "calibration_v2_sample.json").write_text(
        json.dumps(
            {
                "schema_version": "osiris-calibration/v1",
                "generated_at": "2026-12-27T00:00:00+00:00",
                "total_runs_scanned": 4,
                "total_probes": 10,
                "status_counts": {"discriminating": 3, "saturated": 7},
                "probes": [{"key": "heavy_probe_should_be_omitted"}],
            }
        ),
        encoding="utf-8",
    )
    (runs_dir / "ablation_sample.json").write_text(
        json.dumps(
            {
                "schema_version": "osiris-ablation/v1",
                "model_id": "demo-8b-q4_k_m",
                "role_id": "mcp_agent",
                "repetitions": 3,
                "ok": True,
                "conditions": [{"label": "bare", "run_id": "r1", "ok": True, "verdict": "VERIFIED", "eval_context": {}}],
                "comparisons": [
                    {
                        "baseline_label": "bare",
                        "candidate_label": "hooked",
                        "first_pass_delta": 0.25,
                        "recovered_delta": 0.1,
                        "fixed": ["p1#r1"],
                        "regressed": [],
                        "per_probe": [{"key": "p1#r1", "flip": "fixed"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (runs_dir / "ablation_corrupt.json").write_text("{not-json", encoding="utf-8")

    rollup = load_class_priors_rollup(runs_dir=runs_dir)
    assert rollup["theoretical_prior"]["epistemic_tag"] == "theoretical_prior"
    assert rollup["theoretical_prior"]["available"] is True
    assert rollup["theoretical_prior"]["precedence_rule"]
    assert rollup["empirical"]["epistemic_tag"] == "empirical_receipt"
    assert len(rollup["empirical"]["calibrations"]) == 1
    assert "probes" not in rollup["empirical"]["calibrations"][0]
    assert len(rollup["empirical"]["ablations"]) == 1
    comp = rollup["empirical"]["ablations"][0]["comparisons"][0]
    assert "per_probe" not in comp
    assert comp["per_probe_count"] == 1
    assert any("ablation_corrupt.json" in w for w in rollup["empirical"]["warnings"])

    missing = load_class_priors_rollup(runs_dir=tmp_path / "nope", priors_path=tmp_path / "missing.yaml")
    assert missing["theoretical_prior"]["epistemic_tag"] == "theoretical_prior"
    assert missing["theoretical_prior"]["available"] is False
    assert "error" in missing["theoretical_prior"]
    assert missing["empirical"]["calibrations"] == []
    assert missing["empirical"]["ablations"] == []


def test_rebuild_explorer_derived_views_and_cli_report(tmp_path: Path, capsys: Any) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "osiris.sqlite3"

    # 1. Eligible VERIFIED Q6_K reference (with heuristic warning only — stays eligible!).
    _write_bundle(
        runs_dir,
        "r-q6-bare",
        model_id="qwen3-8b-q6_k",
        first_pass_accuracy=1.0,
        recovered_accuracy=1.0,
        recorded_at="2026-12-27T01:00:00+00:00",
        warnings=["high cross-probe tps variance (advisory)"],
        pack_ids=["core_json_v1", "long_context_8k_v2"],
        samples=[
            {
                "phase": "warm",
                "pack_id": "core_json_v1",
                "probe_id": "p1",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": True, "recovered_ok": True, "detail": "ok"},
                "normalized_result": {"prompt_tokens": 100, "completion_tokens": 50, "total_ms": 2000.0, "decode_tps": 50.0},
                "metadata": {"thinking_tokens": 200, "tps_basis": "reported"},
            },
            {
                "phase": "warm",
                "pack_id": "long_context_8k_v2",
                "probe_id": "lc1",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": True, "recovered_ok": True, "detail": "ok"},
                "normalized_result": {"prompt_tokens": 2000, "completion_tokens": 40, "total_ms": 2000.0, "decode_tps": 40.0},
                "metadata": {"thinking_tokens": 200, "tps_basis": "reported", "memory_slice": "retrieval"},
            },
        ],
    )
    # 2. Lower-quant bare_model run with timeout + tool retry + conflict_overwrite + selective_forgetting.
    _write_bundle(
        runs_dir,
        "r-q4-bare",
        model_id="qwen3-8b-q4_k_m",
        first_pass_accuracy=0.5,
        recovered_accuracy=0.75,
        verdict="FAILED",
        promotion_eligible=False,
        recorded_at="2026-12-27T02:00:00+00:00",
        pack_ids=["core_json_v1", "long_context_8k_v2"],
        samples=[
            {
                "phase": "warm",
                "pack_id": "core_json_v1",
                "probe_id": "p1",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": False, "recovered_ok": True, "detail": "request timeout"},
                "normalized_result": {"prompt_tokens": 100, "completion_tokens": 20, "total_ms": 5000.0, "decode_tps": 30.0},
                "metadata": {"timed_out": True, "tool_retries": 3, "tags": ["conflict_overwrite"]},
            },
            {
                "phase": "warm",
                "pack_id": "long_context_8k_v2",
                "probe_id": "lc1",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": True, "recovered_ok": True, "detail": "ok"},
                "normalized_result": {"prompt_tokens": 1000, "completion_tokens": 20, "total_ms": 1000.0, "decode_tps": 30.0},
                "metadata": {"tool_loop_turns": 2, "interventions": {"injected_errors": 1}, "tags": ["selective_forgetting"]},
            },
        ],
    )
    # 3. Hooked run on same model/hw/role as r-q6-bare, different packs (pack_set_matched=False).
    _write_bundle(
        runs_dir,
        "r-q6-hooked",
        model_id="qwen3-8b-q6_k",
        eval_layer="hooked_runtime",
        harness_id="hook_bridge",
        verdict="VERIFIED",
        promotion_eligible=False,
        first_pass_accuracy=0.9,
        recovered_accuracy=1.0,
        recorded_at="2026-12-27T03:00:00+00:00",
        pack_ids=["other_pack_v1"],
        samples=[
            {
                "phase": "warm",
                "pack_id": "other_pack_v1",
                "probe_id": "x1",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": True, "recovered_ok": True, "detail": "ok"},
                "normalized_result": {"prompt_tokens": 50, "completion_tokens": 20, "total_ms": 500.0, "decode_tps": 40.0},
                "metadata": {"tps_basis": "reported"},
            }
        ],
    )
    # 4. VERIFIED + promotion_eligible=True run that carries a deterministic tamper/anti-cheat flag.
    _write_bundle(
        runs_dir,
        "r-tampered",
        model_id="qwen3-8b-q4_k_m",
        verdict="VERIFIED",
        promotion_eligible=True,
        first_pass_accuracy=1.0,
        recovered_accuracy=1.0,
        recorded_at="2026-12-27T04:00:00+00:00",
        reasons=["anti_cheat rubric_hash_mismatch detected"],
    )

    store = IndexStore(db_path)
    assert store.rebuild_from_runs_dir(runs_dir) == 4
    # Rebuilding a second time is deterministic.
    assert store.rebuild_from_runs_dir(runs_dir) == 4

    matched = store.match_role("router_triage", hardware_signature="mock-gpu-16gb", eval_layer="bare_model")
    assert matched["best"]["run_id"] in {"r-q6-bare", "r-tampered"}
    # Deserialization works in match_role too.
    for m in matched["matches"]:
        assert isinstance(m["memory_slices"], list)
        assert isinstance(m["integrity_flags"], list)

    payload = build_explorer_payload(store, runs_dir=runs_dir)
    # Verdict & integrity gate keeps tampered run OUT of verified_eligible while keeping warning-only run IN.
    gate = payload["verdict_integrity_gate"]
    assert gate["default_view"] == "verified_eligible"
    assert gate["verified_eligible"]["run_ids"] == ["r-q6-bare"]
    assert set(gate["verified_not_eligible"]["run_ids"]) == {"r-q6-hooked", "r-tampered"}
    assert gate["integrity_flagged"]["run_ids"] == ["r-tampered"]
    assert gate["failed"]["run_ids"] == ["r-q4-bare"]

    by_id = {r["run_id"]: r for r in payload["runs"]}
    assert by_id["r-q6-bare"]["has_integrity_flag"] is False
    assert len(by_id["r-q6-bare"]["warnings"]) == 1
    assert by_id["r-q6-bare"]["wall_ms_per_thinking_token"] == 10.0
    assert by_id["r-tampered"]["has_integrity_flag"] is True
    assert by_id["r-tampered"]["warnings"] == []

    # Quant retention matrix selects r-q6-bare (promotion_eligible + highest quant_tier_bits=6.56).
    cell = payload["quant_retention_matrix"][0]
    assert cell["has_verified_reference"] is True
    assert cell["reference_run_id"] == "r-q6-bare"
    q4_entry = next(e for e in cell["entries"] if e["run_id"] == "r-q4-bare")
    assert q4_entry["fpa_delta_vs_ref"] == -0.5
    assert q4_entry["harness_lift"] == 0.25

    # Harness vs quant split separates layer deltas from same-layer quant deltas.
    split = payload["harness_vs_quant_split"]
    h_delta = next(d for d in split["harness_deltas"] if d["candidate_run_id"] == "r-q6-hooked")
    assert h_delta["pack_set_matched"] is False
    q_delta = next(
        d
        for d in split["quant_deltas"]
        if d["baseline_run_id"] == "r-q6-bare" and d["candidate_run_id"] == "r-q4-bare"
    )
    assert q_delta["pack_set_matched"] is True
    assert q_delta["fpa_delta"] == -0.5
    assert set(split["eval_layer_summary"].keys()) == {"bare_model", "hooked_runtime"}

    # Pathology rollup aggregates timeouts, retries, and all 3 canonical memory slices.
    path = payload["pathology_rollup"]
    assert path["runs_with_timeouts"] == 1
    assert path["avg_timeout_rate"] == 0.125
    assert path["max_tool_retries"] == 3
    assert path["memory_slices"]["retrieval"]["run_count"] == 2
    assert path["memory_slices"]["conflict_overwrite"]["run_ids"] == ["r-q4-bare"]
    assert path["memory_slices"]["selective_forgetting"]["run_ids"] == ["r-q4-bare"]

    # CLI `osiris report --runs-dir` passes through and HTML preserves controls + adds tabs.
    html_out = tmp_path / "explorer.html"
    rc = cli_main(["report", "--index-db", str(db_path), "--runs-dir", str(runs_dir), "--output", str(html_out)])
    assert rc == 0
    capsys.readouterr()
    html = html_out.read_text(encoding="utf-8")
    for required_id in (
        "hwFilter",
        "layerFilter",
        "surfaceFilter",
        "roleFilter",
        "verdictFilter",
        "q",
        "chart",
        "tableWrap",
        "verdictLegend",
        "rolesRef",
        "packsRef",
    ):
        assert f'id="{required_id}"' in html
    for label in (
        "Verdict &amp; Integrity Gate",
        "Quant Retention Matrix",
        "Harness vs. Quant Split",
        "Class Priors &amp; Pathology",
        "All Runs &amp; Scatter",
        "theoretical_prior",
        "empirical_receipt",
    ):
        assert label in html

    # Also ensure render_explorer_html works directly with default args.
    rendered = render_explorer_html(index_db_path=db_path, output_path=tmp_path / "explorer2.html", runs_dir=runs_dir)
    assert rendered.is_file()
