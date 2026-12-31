"""Zero-dependency interactive HTML explorer builder over osiris.sqlite3 / runs/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.constants import utc_now
from osiris_bench.packs.registry import list_probe_packs, load_roles
from osiris_bench.scoring.calibration import load_class_priors_rollup
from osiris_bench.store.index import (
    CANONICAL_MEMORY_SLICES,
    DEFAULT_INDEX_DB,
    IndexStore,
    parse_model_quant_meta,
)

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "explorer.html"
DEFAULT_HTML_OUT = Path("osiris-report.html")

VERDICT_LEGEND: dict[str, str] = {
    "VERIFIED": "Telemetry, grading, repetition stability, and applied-config conformance all passed. Promotion-eligible.",
    "OBSERVED_UNVERIFIED_RUNTIME": "Explicit --mode remote run against an opaque API or CLI harness. Recorded honestly without claiming local flag conformance.",
    "APPLIED_UNVERIFIED": "Probes passed, but runtime metadata could not independently verify requested server settings. Not promotion-eligible.",
    "FAILED": "Telemetry invalid, grading below SLA, config mismatch, repetition instability, or teardown settle failed.",
}


def _mean_opt(values: list[float | int | None], digits: int = 4) -> float | None:
    nums = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(nums) / len(nums), digits) if nums else None


def _is_verified_eligible(run: dict[str, Any]) -> bool:
    return (
        run.get("verdict") == "VERIFIED"
        and bool(run.get("promotion_eligible"))
        and not bool(run.get("has_integrity_flag"))
    )


def _build_quant_retention_matrix(compact_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in compact_runs:
        key = (
            str(r.get("model_family") or "default_dense"),
            str(r.get("role_id") or ""),
            str(r.get("hardware_signature") or ""),
        )
        groups.setdefault(key, []).append(r)

    def _ref_key(run: dict[str, Any]) -> tuple[int, float, float, str]:
        return (
            1 if run.get("promotion_eligible") else 0,
            float(run["quant_tier_bits"]) if run.get("quant_tier_bits") is not None else -1.0,
            float(run["first_pass_accuracy"]) if run.get("first_pass_accuracy") is not None else -1.0,
            str(run.get("recorded_at") or ""),
        )

    matrix: list[dict[str, Any]] = []
    for (fam, role_id, hw_sig), cell_runs in sorted(groups.items()):
        verified = [r for r in cell_runs if r.get("verdict") == "VERIFIED"]
        ref = max(verified, key=_ref_key) if verified else None
        ref_fpa = ref.get("first_pass_accuracy") if ref is not None else None
        sorted_entries = sorted(
            cell_runs,
            key=lambda r: (
                -(float(r["quant_tier_bits"]) if r.get("quant_tier_bits") is not None else -1.0),
                str(r.get("model_id") or ""),
                str(r.get("recorded_at") or ""),
            ),
        )
        entries: list[dict[str, Any]] = []
        for r in sorted_entries:
            fpa = r.get("first_pass_accuracy")
            delta = (
                round(float(fpa) - float(ref_fpa), 4)
                if (ref is not None and isinstance(fpa, (int, float)) and isinstance(ref_fpa, (int, float)))
                else None
            )
            entries.append(
                {
                    "run_id": r["run_id"],
                    "model_id": r["model_id"],
                    "arch_class": r.get("arch_class"),
                    "quant_recipe": r.get("quant_recipe"),
                    "quant_tier_bits": r.get("quant_tier_bits"),
                    "fit_regime_hint": r.get("fit_regime_hint"),
                    "eval_layer": r.get("eval_layer"),
                    "harness_id": r.get("harness_id"),
                    "verdict": r.get("verdict"),
                    "promotion_eligible": r.get("promotion_eligible"),
                    "has_integrity_flag": r.get("has_integrity_flag"),
                    "first_pass_accuracy": fpa,
                    "fpa_delta_vs_ref": delta,
                    "harness_lift": r.get("harness_lift"),
                    "wall_ms_per_thinking_token": r.get("wall_ms_per_thinking_token"),
                    "avg_decode_tps": r.get("avg_decode_tps"),
                    "tps_basis": r.get("tps_basis"),
                    "pack_set_hash": r.get("pack_set_hash"),
                    "recorded_at": r.get("recorded_at"),
                }
            )
        matrix.append(
            {
                "model_family": fam,
                "role_id": role_id,
                "hardware_signature": hw_sig,
                "has_verified_reference": ref is not None,
                "reference_run_id": ref["run_id"] if ref else None,
                "reference_model_id": ref["model_id"] if ref else None,
                "reference_quant_recipe": ref.get("quant_recipe") if ref else None,
                "reference_quant_tier_bits": ref.get("quant_tier_bits") if ref else None,
                "reference_fpa": ref_fpa,
                "entries": entries,
            }
        )
    return matrix


def _build_harness_vs_quant_split(compact_runs: list[dict[str, Any]]) -> dict[str, Any]:
    harness_buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    quant_buckets: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    layer_buckets: dict[str, list[dict[str, Any]]] = {}

    for r in compact_runs:
        el = str(r.get("eval_layer") or "unspecified")
        hid = str(r.get("harness_id") or "unspecified")
        harness_buckets.setdefault((r["model_id"], r["hardware_signature"], r["role_id"]), []).append(r)
        quant_buckets.setdefault(
            (str(r.get("model_family") or "default_dense"), r["role_id"], r["hardware_signature"], el, hid),
            [],
        ).append(r)
        layer_buckets.setdefault(el, []).append(r)

    harness_deltas: list[dict[str, Any]] = []
    for (model_id, hw_sig, role_id), bucket in sorted(harness_buckets.items()):
        ordered = sorted(
            bucket,
            key=lambda r: (
                0 if r.get("eval_layer") == "bare_model" else 1,
                str(r.get("eval_layer") or ""),
                str(r.get("harness_id") or ""),
                str(r.get("recorded_at") or ""),
                r["run_id"],
            ),
        )
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                a, b = ordered[i], ordered[j]
                if (a.get("eval_layer"), a.get("harness_id")) == (b.get("eval_layer"), b.get("harness_id")):
                    continue
                afpa, bfpa = a.get("first_pass_accuracy"), b.get("first_pass_accuracy")
                apsh, bpsh = a.get("pack_set_hash"), b.get("pack_set_hash")
                harness_deltas.append(
                    {
                        "model_id": model_id,
                        "model_family": a.get("model_family"),
                        "role_id": role_id,
                        "hardware_signature": hw_sig,
                        "baseline_run_id": a["run_id"],
                        "candidate_run_id": b["run_id"],
                        "baseline_eval_layer": a.get("eval_layer"),
                        "candidate_eval_layer": b.get("eval_layer"),
                        "baseline_harness_id": a.get("harness_id"),
                        "candidate_harness_id": b.get("harness_id"),
                        "baseline_fpa": afpa,
                        "candidate_fpa": bfpa,
                        "fpa_delta": round(float(bfpa) - float(afpa), 4)
                        if (isinstance(afpa, (int, float)) and isinstance(bfpa, (int, float)))
                        else None,
                        "baseline_harness_lift": a.get("harness_lift"),
                        "candidate_harness_lift": b.get("harness_lift"),
                        "pack_set_matched": bool(apsh and bpsh and apsh == bpsh),
                        "baseline_pack_set_hash": apsh,
                        "candidate_pack_set_hash": bpsh,
                        "baseline_verdict": a.get("verdict"),
                        "candidate_verdict": b.get("verdict"),
                    }
                )

    quant_deltas: list[dict[str, Any]] = []
    for (fam, role_id, hw_sig, el, hid), bucket in sorted(quant_buckets.items()):
        ordered = sorted(
            bucket,
            key=lambda r: (
                -(float(r["quant_tier_bits"]) if r.get("quant_tier_bits") is not None else -1.0),
                str(r.get("model_id") or ""),
                r["run_id"],
            ),
        )
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                a, b = ordered[i], ordered[j]
                if a["model_id"] == b["model_id"] and a.get("quant_recipe") == b.get("quant_recipe"):
                    continue
                afpa, bfpa = a.get("first_pass_accuracy"), b.get("first_pass_accuracy")
                apsh, bpsh = a.get("pack_set_hash"), b.get("pack_set_hash")
                quant_deltas.append(
                    {
                        "model_family": fam,
                        "role_id": role_id,
                        "hardware_signature": hw_sig,
                        "eval_layer": el,
                        "harness_id": hid,
                        "baseline_run_id": a["run_id"],
                        "candidate_run_id": b["run_id"],
                        "baseline_model_id": a["model_id"],
                        "candidate_model_id": b["model_id"],
                        "baseline_quant_recipe": a.get("quant_recipe"),
                        "candidate_quant_recipe": b.get("quant_recipe"),
                        "baseline_quant_tier_bits": a.get("quant_tier_bits"),
                        "candidate_quant_tier_bits": b.get("quant_tier_bits"),
                        "baseline_fpa": afpa,
                        "candidate_fpa": bfpa,
                        "fpa_delta": round(float(bfpa) - float(afpa), 4)
                        if (isinstance(afpa, (int, float)) and isinstance(bfpa, (int, float)))
                        else None,
                        "pack_set_matched": bool(apsh and bpsh and apsh == bpsh),
                        "baseline_pack_set_hash": apsh,
                        "candidate_pack_set_hash": bpsh,
                        "baseline_verdict": a.get("verdict"),
                        "candidate_verdict": b.get("verdict"),
                    }
                )

    eval_layer_summary = {
        el: {
            "run_count": len(lruns),
            "verified_count": sum(1 for r in lruns if r.get("verdict") == "VERIFIED"),
            "verified_eligible_count": sum(1 for r in lruns if _is_verified_eligible(r)),
            "failed_count": sum(1 for r in lruns if r.get("verdict") == "FAILED"),
            "avg_first_pass_accuracy": _mean_opt([r.get("first_pass_accuracy") for r in lruns]),
            "avg_harness_lift": _mean_opt([r.get("harness_lift") for r in lruns]),
            "avg_wall_ms_per_thinking_token": _mean_opt(
                [r.get("wall_ms_per_thinking_token") for r in lruns], digits=3
            ),
        }
        for el, lruns in sorted(layer_buckets.items())
    }
    return {
        "harness_deltas": harness_deltas,
        "quant_deltas": quant_deltas,
        "eval_layer_summary": eval_layer_summary,
    }


def _build_verdict_integrity_gate(compact_runs: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[str]] = {
        "verified_eligible": [],
        "verified_not_eligible": [],
        "observed_unverified": [],
        "applied_unverified": [],
        "failed": [],
        "integrity_flagged": [],
    }
    for r in compact_runs:
        rid = r["run_id"]
        verdict = r.get("verdict")
        flagged = bool(r.get("has_integrity_flag"))
        if flagged:
            buckets["integrity_flagged"].append(rid)
        if verdict == "VERIFIED":
            if bool(r.get("promotion_eligible")) and not flagged:
                buckets["verified_eligible"].append(rid)
            else:
                buckets["verified_not_eligible"].append(rid)
        elif verdict == "OBSERVED_UNVERIFIED_RUNTIME":
            buckets["observed_unverified"].append(rid)
        elif verdict == "APPLIED_UNVERIFIED":
            buckets["applied_unverified"].append(rid)
        elif verdict == "FAILED":
            buckets["failed"].append(rid)
    return {
        "default_view": "verified_eligible",
        "note": (
            "Default view shows strictly VERIFIED, promotion_eligible runs with zero deterministic "
            "integrity flags. Heuristic/advisory warnings remain separate from deterministic integrity flags."
        ),
        **{k: {"count": len(v), "run_ids": v} for k, v in buckets.items()},
    }


def _build_pathology_rollup(compact_runs: list[dict[str, Any]]) -> dict[str, Any]:
    retry_vals = [
        int(r["max_tool_retries"])
        for r in compact_runs
        if isinstance(r.get("max_tool_retries"), (int, float)) and not isinstance(r.get("max_tool_retries"), bool)
    ]
    mem_slices: dict[str, dict[str, Any]] = {}
    for sl in CANONICAL_MEMORY_SLICES:
        sl_runs = [r for r in compact_runs if sl in (r.get("memory_slices") or [])]
        mem_slices[sl] = {
            "run_count": len(sl_runs),
            "run_ids": [r["run_id"] for r in sl_runs],
            "verified_eligible_count": sum(1 for r in sl_runs if _is_verified_eligible(r)),
            "avg_first_pass_accuracy": _mean_opt([r.get("first_pass_accuracy") for r in sl_runs]),
        }
    return {
        "runs_with_timeouts": sum(
            1
            for r in compact_runs
            if isinstance(r.get("timeout_rate"), (int, float)) and not isinstance(r.get("timeout_rate"), bool) and r["timeout_rate"] > 0
        ),
        "avg_timeout_rate": _mean_opt([r.get("timeout_rate") for r in compact_runs]),
        "max_tool_retries": max(retry_vals) if retry_vals else None,
        "memory_slices": mem_slices,
    }


def build_explorer_payload(
    index_store: IndexStore,
    *,
    runs_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Assemble normalized explorer JSON payload dynamically grouped by hardware signature."""
    runs = index_store.list_runs()
    hw_groups: dict[str, list[dict[str, Any]]] = {}
    compact_runs: list[dict[str, Any]] = []
    for r in runs:
        warm_samples = [s for s in r.get("samples") or [] if s.get("phase") != "warmup"]
        probe_results = [
            {
                "pack_id": s.get("pack_id"),
                "probe_id": s.get("probe_id"),
                "repeat_index": s.get("repeat_index", 1),
                "first_pass_ok": (s.get("scorer_receipt") or {}).get("first_pass_ok"),
                "detail": (s.get("scorer_receipt") or {}).get("detail"),
                "prompt_tokens": (s.get("normalized_result") or {}).get("prompt_tokens"),
                "completion_tokens": (s.get("normalized_result") or {}).get("completion_tokens"),
                "decode_tps": (s.get("normalized_result") or {}).get("decode_tps"),
                "total_ms": (s.get("normalized_result") or {}).get("total_ms"),
                "cost_usd": (s.get("normalized_result") or {}).get("cost_usd"),
                "tps_basis": (s.get("metadata") or {}).get("tps_basis"),
                "disposition": (s.get("metadata") or {}).get("disposition"),
                "assistance_level": (s.get("metadata") or {}).get("assistance_level"),
                "item_receipt_count": len((s.get("scorer_receipt") or {}).get("item_receipts") or []),
            }
            for s in warm_samples
        ]
        needs_mq_fallback = (
            r.get("model_family") is None
            or r.get("arch_class") is None
            or r.get("fit_regime_hint") is None
        )
        mq = (
            parse_model_quant_meta(r["model_id"], r.get("settings"), runtime_id=r.get("runtime_id"))
            if needs_mq_fallback
            else {}
        )
        thinking_tokens = r.get("thinking_tokens")
        total_ms = r.get("total_ms")
        wall_ms_per_thinking_token = (
            round(float(total_ms) / float(thinking_tokens), 3)
            if (
                isinstance(thinking_tokens, (int, float))
                and not isinstance(thinking_tokens, bool)
                and thinking_tokens > 0
                and isinstance(total_ms, (int, float))
                and not isinstance(total_ms, bool)
            )
            else None
        )
        integrity_flags = list(r.get("integrity_flags") or [])
        item = {
            "run_id": r["run_id"],
            "recorded_at": r["recorded_at"],
            "model_id": r["model_id"],
            "model_family": r.get("model_family") if r.get("model_family") is not None else mq.get("model_family"),
            "arch_class": r.get("arch_class") if r.get("arch_class") is not None else mq.get("arch_class"),
            "quant_recipe": r.get("quant_recipe") if r.get("quant_recipe") is not None else mq.get("quant_recipe"),
            "quant_tier_bits": r.get("quant_tier_bits") if r.get("quant_tier_bits") is not None else mq.get("quant_tier_bits"),
            "fit_regime_hint": r.get("fit_regime_hint") if r.get("fit_regime_hint") is not None else mq.get("fit_regime_hint"),
            "runtime_id": r["runtime_id"],
            "hardware_signature": r["hardware_signature"],
            "role_id": r["role_id"],
            "mode": r["mode"],
            "eval_layer": r.get("eval_layer") or "unspecified",
            "tool_surface": r.get("tool_surface") or "unspecified",
            "tool_protocol": r.get("tool_protocol") or "unspecified",
            "harness_id": r.get("harness_id") or "unspecified",
            "harness_version": r.get("harness_version"),
            "harness_config_sha256": r.get("harness_config_sha256"),
            "layer_preset": r.get("layer_preset"),
            "harness_lift": r.get("harness_lift"),
            "nudge_policy": r.get("nudge_policy") or "none",
            "nudge_retries_max": int(r.get("nudge_retries_max") or 0),
            "nudge_feedback_level": r.get("nudge_feedback_level"),
            "nudge_feedback_schedule": r.get("nudge_feedback_schedule"),
            "nudge_step_summary": r.get("nudge_step_summary"),
            "pass_at_l0_count": r.get("pass_at_l0_count"),
            "first_pass_accuracy_l0": r.get("first_pass_accuracy_l0"),
            "nudge_flip_regression_count": int(r.get("nudge_flip_regression_count") or 0),
            "item_flip_regression_count": int(r.get("item_flip_regression_count") or 0),
            "disposition_counts": dict(r.get("disposition_counts") or {}),
            "calibration_counts": dict(r.get("calibration_counts") or {}),
            "assistance_level_counts": dict(r.get("assistance_level_counts") or {}),
            "assisted_pass_counts": dict(r.get("assisted_pass_counts") or {}),
            "item_disposition_counts": dict(r.get("item_disposition_counts") or {}),
            "item_calibration_counts": dict(r.get("item_calibration_counts") or {}),
            "resolved_accuracy": r.get("resolved_accuracy"),
            "nudge_lift": r.get("nudge_lift"),
            "tool_loop_recovered_count": r.get("tool_loop_recovered_count"),
            "tool_loop_lift": r.get("tool_loop_lift"),
            "avg_turns_to_pass": r.get("avg_turns_to_pass"),
            "mean_nudges": r.get("mean_nudges"),
            "nudge_triggered_count": r.get("nudge_triggered_count"),
            "nudge_recovered_count": r.get("nudge_recovered_count"),
            "nudge_skipped_count": r.get("nudge_skipped_count"),
            "nudge_tokens_total": r.get("nudge_tokens_total"),
            "nudge_ms_total": r.get("nudge_ms_total"),
            "nudge_cost_usd_total": r.get("nudge_cost_usd_total"),
            "resolved_sla_eligible": r.get("resolved_sla_eligible"),
            "recovery_active": r.get("recovery_active"),
            "out_of_envelope": r.get("out_of_envelope"),
            "setting_skew": r.get("setting_skew"),
            "turn1_fingerprint": r.get("turn1_fingerprint"),
            "ttc_ms_mean": r.get("ttc_ms_mean"),
            "ttc_ms_p50": r.get("ttc_ms_p50"),
            "ttc_ms_p90": r.get("ttc_ms_p90"),
            "tokens_per_solved_task": r.get("tokens_per_solved_task"),
            "mean_tokens_all_tasks": r.get("mean_tokens_all_tasks"),
            "nudge_tokens_per_recovered": r.get("nudge_tokens_per_recovered"),
            "settings_hash": r["settings_hash"],
            "settings": r["settings"],
            "verdict": r["verdict"],
            "promotion_eligible": r["promotion_eligible"],
            "first_pass_accuracy": r["first_pass_accuracy"],
            "recovered_accuracy": r.get("recovered_accuracy"),
            "avg_decode_tps": r["avg_decode_tps"],
            "tps_cv_pct": r["tps_cv_pct"],
            "cross_probe_tps_cv_pct": r.get("cross_probe_tps_cv_pct"),
            "tps_basis": r.get("tps_basis"),
            "tps_sla_enforced": r.get("tps_sla_enforced"),
            "pack_ids": r.get("pack_ids") or [],
            "pack_set_hash": r.get("pack_set_hash"),
            "probe_count": r.get("probe_count") or len({(p["pack_id"], p["probe_id"]) for p in probe_results if p["probe_id"]}),
            "sample_count": len(warm_samples),
            "cost_usd": r.get("cost_usd"),
            "total_ms": total_ms,
            "prompt_tokens": r.get("prompt_tokens"),
            "completion_tokens": r.get("completion_tokens"),
            "thinking_tokens": thinking_tokens,
            "wall_ms_per_thinking_token": wall_ms_per_thinking_token,
            "timeout_rate": r.get("timeout_rate"),
            "max_tool_retries": r.get("max_tool_retries"),
            "memory_slices": list(r.get("memory_slices") or []),
            "integrity_flags": integrity_flags,
            "has_integrity_flag": bool(integrity_flags),
            "warnings": list(r.get("warnings") or []),
            "probe_results": probe_results,
        }
        compact_runs.append(item)
        hw_groups.setdefault(r["hardware_signature"], []).append(item)

    verdict_integrity_gate = _build_verdict_integrity_gate(compact_runs)
    summary = {
        "total_runs": len(compact_runs),
        "verified_runs": sum(1 for r in compact_runs if r["verdict"] == "VERIFIED"),
        "verified_eligible_runs": verdict_integrity_gate["verified_eligible"]["count"],
        "observed_remote_runs": sum(1 for r in compact_runs if r["verdict"] == "OBSERVED_UNVERIFIED_RUNTIME"),
        "unverified_runs": sum(1 for r in compact_runs if r["verdict"] == "APPLIED_UNVERIFIED"),
        "failed_runs": sum(1 for r in compact_runs if r["verdict"] == "FAILED"),
        "integrity_flagged_runs": verdict_integrity_gate["integrity_flagged"]["count"],
    }

    resolved_runs_dir: Path | None = None
    if runs_dir is not None:
        resolved_runs_dir = Path(runs_dir)
    else:
        sibling = Path(index_store.db_path).resolve().parent / "runs"
        if sibling.is_dir():
            resolved_runs_dir = sibling

    roles_meta = {
        rid: {
            "label": str(raw.get("label") or rid),
            "description": str(raw.get("description") or ""),
            "probe_packs": list(raw.get("probe_packs") or []),
            "slas": dict(raw.get("slas") or {}),
        }
        for rid, raw in sorted(load_roles().items())
    }
    pack_meta = [
        {k: v for k, v in p.items() if k != "path"}
        for p in list_probe_packs()
    ]

    return {
        "schema_version": "osiris-explorer/v1",
        "generated_at": utc_now(),
        "summary": summary,
        "verdict_legend": VERDICT_LEGEND,
        "roles_meta": roles_meta,
        "pack_meta": pack_meta,
        "hardware_signatures": sorted(hw_groups.keys()),
        "eval_layers": sorted({r.get("eval_layer") or "unspecified" for r in compact_runs}),
        "tool_surfaces": sorted({r.get("tool_surface") or "unspecified" for r in compact_runs}),
        "roles": sorted({r["role_id"] for r in compact_runs}),
        "verdict_integrity_gate": verdict_integrity_gate,
        "quant_retention_matrix": _build_quant_retention_matrix(compact_runs),
        "harness_vs_quant_split": _build_harness_vs_quant_split(compact_runs),
        "class_priors": load_class_priors_rollup(runs_dir=resolved_runs_dir),
        "pathology_rollup": _build_pathology_rollup(compact_runs),
        "runs": compact_runs,
    }


def render_explorer_html(
    *,
    index_db_path: Path | str = DEFAULT_INDEX_DB,
    output_path: Path | str = DEFAULT_HTML_OUT,
    runs_dir: Path | str | None = None,
) -> Path:
    """Render standalone single-file HTML report ready for local viewing or GitHub Pages."""
    store = IndexStore(index_db_path)
    payload = build_explorer_payload(store, runs_dir=runs_dir)
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    # Escape </script> safely inside embedded JSON.
    safe_json = json.dumps(payload, indent=2).replace("</", "<\\/")
    html = template.replace("__OSIRIS_DATA__", safe_json)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out.resolve()
