"""Zero-dependency interactive HTML explorer builder over osiris.sqlite3 / runs/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.constants import utc_now
from osiris_bench.packs.registry import list_probe_packs, load_roles
from osiris_bench.store.index import DEFAULT_INDEX_DB, IndexStore

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "explorer.html"
DEFAULT_HTML_OUT = Path("osiris-report.html")

VERDICT_LEGEND: dict[str, str] = {
    "VERIFIED": "Telemetry, grading, repetition stability, and applied-config conformance all passed. Promotion-eligible.",
    "OBSERVED_UNVERIFIED_RUNTIME": "Explicit --mode remote run against an opaque API or CLI harness. Recorded honestly without claiming local flag conformance.",
    "APPLIED_UNVERIFIED": "Probes passed, but runtime metadata could not independently verify requested server settings. Not promotion-eligible.",
    "FAILED": "Telemetry invalid, grading below SLA, config mismatch, repetition instability, or teardown settle failed.",
}


def build_explorer_payload(index_store: IndexStore) -> dict[str, Any]:
    """Assemble normalized explorer JSON payload dynamically grouped by hardware signature."""
    runs = index_store.list_runs()
    hw_groups: dict[str, list[dict[str, Any]]] = {}
    summary = {
        "total_runs": len(runs),
        "verified_runs": sum(1 for r in runs if r["verdict"] == "VERIFIED"),
        "observed_remote_runs": sum(1 for r in runs if r["verdict"] == "OBSERVED_UNVERIFIED_RUNTIME"),
        "unverified_runs": sum(1 for r in runs if r["verdict"] == "APPLIED_UNVERIFIED"),
        "failed_runs": sum(1 for r in runs if r["verdict"] == "FAILED"),
    }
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
            }
            for s in warm_samples
        ]
        item = {
            "run_id": r["run_id"],
            "recorded_at": r["recorded_at"],
            "model_id": r["model_id"],
            "runtime_id": r["runtime_id"],
            "hardware_signature": r["hardware_signature"],
            "role_id": r["role_id"],
            "mode": r["mode"],
            "eval_layer": r.get("eval_layer") or "unspecified",
            "tool_surface": r.get("tool_surface") or "unspecified",
            "tool_protocol": r.get("tool_protocol") or "unspecified",
            "harness_id": r.get("harness_id") or "unspecified",
            "layer_preset": r.get("layer_preset"),
            "harness_lift": r.get("harness_lift"),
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
            "probe_count": r.get("probe_count") or len({(p["pack_id"], p["probe_id"]) for p in probe_results if p["probe_id"]}),
            "sample_count": len(warm_samples),
            "cost_usd": r.get("cost_usd"),
            "total_ms": r.get("total_ms"),
            "prompt_tokens": r.get("prompt_tokens"),
            "completion_tokens": r.get("completion_tokens"),
            "warnings": r.get("warnings") or [],
            "probe_results": probe_results,
        }
        compact_runs.append(item)
        hw_groups.setdefault(r["hardware_signature"], []).append(item)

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
        "runs": compact_runs,
    }


def render_explorer_html(
    *,
    index_db_path: Path | str = DEFAULT_INDEX_DB,
    output_path: Path | str = DEFAULT_HTML_OUT,
) -> Path:
    """Render standalone single-file HTML report ready for local viewing or GitHub Pages."""
    store = IndexStore(index_db_path)
    payload = build_explorer_payload(store)
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    # Escape </script> safely inside embedded JSON.
    safe_json = json.dumps(payload, indent=2).replace("</", "<\\/")
    html = template.replace("__OSIRIS_DATA__", safe_json)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out.resolve()
