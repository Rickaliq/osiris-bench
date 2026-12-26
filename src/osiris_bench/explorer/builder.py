"""Zero-dependency interactive HTML explorer builder over osiris.sqlite3 / runs/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.constants import utc_now
from osiris_bench.store.index import DEFAULT_INDEX_DB, IndexStore

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "explorer.html"
DEFAULT_HTML_OUT = Path("osiris-report.html")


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
        item = {
            "run_id": r["run_id"],
            "recorded_at": r["recorded_at"],
            "model_id": r["model_id"],
            "runtime_id": r["runtime_id"],
            "hardware_signature": r["hardware_signature"],
            "role_id": r["role_id"],
            "mode": r["mode"],
            "settings_hash": r["settings_hash"],
            "settings": r["settings"],
            "verdict": r["verdict"],
            "promotion_eligible": r["promotion_eligible"],
            "first_pass_accuracy": r["first_pass_accuracy"],
            "avg_decode_tps": r["avg_decode_tps"],
            "tps_cv_pct": r["tps_cv_pct"],
            "sample_count": len([s for s in r.get("samples") or [] if s.get("phase") != "warmup"]),
        }
        compact_runs.append(item)
        hw_groups.setdefault(r["hardware_signature"], []).append(item)

    return {
        "schema_version": "osiris-explorer/v1",
        "generated_at": utc_now(),
        "summary": summary,
        "hardware_signatures": sorted(hw_groups.keys()),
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
