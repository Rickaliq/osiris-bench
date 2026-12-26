"""Offline integrity verifier for Osiris Bench receipt bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.constants import (
    SCHEMA_CAMPAIGN,
    SCHEMA_POSTFLIGHT,
    SCHEMA_PREFLIGHT,
    canonical_sha256,
)


def verify_receipt_bundle(run_dir: Path | str) -> dict[str, Any]:
    """Validate receipt bundle schema versions, dossier SHA-256 chain, and verdict linkage."""
    rd = Path(run_dir)
    errors: list[str] = []
    required_files = ("preflight_dossier.json", "campaign.json", "postflight_verdict.json")
    for fname in required_files:
        if not (rd / fname).is_file():
            errors.append(f"Missing required receipt file: {fname}")
    if errors:
        return {"ok": False, "run_dir": str(rd), "errors": errors}

    try:
        dossier = json.loads((rd / "preflight_dossier.json").read_text(encoding="utf-8"))
        campaign = json.loads((rd / "campaign.json").read_text(encoding="utf-8"))
        verdict = json.loads((rd / "postflight_verdict.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"ok": False, "run_dir": str(rd), "errors": [f"Invalid JSON in receipt bundle: {exc}"]}

    if dossier.get("schema_version") != SCHEMA_PREFLIGHT:
        errors.append(f"Unexpected preflight schema_version: {dossier.get('schema_version')!r}")
    if campaign.get("schema_version") != SCHEMA_CAMPAIGN:
        errors.append(f"Unexpected campaign schema_version: {campaign.get('schema_version')!r}")
    if verdict.get("schema_version") != SCHEMA_POSTFLIGHT:
        errors.append(f"Unexpected postflight schema_version: {verdict.get('schema_version')!r}")

    recorded_sha = str(dossier.get("dossier_sha256") or "")
    dossier_without_sha = {k: v for k, v in dossier.items() if k != "dossier_sha256"}
    computed_sha = canonical_sha256(dossier_without_sha)
    if recorded_sha != computed_sha:
        errors.append(f"dossier_sha256 mismatch: recorded={recorded_sha[:12]} computed={computed_sha[:12]}")

    if str(campaign.get("dossier_sha256") or "") != recorded_sha:
        errors.append("campaign.json dossier_sha256 does not match preflight_dossier.json")
    if str(verdict.get("dossier_sha256") or "") != recorded_sha:
        errors.append("postflight_verdict.json dossier_sha256 does not match preflight_dossier.json")

    return {
        "ok": not errors,
        "run_dir": str(rd),
        "run_id": campaign.get("run_id") or rd.name,
        "verdict": verdict.get("verdict"),
        "promotion_eligible": verdict.get("promotion_eligible"),
        "first_pass_accuracy": verdict.get("first_pass_accuracy"),
        "dossier_sha256": recorded_sha,
        "errors": errors,
    }
