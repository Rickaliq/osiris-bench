"""Immutable, hash-pinned benchmark receipt bundle writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.constants import (
    DROP_VALUE,
    SCHEMA_CAMPAIGN,
    SCHEMA_QUALITY_SAMPLE,
    canonical_sha256,
    safe_id,
    sanitize_public_value,
    utc_now,
)

SAFE_RUNTIME_OBS_KEYS = (
    "source",
    "config_sha256",
    "revision",
    "device",
    "backend",
    "engine",
    "version",
    "server_version",
    "build_info",
    "platform",
    "driver_version",
    "quantization",
    "harness_meta",
    "eval_layer",
    "tool_surface",
    "tool_protocol",
    "harness_id",
    "harness_version",
    "harness_config_sha256",
    "available_presets",
    "declared_fit",
    "state",
    "ready",
    "layer_preset",
    "layers_active",
    "harness_events",
)


def summarize_runtime_obs(runtime_obs: dict[str, Any] | None) -> dict[str, Any]:
    """Build a compact, secret-free runtime_obs summary for campaign receipts."""
    obs = runtime_obs if isinstance(runtime_obs, dict) else {}
    summary: dict[str, Any] = {"keys": sorted(obs.keys())}
    for key in SAFE_RUNTIME_OBS_KEYS:
        if key not in obs:
            continue
        raw_val = obs[key]
        if raw_val is None:
            continue
        if isinstance(raw_val, dict):
            cleaned = sanitize_public_value(raw_val, max_depth=3, max_items=64, max_str=512)
            if cleaned is not DROP_VALUE:
                summary[key] = cleaned
        elif isinstance(raw_val, (bool, int, float, str)):
            cleaned = sanitize_public_value(raw_val, max_depth=1, max_items=1, max_str=512)
            if cleaned is not DROP_VALUE:
                summary[key] = cleaned
        elif isinstance(raw_val, list):
            cleaned = sanitize_public_value(raw_val, max_depth=2, max_items=64, max_str=128)
            if cleaned is not DROP_VALUE:
                summary[key] = cleaned
    return summary


def write_receipt_bundle(
    *,
    run_dir: Path,
    run_id: str,
    dossier: dict[str, Any],
    probe_results: list[dict[str, Any]],
    postflight_verdict: dict[str, Any],
    runtime_obs: dict[str, Any] | None = None,
    eval_context_override: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Write preflight_dossier.json, campaign.json, postflight_verdict.json, and quality-samples/."""
    run_dir.mkdir(parents=True, exist_ok=True)
    quality_dir = run_dir / "quality-samples"
    quality_dir.mkdir(parents=True, exist_ok=True)

    target = dossier.get("target") or {}
    samples: list[dict[str, Any]] = []
    for idx, row in enumerate(probe_results, start=1):
        phase = str(row.get("phase") or "warm")
        probe_id = str(row.get("probe_id") or f"probe-{idx}")
        rep_idx = int(row.get("repeat_index") or 1)
        sample_id = "sample-" + canonical_sha256(
            {"run_id": run_id, "phase": phase, "probe_id": probe_id, "rep": rep_idx, "idx": idx}
        )[:16]
        sample = {
            "schema_version": SCHEMA_QUALITY_SAMPLE,
            "sample_id": sample_id,
            "run_id": run_id,
            "phase": phase,
            "pack_id": row.get("pack_id"),
            "probe_id": probe_id,
            "rubric_sha256": row.get("rubric_sha256"),
            "repeat_index": rep_idx,
            "outcome": (
                str((row.get("metadata") or {}).get("outcome"))
                if (row.get("metadata") or {}).get("outcome")
                else ("failed" if row.get("error") else "completed")
            ),
            "error": row.get("error"),
            "scorer_receipt": {
                "first_pass_ok": row.get("first_pass_ok"),
                "recovered_ok": row.get("recovered_ok"),
                "detail": row.get("detail"),
                "finish_reason": row.get("finish_reason"),
                "final_finish_reason": (row.get("metadata") or {}).get("final_finish_reason") or row.get("finish_reason"),
                **(
                    {"item_receipts": row["item_receipts"]}
                    if isinstance(row.get("item_receipts"), list) and row["item_receipts"]
                    else (
                        {"item_receipts": row["metadata"]["item_receipts"]}
                        if isinstance((row.get("metadata") or {}).get("item_receipts"), list)
                        and (row.get("metadata") or {})["item_receipts"]
                        else {}
                    )
                ),
            },
            "normalized_result": {
                "prompt_tokens": row.get("prompt_tokens"),
                "completion_tokens": row.get("completion_tokens"),
                "ttft_ms": row.get("ttft_ms"),
                "total_ms": row.get("total_ms"),
                "prefill_tps": row.get("prefill_tps"),
                "decode_tps": row.get("decode_tps"),
                "cost_usd": row.get("cost_usd"),
                "api_duration_ms": row.get("api_duration_ms"),
            },
            "metadata": row.get("metadata") or {},
        }
        samples.append(sample)
        sample_file_obj = (
            {**sample, "turn1_response": row["turn1_response"]}
            if isinstance(row.get("turn1_response"), dict)
            else sample
        )
        s_path = quality_dir / f"{safe_id(probe_id)}-r{rep_idx}-{idx}.json"
        s_path.write_text(json.dumps(sample_file_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    campaign = {
        "schema_version": SCHEMA_CAMPAIGN,
        "generated_at": utc_now(),
        "run_id": run_id,
        "dossier_sha256": dossier.get("dossier_sha256"),
        "target": target,
        "eval_context": dict(eval_context_override) if isinstance(eval_context_override, dict) else (target.get("eval_context") or {}),
        "mode": dossier.get("mode"),
        "role_id": (dossier.get("role_spec") or {}).get("role_id"),
        "probe_pack_ids": dossier.get("probe_pack_ids") or [],
        "runtime_obs_summary": summarize_runtime_obs(runtime_obs),
        "samples": samples,
    }

    dossier_path = run_dir / "preflight_dossier.json"
    campaign_path = run_dir / "campaign.json"
    verdict_path = run_dir / "postflight_verdict.json"

    dossier_path.write_text(json.dumps(dossier, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    campaign_path.write_text(json.dumps(campaign, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    from osiris_bench.gates.schema_check import validate_postflight_verdict

    verdict_errors = validate_postflight_verdict(postflight_verdict)
    if verdict_errors:
        raise ValueError(
            "Refusing to emit schema-invalid postflight_verdict.json: " + "; ".join(verdict_errors)
        )
    verdict_path.write_text(json.dumps(postflight_verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "run_dir": str(run_dir),
        "preflight_dossier": str(dossier_path),
        "campaign": str(campaign_path),
        "postflight_verdict": str(verdict_path),
        "quality_samples_dir": str(quality_dir),
    }
