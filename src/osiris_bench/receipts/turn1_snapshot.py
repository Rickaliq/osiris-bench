"""Freeze and fail-closed reload of Turn-1 responses from receipt bundles.

Turn-1 snapshots are stored per-sample inside ``quality-samples/*.json`` under
``turn1_response`` (keeping ``campaign.json`` and ``osiris.sqlite3`` lean) so
subsequent nudge-strategy ablations can branch deterministically off an exact
saved Turn-1 snapshot without re-running Turn 1 inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.adapters.base import InferenceResult
from osiris_bench.constants import SCHEMA_QUALITY_SAMPLE

_SNAPSHOT_META_KEYS = (
    "reasoning_content_chars",
    "thinking_tokens",
    "thinking_tokens_source",
    "reasoning_output_tokens",
    "reasoning_tokens",
    "usage_basis",
)


def build_turn1_response_snapshot(
    res: Any,
    *,
    first_ok: bool,
    first_detail: str,
    first_item_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Serialize a normalized Turn-1 InferenceResult and grading state for replay."""
    raw_meta = getattr(res, "metadata", None) or {}
    kept_meta = {k: raw_meta[k] for k in _SNAPSHOT_META_KEYS if k in raw_meta}
    snap: dict[str, Any] = {
        "content": str(getattr(res, "content", "") or ""),
        "tool_calls": list(getattr(res, "tool_calls", None) or []),
        "finish_reason": getattr(res, "finish_reason", None),
        "prompt_tokens": int(getattr(res, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(res, "completion_tokens", 0) or 0),
        "ttft_ms": getattr(res, "ttft_ms", None),
        "total_ms": float(getattr(res, "total_ms", 0.0) or 0.0),
        "prefill_tps": getattr(res, "prefill_tps", None),
        "decode_tps": getattr(res, "decode_tps", None),
        "cost_usd": getattr(res, "cost_usd", None),
        "api_duration_ms": getattr(res, "api_duration_ms", None),
        "first_ok": bool(first_ok),
        "first_detail": str(first_detail or ""),
        "first_item_receipts": list(first_item_receipts or []),
    }
    if kept_meta:
        snap["metadata"] = kept_meta
    return snap


def expected_rubrics_from_packs(packs: list[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Map ``(pack_id, probe_id) -> rubric_sha256`` across loaded probe packs."""
    out: dict[tuple[str, str], str] = {}
    for pack in packs:
        pid = str(pack.get("pack_id") or "")
        for probe in pack.get("probes") or []:
            out[(pid, str(probe.get("probe_id") or ""))] = str(probe.get("rubric_sha256") or "")
    return out


def load_turn1_cache_from_run_dir(
    run_dir: Path | str,
    *,
    expected_turn1_fingerprint: str | None = None,
    expected_pack_rubrics: dict[tuple[str, str], str] | None = None,
    require_fingerprint: bool = False,
) -> tuple[dict[tuple[str, str, int], dict[str, Any]], dict[str, Any]]:
    """Reload a fail-closed ``turn1_cache`` dict from ``<run_dir>/quality-samples/*.json``."""
    rd = Path(run_dir)
    qdir = rd / "quality-samples"
    if not qdir.is_dir():
        raise FileNotFoundError(f"Turn-1 snapshot directory not found: {qdir}")
    sample_files = sorted(qdir.glob("*.json"))
    if not sample_files:
        raise ValueError(f"No quality-sample JSON files found in {qdir}")

    cache: dict[tuple[str, str, int], dict[str, Any]] = {}
    fingerprints: set[str] = set()
    for sf in sample_files:
        sample = json.loads(sf.read_text(encoding="utf-8"))
        if sample.get("phase") == "warmup":
            continue
        if sample.get("schema_version") != SCHEMA_QUALITY_SAMPLE:
            raise ValueError(
                f"Unexpected schema_version {sample.get('schema_version')!r} in Turn-1 snapshot {sf.name}"
            )
        t1 = sample.get("turn1_response")
        if not isinstance(t1, dict):
            raise ValueError(
                f"Legacy sample {sf.name} lacks 'turn1_response'; cannot replay Turn 1 without re-running inference."
            )
        pack_id = str(sample.get("pack_id") or "")
        probe_id = str(sample.get("probe_id") or "")
        rep_idx = int(sample.get("repeat_index") or 1)
        if expected_pack_rubrics is not None:
            exp_rub = expected_pack_rubrics.get((pack_id, probe_id))
            got_rub = str(sample.get("rubric_sha256") or "")
            if exp_rub is not None and got_rub != exp_rub:
                raise ValueError(
                    f"Turn-1 snapshot rubric_sha256 mismatch for {pack_id}/{probe_id} in {sf.name}: "
                    f"snapshot={got_rub[:12]} expected={exp_rub[:12]}"
                )
        md = sample.get("metadata") or {}
        sample_fp = str(md.get("turn1_fingerprint") or "").strip()
        if sample_fp:
            fingerprints.add(sample_fp)
        if expected_turn1_fingerprint:
            if sample_fp and sample_fp != expected_turn1_fingerprint:
                raise ValueError(
                    f"Turn-1 snapshot fingerprint mismatch in {sf.name}: "
                    f"snapshot={sample_fp[:12]} expected={expected_turn1_fingerprint[:12]}"
                )
            if require_fingerprint and not sample_fp:
                raise ValueError(
                    f"Turn-1 snapshot {sf.name} is missing metadata.turn1_fingerprint (required)."
                )
        sr = sample.get("scorer_receipt") or {}
        err = sample.get("error")
        res = InferenceResult(
            content=str(t1.get("content") or ""),
            tool_calls=list(t1.get("tool_calls") or []),
            finish_reason=t1.get("finish_reason"),
            prompt_tokens=int(t1.get("prompt_tokens") or 0),
            completion_tokens=int(t1.get("completion_tokens") or 0),
            ttft_ms=t1.get("ttft_ms"),
            total_ms=float(t1.get("total_ms") or 0.0),
            prefill_tps=t1.get("prefill_tps"),
            decode_tps=t1.get("decode_tps"),
            error=err,
            cost_usd=t1.get("cost_usd"),
            api_duration_ms=t1.get("api_duration_ms"),
            metadata=dict(t1.get("metadata") or {}),
        )
        first_ok = bool(t1["first_ok"]) if "first_ok" in t1 else bool(sr.get("first_pass_ok"))
        first_detail = str(t1["first_detail"]) if "first_detail" in t1 else str(sr.get("detail") or "")
        first_items = list(
            t1["first_item_receipts"]
            if "first_item_receipts" in t1
            else (sr.get("item_receipts") or md.get("item_receipts") or [])
        )
        cache[(pack_id, probe_id, rep_idx)] = {
            "res": res,
            "first_error": err,
            "first_ok": first_ok,
            "first_detail": first_detail,
            "first_item_receipts": first_items,
        }

    if not cache:
        raise ValueError(f"No measured (non-warmup) Turn-1 samples found in {qdir}")
    meta = {
        "source_run_dir": str(rd),
        "sample_count": len(cache),
        "turn1_fingerprints": sorted(fingerprints),
    }
    return cache, meta
