"""Empirical probe calibration, Wilson 95% CI, and apples-to-apples run grouping."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from osiris_bench.constants import canonical_sha256, utc_now


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Compute 95% Wilson score confidence interval for binomial proportion k/n."""
    if total <= 0:
        return None
    k = max(0, min(successes, total))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def compute_pack_set_hash(probe_keys: list[str] | set[str]) -> str:
    """Return short 16-hex SHA-256 fingerprint over the exact sorted set of pack/probe IDs."""
    items = sorted({str(k).strip() for k in probe_keys if str(k).strip()})
    return canonical_sha256(items)[:16]


def _extract_thinking_tokens(sample: dict[str, Any]) -> int | None:
    md = sample.get("metadata") or {}
    for key in ("thinking_tokens", "reasoning_output_tokens", "reasoning_tokens"):
        val = md.get(key)
        if isinstance(val, (int, float)):
            return int(val)
    return None


def calibrate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute empirical discrimination status and effort signals for every measured probe.

    A probe is classified strictly from observed receipts:
    - ``uncalibrated``: fewer than 2 distinct target configurations (model+runtime) measured
    - ``saturated``: 100% pass rate across >=2 distinct targets
    - ``degenerate``: 0% pass rate across >=2 distinct targets
    - ``discriminating``: mixed pass/fail across targets (0 < pass_rate < 1)
    """
    per_probe: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "pack_id": "",
            "probe_id": "",
            "pass_count": 0,
            "fail_count": 0,
            "targets": {},
            "thinking_tokens": [],
            "completion_tokens": [],
            "total_ms": [],
            "fail_details": defaultdict(int),
        }
    )

    for run in runs:
        target_label = f"{run.get('model_id') or 'unknown'}@{run.get('runtime_id') or 'unknown'}#{run.get('run_id') or ''}"
        # Collapse repeats of the same model+runtime+settings into one distinct target bucket.
        cfg_bucket = f"{run.get('model_id') or 'unknown'}|{run.get('runtime_id') or 'unknown'}|{run.get('settings_hash') or ''}"
        for s in run.get("samples") or []:
            if s.get("phase") == "warmup":
                continue
            sr = s.get("scorer_receipt") or {}
            ok = sr.get("first_pass_ok")
            if not isinstance(ok, bool):
                continue
            pack_id = str(s.get("pack_id") or "")
            probe_id = str(s.get("probe_id") or "")
            key = f"{pack_id}/{probe_id}" if pack_id else probe_id
            rec = per_probe[key]
            rec["pack_id"] = pack_id
            rec["probe_id"] = probe_id
            if ok:
                rec["pass_count"] += 1
            else:
                rec["fail_count"] += 1
                rec["fail_details"][str(sr.get("detail") or "fail")[:60]] += 1
            rec["targets"].setdefault(cfg_bucket, []).append(ok)
            nr = s.get("normalized_result") or {}
            tt = _extract_thinking_tokens(s)
            if tt is not None:
                rec["thinking_tokens"].append(tt)
            if isinstance(nr.get("completion_tokens"), (int, float)):
                rec["completion_tokens"].append(int(nr["completion_tokens"]))
            if isinstance(nr.get("total_ms"), (int, float)):
                rec["total_ms"].append(float(nr["total_ms"]))
            _ = target_label

    # Compute global median thinking tokens for relative effort ratio.
    all_think = [t for rec in per_probe.values() for t in rec["thinking_tokens"]]
    median_think = sorted(all_think)[len(all_think) // 2] if all_think else 0

    probes_out: list[dict[str, Any]] = []
    counts_by_status: dict[str, int] = defaultdict(int)
    for key, rec in sorted(per_probe.items()):
        total = rec["pass_count"] + rec["fail_count"]
        pass_rate = round(rec["pass_count"] / total, 4) if total else None
        ci = wilson_ci_95(rec["pass_count"], total)
        target_rates = [sum(vals) / len(vals) for vals in rec["targets"].values() if vals]
        distinct_targets = len(target_rates)

        if distinct_targets < 2:
            status = "uncalibrated"
        elif pass_rate == 1.0:
            status = "saturated"
        elif pass_rate == 0.0:
            status = "degenerate"
        else:
            status = "discriminating"

        counts_by_status[status] += 1
        spread = round(max(target_rates) - min(target_rates), 4) if len(target_rates) >= 2 else None
        avg_think = (
            round(sum(rec["thinking_tokens"]) / len(rec["thinking_tokens"]), 1)
            if rec["thinking_tokens"]
            else None
        )
        avg_comp = (
            round(sum(rec["completion_tokens"]) / len(rec["completion_tokens"]), 1)
            if rec["completion_tokens"]
            else None
        )
        avg_ms = round(sum(rec["total_ms"]) / len(rec["total_ms"]), 1) if rec["total_ms"] else None
        effort_ratio = (
            round(avg_think / median_think, 2)
            if (avg_think is not None and median_think > 0)
            else None
        )
        probes_out.append(
            {
                "key": key,
                "pack_id": rec["pack_id"],
                "probe_id": rec["probe_id"],
                "calibration_status": status,
                "distinct_targets": distinct_targets,
                "samples": total,
                "pass_count": rec["pass_count"],
                "fail_count": rec["fail_count"],
                "pass_rate": pass_rate,
                "wilson_ci_95": list(ci) if ci else None,
                "target_spread": spread,
                "avg_thinking_tokens": avg_think,
                "effort_ratio_vs_median": effort_ratio,
                "avg_completion_tokens": avg_comp,
                "avg_total_ms": avg_ms,
                "top_fail_details": dict(sorted(rec["fail_details"].items(), key=lambda x: -x[1])[:3]),
            }
        )

    # Sort discriminating probes first, then by pass_rate ascending (hardest first).
    status_order = {"discriminating": 0, "degenerate": 1, "saturated": 2, "uncalibrated": 3}
    probes_out.sort(key=lambda p: (status_order.get(p["calibration_status"], 9), p["pass_rate"] if p["pass_rate"] is not None else 2.0, p["key"]))

    return {
        "schema_version": "osiris-calibration/v1",
        "generated_at": utc_now(),
        "total_runs_scanned": len(runs),
        "total_probes": len(probes_out),
        "status_counts": dict(sorted(counts_by_status.items())),
        "median_thinking_tokens": median_think if all_think else None,
        "probes": probes_out,
    }
