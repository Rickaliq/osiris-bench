"""Empirical probe calibration, Wilson 95% CI, and apples-to-apples run grouping."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from osiris_bench.constants import canonical_sha256, utc_now


def _load_pack_tiers() -> dict[str, str]:
    """Load pack_id -> target_tier mapping from the pack registry if available."""
    try:
        from osiris_bench.packs.registry import list_probe_packs

        return {
            str(p["pack_id"]): str(p.get("target_tier") or "unknown")
            for p in list_probe_packs()
            if p.get("pack_id")
        }
    except Exception:
        return {}


def _median(values: list[int]) -> int | float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    avg = (ordered[mid - 1] + ordered[mid]) / 2.0
    return int(avg) if avg.is_integer() else round(avg, 1)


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
    """Extract non-negative reported thinking token count, preserving explicit 0 vs missing None."""
    md = sample.get("metadata") or {}
    for key in ("thinking_tokens", "reasoning_output_tokens", "reasoning_tokens"):
        val = md.get(key)
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
            return int(val)
    return None


def calibrate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute empirical discrimination status and effort signals for every measured probe.

    A probe is classified strictly from observed receipts:
    - ``uncalibrated``: fewer than 2 distinct target configurations (model+runtime) measured
    - ``saturated``: 100% pass rate across >=2 distinct targets
    - ``degenerate``: 0% pass rate across >=2 distinct targets
    - ``discriminating``: mixed pass/fail across targets (0 < pass_rate < 1)

    Thinking tokens preserve explicit ``0`` vs missing ``None``:
    - ``median_thinking_tokens`` is computed strictly over reported non-None values.
    - ``avg_thinking_tokens`` excludes missing (``None``) samples.
    - ``effort_ratio_vs_median`` uses ``median_thinking_tokens`` when > 0, falling back to
      ``median_thinking_tokens_positive`` (reported values > 0) when the overall median is 0.
    """
    pack_tiers = _load_pack_tiers()
    per_probe: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "pack_id": "",
            "probe_id": "",
            "pass_count": 0,
            "fail_count": 0,
            "targets": {},
            "thinking_tokens": [],
            "thinking_tokens_missing": 0,
            "completion_tokens": [],
            "total_ms": [],
            "fail_details": defaultdict(int),
        }
    )

    for run in runs:
        # Collapse repeats of the same model+runtime+settings+eval-layer+surface+protocol+harness+version+nudge into one bucket.
        cfg_bucket = "|".join(
            [
                str(run.get("model_id") or "unknown"),
                str(run.get("runtime_id") or "unknown"),
                str(run.get("settings_hash") or ""),
                str(run.get("eval_layer") or "unspecified"),
                str(run.get("tool_surface") or "unspecified"),
                str(run.get("tool_protocol") or "unspecified"),
                str(run.get("harness_id") or "unspecified"),
                str(run.get("harness_version") or "unversioned"),
                str(run.get("nudge_policy") or "none"),
                str(int(run.get("nudge_retries_max") or 0)),
            ]
        )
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
            else:
                rec["thinking_tokens_missing"] += 1
            if isinstance(nr.get("completion_tokens"), (int, float)) and not isinstance(nr.get("completion_tokens"), bool):
                rec["completion_tokens"].append(int(nr["completion_tokens"]))
            if isinstance(nr.get("total_ms"), (int, float)) and not isinstance(nr.get("total_ms"), bool):
                rec["total_ms"].append(float(nr["total_ms"]))

    # Compute medians over reported non-None values and strictly positive values.
    all_think = [t for rec in per_probe.values() for t in rec["thinking_tokens"]]
    positive_think = [t for t in all_think if t > 0]
    zero_think_count = sum(1 for t in all_think if t == 0)
    missing_think_count = sum(rec["thinking_tokens_missing"] for rec in per_probe.values())
    median_think = _median(all_think)
    median_think_positive = _median(positive_think)
    effort_baseline = (
        median_think
        if (median_think is not None and median_think > 0)
        else median_think_positive
    )
    effort_baseline_kind = (
        "all_reported"
        if (median_think is not None and median_think > 0)
        else ("positive_only" if median_think_positive is not None else None)
    )

    probes_out: list[dict[str, Any]] = []
    counts_by_status: dict[str, int] = defaultdict(int)
    tier_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total_probes": 0, "status_counts": defaultdict(int), "samples": 0, "pass_count": 0, "fail_count": 0}
    )
    pack_acc: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "target_tier": "unknown",
            "total_probes": 0,
            "status_counts": defaultdict(int),
            "samples": 0,
            "pass_count": 0,
            "fail_count": 0,
        }
    )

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
        pack_id = rec["pack_id"] or "unknown"
        tier = pack_tiers.get(rec["pack_id"], "unknown")
        t_rec = tier_acc[tier]
        t_rec["total_probes"] += 1
        t_rec["status_counts"][status] += 1
        t_rec["samples"] += total
        t_rec["pass_count"] += rec["pass_count"]
        t_rec["fail_count"] += rec["fail_count"]

        p_rec = pack_acc[pack_id]
        p_rec["target_tier"] = tier
        p_rec["total_probes"] += 1
        p_rec["status_counts"][status] += 1
        p_rec["samples"] += total
        p_rec["pass_count"] += rec["pass_count"]
        p_rec["fail_count"] += rec["fail_count"]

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
            round(avg_think / effort_baseline, 2)
            if (avg_think is not None and effort_baseline is not None and effort_baseline > 0)
            else None
        )
        probes_out.append(
            {
                "key": key,
                "pack_id": rec["pack_id"],
                "probe_id": rec["probe_id"],
                "target_tier": tier,
                "calibration_status": status,
                "distinct_targets": distinct_targets,
                "samples": total,
                "pass_count": rec["pass_count"],
                "fail_count": rec["fail_count"],
                "pass_rate": pass_rate,
                "wilson_ci_95": list(ci) if ci else None,
                "target_spread": spread,
                "avg_thinking_tokens": avg_think,
                "thinking_tokens_reported": len(rec["thinking_tokens"]),
                "thinking_tokens_missing": rec["thinking_tokens_missing"],
                "effort_ratio_vs_median": effort_ratio,
                "avg_completion_tokens": avg_comp,
                "avg_total_ms": avg_ms,
                "top_fail_details": dict(sorted(rec["fail_details"].items(), key=lambda x: -x[1])[:3]),
            }
        )

    # Sort discriminating probes first, then by pass_rate ascending (hardest first).
    status_order = {"discriminating": 0, "degenerate": 1, "saturated": 2, "uncalibrated": 3}
    probes_out.sort(key=lambda p: (status_order.get(p["calibration_status"], 9), p["pass_rate"] if p["pass_rate"] is not None else 2.0, p["key"]))

    tier_summary = {
        tier: {
            "total_probes": acc["total_probes"],
            "status_counts": dict(sorted(acc["status_counts"].items())),
            "samples": acc["samples"],
            "pass_count": acc["pass_count"],
            "fail_count": acc["fail_count"],
            "pass_rate": round(acc["pass_count"] / acc["samples"], 4) if acc["samples"] else None,
        }
        for tier, acc in sorted(tier_acc.items())
    }
    pack_summary = {
        pid: {
            "target_tier": acc["target_tier"],
            "total_probes": acc["total_probes"],
            "status_counts": dict(sorted(acc["status_counts"].items())),
            "samples": acc["samples"],
            "pass_count": acc["pass_count"],
            "fail_count": acc["fail_count"],
            "pass_rate": round(acc["pass_count"] / acc["samples"], 4) if acc["samples"] else None,
        }
        for pid, acc in sorted(pack_acc.items())
    }

    return {
        "schema_version": "osiris-calibration/v1",
        "generated_at": utc_now(),
        "total_runs_scanned": len(runs),
        "total_probes": len(probes_out),
        "status_counts": dict(sorted(counts_by_status.items())),
        "median_thinking_tokens": median_think,
        "median_thinking_tokens_positive": median_think_positive,
        "effort_ratio_baseline": effort_baseline_kind,
        "thinking_tokens_coverage": {
            "reported_samples": len(all_think),
            "missing_samples": missing_think_count,
            "zero_samples": zero_think_count,
            "positive_samples": len(positive_think),
        },
        "tier_summary": tier_summary,
        "pack_summary": pack_summary,
        "probes": probes_out,
    }


def _is_infra_or_unrunnable(sample: dict[str, Any]) -> bool:
    """Return True when a sample failed due to infrastructure or target limits (not model capability)."""
    from osiris_bench.gates.postflight import is_excluded_outcome

    return is_excluded_outcome(sample)


def compute_paired_ablation(
    baseline_run: dict[str, Any],
    candidate_run: dict[str, Any],
) -> dict[str, Any]:
    """Compute paired per-probe deltas between a baseline run and a layered candidate run.

    Quantifies harness/tool lift vs. tax directly on matched (pack_id, probe_id, repeat_index) keys.
    Samples marked ``failed_infra`` / ``unrunnable_on_target`` on either side are excluded from
    paired denominators and reported explicitly in ``excluded_infra_count``.
    """
    def _index_samples(run: dict[str, Any]) -> dict[tuple[str, str, int], dict[str, Any]]:
        out: dict[tuple[str, str, int], dict[str, Any]] = {}
        for s in run.get("samples") or []:
            if s.get("phase") == "warmup":
                continue
            key = (str(s.get("pack_id") or ""), str(s.get("probe_id") or ""), int(s.get("repeat_index") or 1))
            out[key] = s
        return out

    base_map = _index_samples(baseline_run)
    cand_map = _index_samples(candidate_run)
    shared_keys = sorted(set(base_map) & set(cand_map))

    fixed: list[str] = []
    regressed: list[str] = []
    both_pass: list[str] = []
    both_fail: list[str] = []
    excluded_infra: list[str] = []
    base_first = 0
    cand_first = 0
    base_rec = 0
    cand_rec = 0
    base_tokens = 0
    cand_tokens = 0
    base_ms = 0.0
    cand_ms = 0.0
    per_probe: list[dict[str, Any]] = []

    for key in shared_keys:
        b = base_map[key]
        c = cand_map[key]
        label = f"{key[0]}/{key[1]}#r{key[2]}" if key[0] else f"{key[1]}#r{key[2]}"
        if _is_infra_or_unrunnable(b) or _is_infra_or_unrunnable(c):
            excluded_infra.append(label)
            per_probe.append(
                {
                    "key": label,
                    "flip": "excluded_infra",
                    "baseline_infra_error": _is_infra_or_unrunnable(b),
                    "candidate_infra_error": _is_infra_or_unrunnable(c),
                }
            )
            continue
        bsr = b.get("scorer_receipt") or {}
        csr = c.get("scorer_receipt") or {}
        b_ok = bool(bsr.get("first_pass_ok"))
        c_ok = bool(csr.get("first_pass_ok"))
        b_rec_ok = bool(bsr.get("recovered_ok") is True or b_ok)
        c_rec_ok = bool(csr.get("recovered_ok") is True or c_ok)
        if not b_rec_ok and c_rec_ok:
            flip = "fixed"
            fixed.append(label)
        elif b_rec_ok and not c_rec_ok:
            flip = "regressed"
            regressed.append(label)
        elif b_rec_ok and c_rec_ok:
            flip = "both_pass"
            both_pass.append(label)
        else:
            flip = "both_fail"
            both_fail.append(label)
        base_first += int(b_ok)
        cand_first += int(c_ok)
        base_rec += int(b_rec_ok)
        cand_rec += int(c_rec_ok)
        bnr = b.get("normalized_result") or {}
        cnr = c.get("normalized_result") or {}
        bt = int(bnr.get("prompt_tokens") or 0) + int(bnr.get("completion_tokens") or 0)
        ct = int(cnr.get("prompt_tokens") or 0) + int(cnr.get("completion_tokens") or 0)
        bms = float(bnr.get("total_ms") or 0.0)
        cms = float(cnr.get("total_ms") or 0.0)
        base_tokens += bt
        cand_tokens += ct
        base_ms += bms
        cand_ms += cms
        per_probe.append(
            {
                "key": label,
                "flip": flip,
                "baseline_first_pass_ok": b_ok,
                "candidate_first_pass_ok": c_ok,
                "baseline_recovered_ok": b_rec_ok,
                "candidate_recovered_ok": c_rec_ok,
                "token_delta": ct - bt,
                "wall_ms_delta": round(cms - bms, 2),
            }
        )

    evaluated_keys = [k for k in shared_keys if (f"{k[0]}/{k[1]}#r{k[2]}" if k[0] else f"{k[1]}#r{k[2]}") not in excluded_infra]
    n = len(evaluated_keys)
    reps_seen = len({k[2] for k in evaluated_keys}) if evaluated_keys else 0
    first_pass_delta = round((cand_first - base_first) / n, 4) if n else None
    recovered_delta = round((cand_rec - base_rec) / n, 4) if n else None
    base_fp = str(baseline_run.get("turn1_fingerprint") or "").strip()
    cand_fp = str(candidate_run.get("turn1_fingerprint") or "").strip()
    shared_turn1_fp = bool(base_fp and cand_fp and base_fp == cand_fp)
    if not shared_turn1_fp and evaluated_keys:
        sample_fps = [
            (
                str((base_map[k].get("metadata") or {}).get("turn1_fingerprint") or "").strip(),
                str((cand_map[k].get("metadata") or {}).get("turn1_fingerprint") or "").strip(),
            )
            for k in evaluated_keys
        ]
        if all(bf and cf and bf == cf for bf, cf in sample_fps):
            shared_turn1_fp = True
    tax_vs_lift = evaluate_stack_tax_vs_lift(
        baseline_run=baseline_run,
        candidate_run=candidate_run,
        first_pass_delta=first_pass_delta,
        resolved_delta=recovered_delta,
        fixed_count=len(fixed),
        regressed_count=len(regressed),
        reps_seen=reps_seen,
        excluded_infra_count=len(excluded_infra),
        shared_turn1_fingerprint=shared_turn1_fp,
    )
    return {
        "baseline_run_id": baseline_run.get("run_id"),
        "candidate_run_id": candidate_run.get("run_id"),
        "baseline_layer": baseline_run.get("eval_layer") or "unspecified",
        "candidate_layer": candidate_run.get("eval_layer") or "unspecified",
        "baseline_tool_surface": baseline_run.get("tool_surface") or "unspecified",
        "candidate_tool_surface": candidate_run.get("tool_surface") or "unspecified",
        "baseline_config_profile_id": baseline_run.get("config_profile_id"),
        "candidate_config_profile_id": candidate_run.get("config_profile_id"),
        "shared_turn1_fingerprint": shared_turn1_fp,
        "shared_samples": n,
        "excluded_infra_count": len(excluded_infra),
        "excluded_infra_keys": excluded_infra,
        "fixed": fixed,
        "regressed": regressed,
        "both_pass_count": len(both_pass),
        "both_fail_count": len(both_fail),
        "first_pass_delta": first_pass_delta,
        "recovered_delta": recovered_delta,
        "baseline_harness_lift": round((base_rec - base_first) / n, 4) if n else None,
        "candidate_harness_lift": round((cand_rec - cand_first) / n, 4) if n else None,
        "token_delta": cand_tokens - base_tokens,
        "wall_ms_delta": round(cand_ms - base_ms, 2),
        "low_repeat_power": bool(reps_seen < 3 and (fixed or regressed)),
        "tax_vs_lift": tax_vs_lift,
        "stack_promotion_eligible": bool(tax_vs_lift["stack_promotion_eligible"]),
        "per_probe": per_probe,
    }


def evaluate_stack_tax_vs_lift(
    *,
    baseline_run: dict[str, Any],
    candidate_run: dict[str, Any],
    first_pass_delta: float | None,
    resolved_delta: float | None,
    fixed_count: int,
    regressed_count: int,
    reps_seen: int,
    min_p50_gain_ms: float = 50.0,
    min_p50_gain_pct: float = 0.05,
    min_tokens_gain: float = 10.0,
    excluded_infra_count: int = 0,
    shared_turn1_fingerprint: bool = False,
) -> dict[str, Any]:
    """Evaluate a role config stack against its baseline anchor without touching bare-model promotion_eligible."""

    def _opt_delta(field: str) -> float | None:
        b = baseline_run.get(field)
        c = candidate_run.get(field)
        if isinstance(b, (int, float)) and not isinstance(b, bool) and isinstance(c, (int, float)) and not isinstance(c, bool):
            return round(float(c) - float(b), 2)
        return None

    def _deadband(base_val: Any) -> float:
        pct_threshold = (
            float(base_val) * float(min_p50_gain_pct)
            if isinstance(base_val, (int, float)) and not isinstance(base_val, bool) and base_val > 0
            else 0.0
        )
        return round(max(float(min_p50_gain_ms), pct_threshold), 2)

    ttc_p50_delta = _opt_delta("ttc_ms_p50")
    ttc_p90_delta = _opt_delta("ttc_ms_p90")
    tok_per_solved_delta = _opt_delta("tokens_per_solved_task")
    mean_tokens_all_delta = _opt_delta("mean_tokens_all_tasks")
    p50_band = _deadband(baseline_run.get("ttc_ms_p50"))
    p90_band = _deadband(baseline_run.get("ttc_ms_p90"))
    meaningful_p50_gain = ttc_p50_delta is not None and (-ttc_p50_delta) >= p50_band
    meaningful_tok_gain = tok_per_solved_delta is not None and (-tok_per_solved_delta) >= float(min_tokens_gain)
    meaningful_eff_gain = meaningful_p50_gain or meaningful_tok_gain

    base_verdict = str(baseline_run.get("verdict") or "").strip().upper()
    cand_verdict = str(candidate_run.get("verdict") or "").strip().upper()
    ineligible_verdict = base_verdict in {"FAILED", "BLOCKED"} or cand_verdict in {"FAILED", "BLOCKED"}

    stratum_mismatch = False
    for skey in ("pack_set_hash", "settings_hash", "hardware_signature", "harness_version"):
        bv = baseline_run.get(skey)
        cv = candidate_run.get(skey)
        if bv and cv and str(bv) != str(cv):
            stratum_mismatch = True
            break

    has_skew = bool(
        baseline_run.get("setting_skew")
        or candidate_run.get("setting_skew")
        or baseline_run.get("out_of_envelope")
        or candidate_run.get("out_of_envelope")
    )
    timeout_count = int(baseline_run.get("failed_turn_timeout_count") or 0) + int(
        candidate_run.get("failed_turn_timeout_count") or 0
    )
    low_power = bool(reps_seen < 3)

    nudge_rec = candidate_run.get("nudge_recovered_count")
    tl_rec = candidate_run.get("tool_loop_recovered_count")
    nudge_trig = candidate_run.get("nudge_triggered_count")
    cand_nudge_lift = candidate_run.get("nudge_lift")
    cand_tl_lift = candidate_run.get("tool_loop_lift")
    # Shared Turn 1 fingerprint only proves causal post-Turn-1 attribution when Turn 1 accuracy did not shift.
    shared_turn1_attributed = bool(
        shared_turn1_fingerprint
        and (first_pass_delta is None or first_pass_delta == 0)
    )
    has_causal_recovery = bool(
        shared_turn1_attributed
        or (isinstance(nudge_rec, int) and nudge_rec > 0)
        or (isinstance(tl_rec, int) and tl_rec > 0)
        or (nudge_rec is None and isinstance(cand_nudge_lift, (int, float)) and cand_nudge_lift > 0)
        or (tl_rec is None and isinstance(cand_tl_lift, (int, float)) and cand_tl_lift > 0)
    )
    turn1_variance_only = (
        resolved_delta is not None
        and resolved_delta > 0
        and not has_causal_recovery
        and (
            (first_pass_delta is not None and first_pass_delta > 0)
            or (isinstance(nudge_trig, int) and nudge_trig == 0)
            or (isinstance(nudge_rec, int) and nudge_rec == 0 and (tl_rec is None or tl_rec == 0))
        )
    )

    no_regression = regressed_count == 0
    lifted = resolved_delta is not None and resolved_delta > 0
    # Symmetric noise deadbands prevent ±jitter from vetoing real token/accuracy wins.
    no_eff_regression = (
        (ttc_p50_delta is None or ttc_p50_delta <= p50_band)
        and (ttc_p90_delta is None or ttc_p90_delta <= p90_band)
        and (tok_per_solved_delta is None or tok_per_solved_delta <= 0)
    )
    cheaper_same_acc = (
        resolved_delta is not None
        and resolved_delta == 0
        and no_eff_regression
        and meaningful_eff_gain
    )

    if ineligible_verdict:
        stack_eligible = False
        pareto_dominant = False
        reason = "ineligible_verdict"
    elif stratum_mismatch:
        stack_eligible = False
        pareto_dominant = False
        reason = "stratum_mismatch"
    elif has_skew:
        stack_eligible = False
        pareto_dominant = False
        reason = "setting_skew_or_out_of_envelope"
    elif excluded_infra_count > 0:
        stack_eligible = False
        pareto_dominant = False
        reason = "excluded_infra_present"
    elif timeout_count > 0:
        stack_eligible = False
        pareto_dominant = False
        reason = "turn_timeout_present"
    elif not no_regression:
        stack_eligible = False
        pareto_dominant = False
        reason = "regressed_vs_anchor"
    elif low_power:
        stack_eligible = False
        pareto_dominant = False
        reason = "low_repeat_power"
    elif turn1_variance_only:
        stack_eligible = False
        pareto_dominant = False
        reason = "turn1_variance_unattributed"
    else:
        stack_eligible = bool(lifted or cheaper_same_acc)
        pareto_dominant = bool(
            (resolved_delta is not None and resolved_delta >= 0)
            and no_eff_regression
            and (lifted or meaningful_eff_gain)
        )
        reason = (
            "lifted_resolved_accuracy"
            if lifted
            else "efficiency_gain_same_accuracy"
            if cheaper_same_acc
            else "no_lift_or_efficiency_gain"
        )
    return {
        "first_pass_delta": first_pass_delta,
        "resolved_delta": resolved_delta,
        "nudge_lift": candidate_run.get("nudge_lift"),
        "tool_loop_lift": candidate_run.get("tool_loop_lift"),
        "ttc_ms_p50_delta": ttc_p50_delta,
        "ttc_ms_p90_delta": ttc_p90_delta,
        "p50_deadband_ms": p50_band,
        "p90_deadband_ms": p90_band,
        "tokens_per_solved_delta": tok_per_solved_delta,
        "mean_tokens_all_tasks_delta": mean_tokens_all_delta,
        "nudge_tokens_per_recovered": candidate_run.get("nudge_tokens_per_recovered"),
        "fixed_count": int(fixed_count),
        "regressed_count": int(regressed_count),
        "excluded_infra_count": int(excluded_infra_count),
        "failed_turn_timeout_count": timeout_count,
        "shared_turn1_fingerprint": bool(shared_turn1_fingerprint),
        "pareto_dominant": pareto_dominant,
        "stack_promotion_eligible": stack_eligible,
        "reason": reason,
        "low_repeat_power": low_power,
    }


def load_class_priors_rollup(
    runs_dir: Path | str | None = None,
    priors_path: Path | None = None,
) -> dict[str, Any]:
    """Load declarative architecture priors alongside compact empirical calibration/ablation summaries.

    Keeps ``theoretical_prior`` (YAML defaults) strictly separated from ``empirical``
    (observed receipt summaries without bulky ``per_probe`` arrays).
    """
    from osiris_bench.config.resolver import PRIORS_PATH

    target_priors = Path(priors_path) if priors_path is not None else PRIORS_PATH
    default_rule = "Observed local evidence in osiris.sqlite3 always overrides theoretical priors."
    theoretical_prior: dict[str, Any] = {
        "epistemic_tag": "theoretical_prior",
        "source": target_priors.name,
        "schema_version": None,
        "precedence_rule": default_rule,
        "attention_families": {},
        "kv_cache_policy": {},
        "quantization_floors": [],
        "model_families": {},
        "available": False,
    }
    try:
        raw_priors = yaml.safe_load(target_priors.read_text(encoding="utf-8"))
        if not isinstance(raw_priors, dict):
            raise ValueError(f"Expected mapping in {target_priors.name}")
        theoretical_prior.update(
            {
                "epistemic_tag": str(raw_priors.get("epistemic_tag") or "theoretical_prior"),
                "schema_version": raw_priors.get("schema_version"),
                "precedence_rule": str(raw_priors.get("precedence_rule") or default_rule),
                "attention_families": dict(raw_priors.get("attention_families") or {}),
                "kv_cache_policy": dict(raw_priors.get("kv_cache_policy") or {}),
                "quantization_floors": list(raw_priors.get("quantization_floors") or []),
                "model_families": dict(raw_priors.get("model_families") or {}),
                "available": True,
            }
        )
    except Exception as exc:
        theoretical_prior["error"] = f"{type(exc).__name__}: {exc}"

    calibrations: list[dict[str, Any]] = []
    ablations: list[dict[str, Any]] = []
    warnings: list[str] = []

    if runs_dir is not None:
        root = Path(runs_dir)
        if root.is_dir():
            for cal_path in sorted(root.glob("calibration_v2_*.json")):
                try:
                    raw = json.loads(cal_path.read_text(encoding="utf-8"))
                    if not isinstance(raw, dict):
                        raise ValueError("Expected JSON object")
                    calibrations.append(
                        {
                            "file": cal_path.name,
                            "epistemic_tag": "empirical_receipt",
                            "schema_version": raw.get("schema_version"),
                            "generated_at": raw.get("generated_at"),
                            "total_runs_scanned": raw.get("total_runs_scanned"),
                            "total_probes": raw.get("total_probes"),
                            "status_counts": dict(raw.get("status_counts") or {}),
                            "median_thinking_tokens": raw.get("median_thinking_tokens"),
                            "median_thinking_tokens_positive": raw.get("median_thinking_tokens_positive"),
                            "effort_ratio_baseline": raw.get("effort_ratio_baseline"),
                            "thinking_tokens_coverage": raw.get("thinking_tokens_coverage"),
                            "tier_summary": dict(raw.get("tier_summary") or {}),
                            "pack_summary": dict(raw.get("pack_summary") or {}),
                        }
                    )
                except Exception as exc:
                    warnings.append(f"{cal_path.name}: {type(exc).__name__}: {exc}")

            for abl_path in sorted(root.glob("ablation_*.json")):
                try:
                    raw = json.loads(abl_path.read_text(encoding="utf-8"))
                    if not isinstance(raw, dict):
                        raise ValueError("Expected JSON object")
                    compact_comps: list[dict[str, Any]] = []
                    for comp in raw.get("comparisons") or []:
                        if not isinstance(comp, dict):
                            continue
                        slim = {k: v for k, v in comp.items() if k != "per_probe"}
                        if isinstance(comp.get("per_probe"), list):
                            slim["per_probe_count"] = len(comp["per_probe"])
                        compact_comps.append(slim)
                    compact_conds = [
                        {
                            "label": c.get("label"),
                            "run_id": c.get("run_id"),
                            "ok": c.get("ok"),
                            "verdict": c.get("verdict"),
                            "eval_context": c.get("eval_context"),
                        }
                        for c in (raw.get("conditions") or [])
                        if isinstance(c, dict)
                    ]
                    ablations.append(
                        {
                            "file": abl_path.name,
                            "epistemic_tag": "empirical_receipt",
                            "schema_version": raw.get("schema_version"),
                            "model_id": raw.get("model_id"),
                            "role_id": raw.get("role_id"),
                            "repetitions": raw.get("repetitions"),
                            "ok": raw.get("ok"),
                            "conditions": compact_conds,
                            "comparisons": compact_comps,
                        }
                    )
                except Exception as exc:
                    warnings.append(f"{abl_path.name}: {type(exc).__name__}: {exc}")

    return {
        "epistemic_separation": (
            "theoretical_prior holds declarative defaults from architecture_priors.yaml; "
            "empirical holds compact observed receipt summaries from calibration and ablation files."
        ),
        "theoretical_prior": theoretical_prior,
        "empirical": {
            "epistemic_tag": "empirical_receipt",
            "runs_dir_scanned": runs_dir is not None and Path(runs_dir).is_dir(),
            "calibrations": calibrations,
            "ablations": ablations,
            "warnings": warnings,
        },
    }
