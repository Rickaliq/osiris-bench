"""4-Check Post-Flight Conformance Validator (+ optional teardown settle)."""

from __future__ import annotations

import math
from typing import Any

from osiris_bench.constants import SCHEMA_POSTFLIGHT, utc_now
from osiris_bench.gates.conformance import get_conformance_adapter


def _check_telemetry_integrity(telemetry: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if telemetry.get("error"):
        errors.append(f"telemetry error: {telemetry['error']}")
    if telemetry.get("suspect_reason"):
        errors.append(f"suspect telemetry: {telemetry['suspect_reason']}")
    return {"status": "FAILED" if errors else "VERIFIED", "errors": errors}


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(ordered[lo], 2)
    frac = rank - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


OUTCOME_CLASSES: tuple[str, ...] = (
    "passed",
    "failed_capability",
    "failed_turn_timeout",
    "failed_infra",
    "truncated_by_budget",
)

_INFRA_STOP_REASONS: frozenset[str] = frozenset(
    {
        "failed_infra",
        "unrunnable_on_target",
        "cold_load_timeout",
        "backend_crash",
        "exceed_context_size_error",
        "upstream_connection_error",
        "prompt_exceeds_ctx",
        "http_error",
        "connection_error",
        "invalid_json",
        "stream_error",
    }
)
_TIMEOUT_STOP_REASONS: frozenset[str] = frozenset(
    {
        "turn_timeout",
        "stream_stall",
        "failed_turn_timeout",
    }
)
_INFRA_DETAIL_MARKERS: tuple[str, ...] = (
    "exceed_context_size_error",
    "cold_load_timeout",
    "unrunnable_on_target",
    "failed_infra",
    "prompt_exceeds_ctx",
    "connection refused",
    "connection reset",
    "http 502",
    "http 503",
)


def is_excluded_outcome(sample: dict[str, Any]) -> bool:
    """Return True when a sample failed due to infrastructure or target limits (not model capability)."""
    if not isinstance(sample, dict):
        return False
    md = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
    sr = sample.get("scorer_receipt") if isinstance(sample.get("scorer_receipt"), dict) else {}
    nr = sample.get("normalized_result") if isinstance(sample.get("normalized_result"), dict) else {}

    md_oc = str(md.get("outcome_class") or "").strip().lower()
    if md_oc == "failed_infra":
        return True
    if md_oc in {"passed", "failed_capability", "truncated_by_budget"}:
        return False
    if md.get("infra_error") is True:
        return True
    for val in (
        sr.get("outcome"),
        sr.get("status"),
        nr.get("stop_reason"),
        md.get("stop_reason"),
        sample.get("stop_reason"),
        sample.get("error_kind"),
    ):
        if isinstance(val, str) and val.strip().lower() in _INFRA_STOP_REASONS:
            return True
    if sr.get("first_pass_ok") is True or sr.get("recovered_ok") is True:
        return False
    if sample.get("first_pass_ok") is True or sample.get("recovered_ok") is True:
        return False
    if md_oc == "failed_turn_timeout" or md.get("timed_out") is True:
        return False
    for val in (
        nr.get("stop_reason"),
        md.get("stop_reason"),
        sample.get("stop_reason"),
        sample.get("error_kind"),
    ):
        if isinstance(val, str) and val.strip().lower() in _TIMEOUT_STOP_REASONS:
            return False
    for text_val in (sr.get("detail"), nr.get("error"), sample.get("error"), sample.get("detail")):
        if isinstance(text_val, str):
            low = text_val.lower()
            if any(marker in low for marker in _INFRA_DETAIL_MARKERS):
                return True
    return False


def classify_probe_outcome(
    *,
    first_pass_ok: bool | None,
    recovered_ok: bool | None,
    finish_reason: str | None = None,
    error: str | None = None,
    detail: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Map a single probe result into the canonical outcome taxonomy.

    ``suspected_loop`` is strictly an advisory metadata flag and never alters
    ``outcome_class`` on its own.
    """
    md = metadata if isinstance(metadata, dict) else {}
    existing = str(md.get("outcome_class") or "").strip().lower()
    if existing in OUTCOME_CLASSES:
        return existing
    if first_pass_ok is True or recovered_ok is True:
        return "passed"
    stop = str(md.get("stop_reason") or "").strip().lower()
    err_low = str(error or "").strip().lower()
    det_low = str(detail or "").strip().lower()
    if (
        stop in {"turn_timeout", "stream_stall"}
        or err_low in {"turn_timeout", "stream_stall"}
        or "turn_timeout" in err_low
        or "stream_stall" in err_low
    ):
        return "failed_turn_timeout"
    if (
        md.get("infra_error") is True
        or stop in {"cold_load_timeout", "http_error", "connection_error", "invalid_json", "prompt_exceeds_ctx"}
        or det_low.startswith("invalid_rubric:")
        or "cold_load_timeout" in err_low
        or "exceed_context_size_error" in err_low
        or bool(err_low)
    ):
        return "failed_infra"
    if str(finish_reason or "").strip().lower() == "length":
        return "truncated_by_budget"
    return "failed_capability"


def _check_first_pass_grading(
    role_spec: dict[str, Any],
    probe_results: list[dict[str, Any]],
    *,
    eval_ctx: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], float | None, float | None]:
    warm = [r for r in probe_results if r.get("phase", "warm") != "warmup"]
    if not warm:
        return {"status": "FAILED", "errors": ["No measured (non-warmup) probe results recorded"]}, None, None
    errors: list[str] = []
    outcome_counts: dict[str, int] = {k: 0 for k in OUTCOME_CLASSES}
    suspected_loop_count = 0
    eligible: list[dict[str, Any]] = []
    for r in warm:
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        oc = classify_probe_outcome(
            first_pass_ok=r.get("first_pass_ok"),
            recovered_ok=r.get("recovered_ok"),
            finish_reason=r.get("finish_reason"),
            error=r.get("error"),
            detail=r.get("detail"),
            metadata=md,
        )
        outcome_counts[oc] = outcome_counts.get(oc, 0) + 1
        if md.get("suspected_loop") is True:
            suspected_loop_count += 1
        if oc != "failed_infra":
            eligible.append(r)

    failed_infra_count = outcome_counts["failed_infra"]
    failed_turn_timeout_count = outcome_counts["failed_turn_timeout"]
    truncated = sum(
        1
        for r in warm
        if r.get("finish_reason") == "length"
        or (r.get("metadata") if isinstance(r.get("metadata"), dict) else {}).get("final_finish_reason") == "length"
        or (r.get("metadata") if isinstance(r.get("metadata"), dict) else {}).get("truncated_on_retry") is True
    )
    first_ok = sum(1 for r in eligible if r.get("first_pass_ok") is True)
    rec_ok = sum(1 for r in eligible if r.get("recovered_ok") is True or r.get("first_pass_ok") is True)
    fpa: float | None = round(first_ok / len(eligible), 4) if eligible else None
    rca: float | None = round(rec_ok / len(eligible), 4) if eligible else None
    min_acc = float((role_spec.get("slas") or {}).get("first_pass_accuracy_min", 1.0))
    if not eligible:
        errors.append(f"All {len(warm)} measured probe(s) failed due to infra/runtime error")
    elif fpa is not None and fpa < min_acc:
        errors.append(f"first_pass_accuracy ({fpa:.4f}) < role SLA ({min_acc:.4f})")
    if failed_infra_count > 0:
        errors.append(
            f"{failed_infra_count} measured probe(s) failed due to infra/runtime error (excluded from accuracy denominator)"
        )
    if failed_turn_timeout_count > 0:
        errors.append(f"{failed_turn_timeout_count} measured probe(s) hit turn_timeout/stream_stall")
    if truncated > 0:
        errors.append(f"{truncated} measured probe(s) truncated at max_tokens (finish_reason='length')")

    turns_solved: list[int] = []
    ttc_vals: list[float] = []
    total_tokens = 0
    saw_tokens = False
    nudge_policies: set[str] = set()
    nudge_attempts_sum = 0
    nudge_triggered_count = 0
    nudge_recovered_count = 0
    nudge_skipped_count = 0
    tool_loop_recovered_count = 0
    has_tool_loop_probes = False
    nudge_tokens_total = 0
    nudge_ms_total = 0.0
    nudge_cost_total = 0.0
    saw_nudge_cost = False
    eligible_ids = {id(r) for r in eligible}
    for r in warm:
        md = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        if md.get("nudge_policy"):
            nudge_policies.add(str(md["nudge_policy"]))
        if md.get("tool_loop_turns") is not None or str(md.get("outcome") or "") == "pass_tool_loop":
            has_tool_loop_probes = True
        n_att = md.get("nudge_attempts")
        if isinstance(n_att, int) and not isinstance(n_att, bool) and n_att > 0:
            nudge_attempts_sum += n_att
            nudge_triggered_count += 1
            if r.get("first_pass_ok") is False and r.get("recovered_ok") is True:
                nudge_recovered_count += 1
        elif (
            r.get("first_pass_ok") is False
            and r.get("recovered_ok") is True
            and (
                str(md.get("outcome") or "") == "pass_tool_loop"
                or int(md.get("tool_loop_turns") or 0) > 1
            )
        ):
            tool_loop_recovered_count += 1
        if md.get("nudge_skip_reason"):
            nudge_skipped_count += 1
        n_pt = md.get("nudge_prompt_tokens")
        n_ct = md.get("nudge_completion_tokens")
        if isinstance(n_pt, (int, float)) and not isinstance(n_pt, bool):
            nudge_tokens_total += int(n_pt)
        if isinstance(n_ct, (int, float)) and not isinstance(n_ct, bool):
            nudge_tokens_total += int(n_ct)
        n_ms = md.get("nudge_ms")
        if isinstance(n_ms, (int, float)) and not isinstance(n_ms, bool):
            nudge_ms_total += float(n_ms)
        n_cost = md.get("nudge_cost_usd")
        if isinstance(n_cost, (int, float)) and not isinstance(n_cost, bool):
            nudge_cost_total += float(n_cost)
            saw_nudge_cost = True
        ttc = md.get("ttc_ms")
        if not isinstance(ttc, (int, float)) or isinstance(ttc, bool):
            ttc = r.get("total_ms")
        if isinstance(ttc, (int, float)) and not isinstance(ttc, bool) and float(ttc) >= 0:
            ttc_vals.append(float(ttc))
        if id(r) in eligible_ids:
            pt = r.get("prompt_tokens")
            ct = r.get("completion_tokens")
            if isinstance(pt, (int, float)) and not isinstance(pt, bool):
                total_tokens += int(pt)
                saw_tokens = True
            if isinstance(ct, (int, float)) and not isinstance(ct, bool):
                total_tokens += int(ct)
                saw_tokens = True
        solved = r.get("recovered_ok") is True or r.get("first_pass_ok") is True
        if solved:
            ttp = md.get("turns_to_pass")
            if isinstance(ttp, int) and not isinstance(ttp, bool) and ttp >= 1:
                turns_solved.append(ttp)
            else:
                turns_solved.append(1)

    ctx = eval_ctx or {}
    nudge_policy = str(ctx.get("nudge_policy") or (",".join(sorted(nudge_policies)) if nudge_policies else "none"))
    raw_max = ctx.get("nudge_retries_max")
    nudge_retries_max = int(raw_max) if isinstance(raw_max, int) and not isinstance(raw_max, bool) else 0
    recovery_active = bool(
        (nudge_retries_max > 0 and nudge_policy != "none")
        or has_tool_loop_probes
        or nudge_triggered_count > 0
        or tool_loop_recovered_count > 0
    )
    avg_turns = (round(sum(turns_solved) / len(turns_solved), 3) if turns_solved else None) if recovery_active else None
    ttc_mean = round(sum(ttc_vals) / len(ttc_vals), 2) if ttc_vals else None
    ttc_p50 = _percentile(ttc_vals, 50.0)
    ttc_p90 = _percentile(ttc_vals, 90.0)
    denom = len(eligible)
    tokens_per_solved = round(total_tokens / rec_ok, 2) if (rec_ok > 0 and saw_tokens) else None
    mean_tokens_all = round(total_tokens / denom, 2) if (denom > 0 and saw_tokens) else None
    nudge_tokens_per_recovered = (
        round(nudge_tokens_total / nudge_recovered_count, 2) if nudge_recovered_count > 0 else None
    )
    mean_nudges = (round(nudge_attempts_sum / denom, 3) if denom else 0.0) if recovery_active else None
    nudge_lift = (round(nudge_recovered_count / denom, 4) if denom else 0.0) if recovery_active else None
    tool_loop_lift = (round(tool_loop_recovered_count / denom, 4) if denom else 0.0) if recovery_active else None
    emitted_rca = rca if recovery_active else None

    return (
        {
            "status": "FAILED" if errors else "VERIFIED",
            "measured_count": len(warm),
            "eligible_count": denom,
            "first_pass_ok_count": first_ok,
            "resolved_ok_count": rec_ok,
            "truncated_count": truncated,
            "outcome_counts": outcome_counts,
            "failed_infra_count": failed_infra_count,
            "failed_turn_timeout_count": failed_turn_timeout_count,
            "suspected_loop_count": suspected_loop_count,
            "recovery_active": recovery_active,
            "first_pass_accuracy": fpa,
            "recovered_accuracy": emitted_rca,
            "resolved_accuracy": emitted_rca,
            "nudge_lift": nudge_lift,
            "tool_loop_recovered_count": tool_loop_recovered_count,
            "tool_loop_lift": tool_loop_lift,
            "avg_turns_to_pass": avg_turns,
            "mean_nudges": mean_nudges,
            "nudge_triggered_count": nudge_triggered_count,
            "nudge_recovered_count": nudge_recovered_count,
            "nudge_skipped_count": nudge_skipped_count,
            "nudge_tokens_total": nudge_tokens_total,
            "nudge_ms_total": round(nudge_ms_total, 2),
            "nudge_cost_usd_total": round(nudge_cost_total, 6) if saw_nudge_cost else None,
            "ttc_ms_mean": ttc_mean,
            "ttc_ms_p50": ttc_p50,
            "ttc_ms_p90": ttc_p90,
            "tokens_per_solved_task": tokens_per_solved,
            "mean_tokens_all_tasks": mean_tokens_all,
            "nudge_tokens_per_recovered": nudge_tokens_per_recovered,
            "nudge_policy": nudge_policy,
            "nudge_retries_max": nudge_retries_max,
            "recovery_attempted": any(
                (r.get("recovered_ok") is not None and r.get("recovered_ok") != r.get("first_pass_ok"))
                or int((r.get("metadata") or {}).get("nudge_attempts") or 0) > 0
                for r in warm
            ),
            "errors": errors,
        },
        fpa,
        emitted_rca,
    )


def _check_repetition_stability(
    role_spec: dict[str, Any],
    probe_results: list[dict[str, Any]],
) -> dict[str, Any]:
    warmups = [r for r in probe_results if r.get("phase") == "warmup"]
    warm = [r for r in probe_results if r.get("phase", "warm") != "warmup"]
    tps_samples = [r for r in warm if isinstance(r.get("decode_tps"), (int, float)) and float(r["decode_tps"]) > 0]
    tps_vals = [float(r["decode_tps"]) for r in tps_samples]
    tps_basis_values = sorted({str((r.get("metadata") or {}).get("tps_basis") or "reported") for r in tps_samples})
    is_cli_harness = any((r.get("metadata") or {}).get("runtime_kind") == "cli_harness" for r in tps_samples)
    is_wall_clock = "wall_clock_ms" in tps_basis_values
    # CLI harnesses and wall-clock timings include startup/TTFT/turn overhead rather than streaming decode speed.
    tps_sla_enforced = not (is_cli_harness or is_wall_clock)

    slas = role_spec.get("slas") or {}
    min_tps = float(slas.get("min_decode_tps") or 0.0)
    max_cv_pct = float(slas.get("max_tps_cv_pct") or 25.0)
    errors: list[str] = []
    warnings: list[str] = []

    avg_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None
    cross_probe_cv_pct: float | None = None
    if len(tps_vals) >= 2 and avg_tps and avg_tps > 0:
        var = sum((v - avg_tps) ** 2 for v in tps_vals) / len(tps_vals)
        cross_probe_cv_pct = round((math.sqrt(var) / avg_tps) * 100.0, 2)

    by_probe: dict[str, list[float]] = {}
    for r in tps_samples:
        by_probe.setdefault(str(r.get("probe_id") or "probe"), []).append(float(r["decode_tps"]))
    repeat_cv_vals: list[float] = []
    for pid, vals in sorted(by_probe.items()):
        if len(vals) >= 2:
            p_avg = sum(vals) / len(vals)
            if p_avg > 0:
                p_var = sum((v - p_avg) ** 2 for v in vals) / len(vals)
                p_cv = (math.sqrt(p_var) / p_avg) * 100.0
                repeat_cv_vals.append(p_cv)
                if p_cv > max_cv_pct:
                    errors.append(f"Probe '{pid}' decode TPS CV ({p_cv:.2f}%) > max_tps_cv_pct ({max_cv_pct}%)")
    # Report repeat CV% only when at least one probe had >=2 measured repetitions.
    cv_pct: float | None = round(max(repeat_cv_vals), 2) if repeat_cv_vals else None

    if min_tps > 0 and avg_tps is not None and avg_tps < min_tps:
        if tps_sla_enforced:
            errors.append(f"avg_decode_tps ({avg_tps:.2f}) < min_decode_tps ({min_tps:.2f})")
        else:
            basis_label = ",".join(tps_basis_values) or "non_streaming"
            warnings.append(
                f"avg_decode_tps ({avg_tps:.2f}) < min_decode_tps ({min_tps:.2f}); "
                f"advisory only (tps_basis={basis_label} includes startup/TTFT/turn overhead)"
            )

    by_probe_all: dict[str, int] = {}
    for r in warm:
        pid = str(r.get("probe_id") or "probe")
        by_probe_all[pid] = by_probe_all.get(pid, 0) + 1
    min_probe_repetitions = min(by_probe_all.values()) if by_probe_all else 0
    max_probe_repetitions = max(by_probe_all.values()) if by_probe_all else 0
    low_repeat_power = bool(min_probe_repetitions < 3)

    return {
        "status": "FAILED" if errors else "VERIFIED",
        "warmups_excluded": len(warmups),
        "measured_tps_count": len(tps_vals),
        "min_probe_repetitions": min_probe_repetitions,
        "max_probe_repetitions": max_probe_repetitions,
        "low_repeat_power": low_repeat_power,
        "avg_decode_tps": avg_tps,
        "tps_cv_pct": cv_pct,
        "cross_probe_tps_cv_pct": cross_probe_cv_pct,
        "tps_basis": tps_basis_values[0] if len(tps_basis_values) == 1 else (tps_basis_values or None),
        "tps_sla_enforced": tps_sla_enforced,
        "warnings": warnings,
        "errors": errors,
    }


def _check_teardown_settle(teardown: dict[str, Any] | None) -> dict[str, Any]:
    if not teardown:
        return {"status": "NOT_REPORTED", "errors": []}
    if str(teardown.get("status") or "").upper() == "NOT_APPLICABLE":
        return {"status": "NOT_APPLICABLE", "errors": []}
    if teardown.get("settled") is False or teardown.get("status") == "FAILED":
        reason = str(teardown.get("reason") or "teardown settle failed")
        return {"status": "FAILED", "errors": [reason]}
    return {"status": "VERIFIED", "errors": []}


def _check_layer_isolation(
    target: dict[str, Any],
    runtime_obs: dict[str, Any],
) -> dict[str, Any]:
    eval_ctx = target.get("eval_context") if isinstance(target.get("eval_context"), dict) else {}
    declared_layer = str(eval_ctx.get("eval_layer") or "").strip().lower()
    errors: list[str] = []
    if declared_layer == "bare_model":
        hm = runtime_obs.get("harness_meta") if isinstance(runtime_obs.get("harness_meta"), dict) else {}
        obs_kind = str(hm.get("runtime_kind") or runtime_obs.get("runtime_kind") or "").strip().lower()
        if obs_kind == "cli_harness":
            errors.append("eval_layer='bare_model' cannot run on a cli_harness runtime; use 'prompt_wrapped' or 'agent_harness'")
        obs_preset = str(runtime_obs.get("layer_preset") or hm.get("layer_preset") or "").strip().lower()
        if obs_preset and obs_preset not in {"benchmark_raw", "raw", "none"}:
            errors.append(f"eval_layer='bare_model' violated: observed layer_preset={obs_preset!r}")
        active_layers = runtime_obs.get("layers_active")
        if isinstance(active_layers, (list, tuple)) and len(active_layers) > 0:
            errors.append(f"eval_layer='bare_model' violated: active middleware layers={list(active_layers)}")
    return {"status": "FAILED" if errors else "VERIFIED", "declared_eval_layer": declared_layer or "unspecified", "errors": errors}


def verify_postflight(
    *,
    dossier: dict[str, Any],
    probe_results: list[dict[str, Any]],
    runtime_obs: dict[str, Any] | None = None,
    telemetry: dict[str, Any] | None = None,
    teardown: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all 4 postflight conformance checks and emit an honest verdict."""
    target = dossier.get("target") or {}
    role_spec = dossier.get("role_spec") or {}
    mode = str(dossier.get("mode") or "remote")
    runtime_id = str(target.get("runtime_id") or "openai_compat")

    eval_ctx = target.get("eval_context") if isinstance(target.get("eval_context"), dict) else {}
    c1 = _check_telemetry_integrity(telemetry or {})
    adapter_fn = get_conformance_adapter(runtime_id)
    c2 = adapter_fn(target.get("settings") or {}, runtime_obs or {})
    c3, fpa, rca = _check_first_pass_grading(role_spec, probe_results, eval_ctx=eval_ctx)
    c4 = _check_repetition_stability(role_spec, probe_results)
    c5 = _check_teardown_settle(teardown)
    c6 = _check_layer_isolation(target, runtime_obs or {})
    recovery_active = bool(c3.get("recovery_active"))
    harness_lift = (
        round(rca - fpa, 4)
        if (recovery_active and isinstance(fpa, float) and isinstance(rca, float))
        else None
    )

    setting_skew = list(dossier.get("setting_skew") or [])
    out_of_envelope = bool(dossier.get("out_of_envelope"))
    turn1_fp = eval_ctx.get("turn1_fingerprint")

    reasons: list[str] = []
    for chk in (c1, c3, c4, c5, c6):
        reasons.extend(chk.get("errors") or [])
    if mode != "remote" or c2.get("status") == "FAILED":
        reasons.extend(c2.get("mismatches") or [])

    role_slas = (role_spec.get("slas") or {}) if isinstance(role_spec, dict) else {}
    resolved_sla_min = role_slas.get("resolved_accuracy_min")
    max_turns_sla = role_slas.get("avg_turns_to_pass_max")
    resolved_sla_eligible: bool | None = None
    if recovery_active and (resolved_sla_min is not None or max_turns_sla is not None):
        other_ok = (
            "FAILED" not in {c1["status"], c3["status"], c4["status"], c5["status"], c6["status"]}
            and c2["status"] not in {"FAILED", "APPLIED_UNVERIFIED"}
            and int(c3.get("failed_infra_count") or 0) == 0
            and int(c3.get("truncated_count") or 0) == 0
            and int(c3.get("failed_turn_timeout_count") or 0) == 0
            and not setting_skew
            and not out_of_envelope
        )
        res_acc_val = c3.get("resolved_accuracy")
        avg_turns_val = c3.get("avg_turns_to_pass")
        acc_ok = True if resolved_sla_min is None else (
            isinstance(res_acc_val, (int, float)) and float(res_acc_val) >= float(resolved_sla_min)
        )
        turns_ok = True if max_turns_sla is None else (
            isinstance(avg_turns_val, (int, float)) and float(avg_turns_val) <= float(max_turns_sla)
        )
        resolved_sla_eligible = bool(other_ok and acc_ok and turns_ok)

    if "FAILED" in {c1["status"], c3["status"], c4["status"], c5["status"], c6["status"]} or c2["status"] == "FAILED":
        verdict = "FAILED"
        promotion_eligible = False
    elif mode == "remote" and c2["status"] == "APPLIED_UNVERIFIED":
        verdict = "OBSERVED_UNVERIFIED_RUNTIME"
        promotion_eligible = False
    elif c2["status"] == "APPLIED_UNVERIFIED":
        verdict = "APPLIED_UNVERIFIED"
        promotion_eligible = False
    else:
        declared_layer = str(eval_ctx.get("eval_layer") or "unspecified").strip().lower()
        nudge_max = int(c3.get("nudge_retries_max") or 0)
        verdict = "VERIFIED"
        promotion_eligible = (
            declared_layer == "bare_model"
            and nudge_max == 0
            and not setting_skew
            and not out_of_envelope
        )

    return {
        "schema_version": SCHEMA_POSTFLIGHT,
        "generated_at": utc_now(),
        "dossier_sha256": str(dossier.get("dossier_sha256") or ""),
        "target_key": str(target.get("target_key") or ""),
        "mode": mode,
        "verdict": verdict,
        "promotion_eligible": promotion_eligible,
        "resolved_sla_eligible": resolved_sla_eligible,
        "recovery_active": recovery_active,
        "out_of_envelope": out_of_envelope,
        "setting_skew": setting_skew,
        "turn1_fingerprint": str(turn1_fp) if turn1_fp else None,
        "repetitions": int(c4.get("min_probe_repetitions") or 0),
        "low_repeat_power": bool(c4.get("low_repeat_power", True)),
        "first_pass_accuracy": fpa,
        "recovered_accuracy": rca,
        "resolved_accuracy": c3.get("resolved_accuracy"),
        "nudge_lift": c3.get("nudge_lift"),
        "tool_loop_recovered_count": c3.get("tool_loop_recovered_count", 0),
        "tool_loop_lift": c3.get("tool_loop_lift"),
        "avg_turns_to_pass": c3.get("avg_turns_to_pass"),
        "mean_nudges": c3.get("mean_nudges"),
        "nudge_triggered_count": c3.get("nudge_triggered_count", 0),
        "nudge_recovered_count": c3.get("nudge_recovered_count", 0),
        "nudge_skipped_count": c3.get("nudge_skipped_count", 0),
        "nudge_tokens_total": c3.get("nudge_tokens_total", 0),
        "nudge_ms_total": c3.get("nudge_ms_total", 0.0),
        "nudge_cost_usd_total": c3.get("nudge_cost_usd_total"),
        "ttc_ms_mean": c3.get("ttc_ms_mean"),
        "ttc_ms_p50": c3.get("ttc_ms_p50"),
        "ttc_ms_p90": c3.get("ttc_ms_p90"),
        "tokens_per_solved_task": c3.get("tokens_per_solved_task"),
        "mean_tokens_all_tasks": c3.get("mean_tokens_all_tasks"),
        "nudge_tokens_per_recovered": c3.get("nudge_tokens_per_recovered"),
        "nudge_policy": c3.get("nudge_policy", "none"),
        "nudge_retries_max": c3.get("nudge_retries_max", 0),
        "outcome_counts": c3.get("outcome_counts") or {},
        "failed_infra_count": int(c3.get("failed_infra_count") or 0),
        "failed_turn_timeout_count": int(c3.get("failed_turn_timeout_count") or 0),
        "suspected_loop_count": int(c3.get("suspected_loop_count") or 0),
        "harness_lift": harness_lift,
        "checks": {
            "telemetry_integrity": c1,
            "applied_config_conformance": c2,
            "first_pass_grading": c3,
            "repetition_stability": c4,
            "teardown_settle": c5,
            "layer_isolation": c6,
        },
        "reasons": reasons,
    }
