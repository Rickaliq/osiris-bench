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


def _check_first_pass_grading(
    role_spec: dict[str, Any],
    probe_results: list[dict[str, Any]],
) -> tuple[dict[str, Any], float | None, float | None]:
    warm = [r for r in probe_results if r.get("phase", "warm") != "warmup"]
    if not warm:
        return {"status": "FAILED", "errors": ["No measured (non-warmup) probe results recorded"]}, None, None
    errors: list[str] = []
    truncated = sum(1 for r in warm if r.get("finish_reason") == "length")
    first_ok = sum(1 for r in warm if r.get("first_pass_ok") is True)
    rec_ok = sum(1 for r in warm if r.get("recovered_ok") is True or r.get("first_pass_ok") is True)
    fpa = round(first_ok / len(warm), 4)
    rca = round(rec_ok / len(warm), 4)
    min_acc = float((role_spec.get("slas") or {}).get("first_pass_accuracy_min", 1.0))
    if fpa < min_acc:
        errors.append(f"first_pass_accuracy ({fpa:.4f}) < role SLA ({min_acc:.4f})")
    if truncated > 0:
        errors.append(f"{truncated} measured probe(s) truncated at max_tokens (finish_reason='length')")
    return (
        {
            "status": "FAILED" if errors else "VERIFIED",
            "measured_count": len(warm),
            "first_pass_ok_count": first_ok,
            "truncated_count": truncated,
            "first_pass_accuracy": fpa,
            "recovered_accuracy": rca,
            "recovery_attempted": any(
                r.get("recovered_ok") is not None and r.get("recovered_ok") != r.get("first_pass_ok")
                for r in warm
            ),
            "errors": errors,
        },
        fpa,
        rca,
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

    return {
        "status": "FAILED" if errors else "VERIFIED",
        "warmups_excluded": len(warmups),
        "measured_tps_count": len(tps_vals),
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

    c1 = _check_telemetry_integrity(telemetry or {})
    adapter_fn = get_conformance_adapter(runtime_id)
    c2 = adapter_fn(target.get("settings") or {}, runtime_obs or {})
    c3, fpa, rca = _check_first_pass_grading(role_spec, probe_results)
    c4 = _check_repetition_stability(role_spec, probe_results)
    c5 = _check_teardown_settle(teardown)
    c6 = _check_layer_isolation(target, runtime_obs or {})
    harness_lift = round(rca - fpa, 4) if (isinstance(fpa, float) and isinstance(rca, float)) else None

    reasons: list[str] = []
    for chk in (c1, c3, c4, c5, c6):
        reasons.extend(chk.get("errors") or [])
    if mode != "remote" or c2.get("status") == "FAILED":
        reasons.extend(c2.get("mismatches") or [])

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
        eval_ctx = target.get("eval_context") if isinstance(target.get("eval_context"), dict) else {}
        declared_layer = str(eval_ctx.get("eval_layer") or "unspecified").strip().lower()
        verdict = "VERIFIED"
        promotion_eligible = declared_layer in {"bare_model", "unspecified", ""}

    return {
        "schema_version": SCHEMA_POSTFLIGHT,
        "generated_at": utc_now(),
        "dossier_sha256": str(dossier.get("dossier_sha256") or ""),
        "target_key": str(target.get("target_key") or ""),
        "mode": mode,
        "verdict": verdict,
        "promotion_eligible": promotion_eligible,
        "first_pass_accuracy": fpa,
        "recovered_accuracy": rca,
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
