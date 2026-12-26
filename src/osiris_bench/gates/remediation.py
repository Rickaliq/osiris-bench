"""Deterministic failure classifier and bounded remediation proposer."""

from __future__ import annotations

from typing import Any


def classify_failure(
    postflight_verdict: dict[str, Any],
    probe_results: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Classify a non-VERIFIED run into a durable failure category."""
    reasons = [str(r) for r in (postflight_verdict.get("reasons") or []) if r]
    probes = list(probe_results or [])
    err_blob = " | ".join(
        [*(str(p.get("error") or "") for p in probes if p.get("error")), *reasons]
    ).lower()

    if any(tok in err_blob for tok in ("out of memory", "oom", "cudamalloc", "not enough memory", "vram")):
        return "insufficient_vram", reasons[0] if reasons else "OOM / VRAM exhaustion"
    if any(tok in err_blob for tok in ("timeout", "timed out", "connection refused", "unreachable")):
        return "timeout_or_unreachable", reasons[0] if reasons else "Endpoint timeout or unreachable"
    if any(p.get("finish_reason") == "length" for p in probes):
        return "truncated_length", "One or more probes hit max_tokens"

    checks = postflight_verdict.get("checks") or {}
    if (checks.get("applied_config_conformance") or {}).get("status") in {"FAILED", "APPLIED_UNVERIFIED"}:
        return "applied_config_conformance", reasons[0] if reasons else "Applied config not verified"
    if (checks.get("repetition_stability") or {}).get("status") == "FAILED":
        return "repetition_stability", reasons[0] if reasons else "Decode TPS or CV outside SLA"
    if (checks.get("first_pass_grading") or {}).get("status") == "FAILED":
        return "accuracy_below_sla", reasons[0] if reasons else "First-pass accuracy below SLA"
    return "unknown_failure", reasons[0] if reasons else str(postflight_verdict.get("verdict") or "failed")


def propose_remediation(
    *,
    settings: dict[str, Any],
    postflight_verdict: dict[str, Any],
    probe_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Return a single bounded override proposal for retryable failures."""
    if postflight_verdict.get("verdict") == "VERIFIED":
        return None
    cls, reason = classify_failure(postflight_verdict, probe_results)
    if cls == "insufficient_vram":
        overrides: dict[str, Any] = {}
        if str(settings.get("cache_type_v") or "").lower() != "q4_0":
            overrides["cache_type_v"] = "q4_0"
        elif int(settings.get("batch_size") or 512) > 256:
            overrides["batch_size"] = 256
            overrides["ubatch_size"] = 128
        elif int(settings.get("ctx_size") or 16384) > 8192:
            overrides["ctx_size"] = max(8192, int(settings["ctx_size"]) // 2)
        return {"retryable": bool(overrides), "classification": cls, "reason": reason, "overrides": overrides}
    if cls == "truncated_length":
        return {"retryable": True, "classification": cls, "reason": reason, "overrides": {"max_tokens_multiplier": 2}}
    return {"retryable": False, "classification": cls, "reason": reason, "overrides": {}}
