"""Fail-closed 6-Axis 0-GPU Pre-Flight Review Gate for Osiris Bench."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from osiris_bench.adapters.openai_compat import is_openai_hosted_url
from osiris_bench.constants import (
    DROP_VALUE,
    EVAL_LAYERS,
    SCHEMA_PREFLIGHT,
    TOOL_PROTOCOLS,
    TOOL_SURFACES,
    canonical_sha256,
    compute_settings_hash,
    normalize_eval_axis,
    normalize_nudge_config,
    sanitize_public_value,
    utc_now,
)
from osiris_bench.hardware.probe import detect_hardware
from osiris_bench.packs.registry import load_probe_pack, resolve_role_spec

STRICT_REQUIRED_AXES = ("ctx_size", "cache_type_k", "cache_type_v", "flash_attn", "batch_size", "ubatch_size")
_RESOLVED_SUMMARY_SCALAR_KEYS = (
    "family_id",
    "family_display_name",
    "is_moe",
    "params_b",
    "quantization",
    "supports_thinking",
)


def sanitize_resolved_config(resolved: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a compact, secret-free, JSON-safe provenance summary of resolved config."""
    if not isinstance(resolved, dict) or not resolved:
        return None
    summary: dict[str, Any] = {}
    for key in _RESOLVED_SUMMARY_SCALAR_KEYS:
        if key in resolved:
            val = sanitize_public_value(resolved[key], max_depth=2, max_items=32, max_str=256)
            if val is not DROP_VALUE:
                summary[key] = val
    for key in ("provenance", "advisories", "vram_fit", "config_origin_counts"):
        if key in resolved:
            val = sanitize_public_value(resolved[key], max_depth=4, max_items=64, max_str=512)
            if val is not DROP_VALUE:
                summary[key] = val
    return summary or None


def detect_live_managed_fit(runtime_obs: dict[str, Any] | None) -> bool:
    """Return True when live non-synthetic runtime metadata shows server-managed --fit offload."""
    if not isinstance(runtime_obs, dict) or not runtime_obs:
        return False
    props = runtime_obs.get("server_props") if isinstance(runtime_obs.get("server_props"), dict) else {}
    source = str(
        runtime_obs.get("source")
        or runtime_obs.get("resolution_source")
        or props.get("source")
        or ""
    ).strip().lower()
    if source == "synthetic" or props.get("synthetic") is True:
        return False
    has_live_props = bool(props)
    has_live_source = source in {"live", "launched_argv", "process_argv", "runtime_config"}
    if not has_live_props and not has_live_source:
        if runtime_obs.get("declared_fit") is True and runtime_obs.get("ready") is False:
            return True
        return False
    argv = runtime_obs.get("argv")
    if isinstance(argv, (list, tuple)):
        tokens = [str(tok) for tok in argv]
    else:
        tokens = str(runtime_obs.get("cli_args") or "").split()
    for idx, tok in enumerate(tokens):
        if tok == "--fit" and idx + 1 < len(tokens):
            return tokens[idx + 1].strip().lower() in {"on", "true", "1", "auto"}
        if tok.startswith("--fit="):
            return tok.split("=", 1)[1].strip().lower() in {"on", "true", "1", "auto"}
    if runtime_obs.get("declared_fit") is True:
        return True
    return False


@dataclass
class PreflightRequest:
    model_id: str
    runtime_id: str
    role_id: str
    mode: str = "remote"  # "strict" | "remote"
    base_url: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    vram_fit: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] | None = None
    probe_pack_ids: list[str] = field(default_factory=list)
    repetitions: int = 1
    warmups: int = 1
    index_store: Any | None = None
    api_key_env: str = "OPENAI_API_KEY"
    resolved_config: dict[str, Any] | None = None
    runtime_managed_fit: bool = False
    eval_layer: str | None = None
    tool_surface: str | None = None
    tool_protocol: str | None = None
    harness_id: str | None = None
    harness_version: str | None = None
    harness_config_sha256: str | None = None
    isolation_mode: str | None = None
    layer_preset: str | None = None
    available_presets: list[str] | None = None
    config_profile_id: str | None = None
    config_profile_sha256: str | None = None
    nudge_policy: str | None = None
    nudge_retries: int | None = None
    nudge_feedback_level: str | None = None
    nudge_feedback_schedule: str | list[str] | tuple[str, ...] | None = None
    runtime_contract: dict[str, Any] | None = None
    model_limitations: dict[str, Any] | None = None
    allow_setting_skew: bool = False
    promotion_eligible: bool = False
    turn1_fingerprint: str | None = None
    loaded_packs: list[dict[str, Any]] | None = None


def _effective_slot_context(settings: dict[str, Any]) -> tuple[int | None, int | None]:
    """Return ``(parallel, ctx_per_slot)`` derived from effective settings."""
    raw_par = settings.get("parallel")
    parallel: int | None = None
    if isinstance(raw_par, int) and not isinstance(raw_par, bool) and raw_par > 0:
        parallel = raw_par
    raw_cps = settings.get("ctx_per_slot")
    if isinstance(raw_cps, int) and not isinstance(raw_cps, bool) and raw_cps > 0:
        return parallel, raw_cps
    raw_ctx = settings.get("ctx_size")
    if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0:
        par = parallel if parallel is not None else 1
        return par, raw_ctx // par
    return parallel, None


def _resolve_model_limitation(
    model_limitations: dict[str, Any] | None,
    model_id: str,
) -> dict[str, Any]:
    if not isinstance(model_limitations, dict) or not model_limitations:
        return {}
    # Allow either flat limitation dict or per-model mapping.
    nested = model_limitations.get(model_id)
    if isinstance(nested, dict):
        return nested
    if any(k in model_limitations for k in ("max_ctx_per_slot", "max_output_tokens", "limitation_reason", "parallel")):
        return model_limitations
    return {}


def _issue(axis: str, code: str, message: str, *, severity: str = "block") -> dict[str, Any]:
    return {"axis": axis, "code": code, "message": message, "severity": severity}


def run_preflight(req: PreflightRequest) -> dict[str, Any]:
    """Run all 6 0-GPU preflight axes and return a hash-pinned dossier."""
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    axes: dict[str, dict[str, Any]] = {}

    # Axis 0: Explicit launch selection
    sel_ok = bool(req.model_id and req.runtime_id and req.role_id and req.mode in {"strict", "remote"})
    if not req.model_id:
        blockers.append(_issue("selection", "missing_model", "model_id is required"))
    if not req.runtime_id:
        blockers.append(_issue("selection", "missing_runtime", "runtime_id is required"))
    if req.mode not in {"strict", "remote"}:
        blockers.append(_issue("selection", "invalid_mode", f"mode must be 'strict' or 'remote', got {req.mode!r}"))
    eval_ctx: dict[str, Any] = {}
    try:
        eval_ctx["eval_layer"] = normalize_eval_axis(req.eval_layer, EVAL_LAYERS, "eval_layer", default="unspecified")
        eval_ctx["tool_surface"] = normalize_eval_axis(req.tool_surface, TOOL_SURFACES, "tool_surface", default="unspecified")
        eval_ctx["tool_protocol"] = normalize_eval_axis(req.tool_protocol, TOOL_PROTOCOLS, "tool_protocol", default="unspecified")
    except ValueError as exc:
        sel_ok = False
        blockers.append(_issue("selection", "invalid_eval_context", str(exc)))
    if req.harness_id is not None:
        clean_harness = str(req.harness_id).strip() or "none"
        eval_ctx["harness_id"] = clean_harness
        if eval_ctx.get("eval_layer") == "bare_model" and clean_harness.lower() != "none":
            sel_ok = False
            blockers.append(
                _issue(
                    "selection",
                    "bare_model_disallows_harness",
                    f"eval_layer='bare_model' cannot declare non-none harness_id={clean_harness!r}",
                )
            )
    elif eval_ctx.get("eval_layer") == "bare_model":
        eval_ctx["harness_id"] = "none"
    if req.turn1_fingerprint:
        eval_ctx["turn1_fingerprint"] = str(req.turn1_fingerprint).strip()
    if req.harness_version:
        eval_ctx["harness_version"] = str(req.harness_version).strip()
    if req.harness_config_sha256:
        eval_ctx["harness_config_sha256"] = str(req.harness_config_sha256).strip()
    if req.isolation_mode:
        eval_ctx["isolation_mode"] = str(req.isolation_mode).strip()
    if req.config_profile_id:
        eval_ctx["config_profile_id"] = str(req.config_profile_id).strip()
    if req.config_profile_sha256:
        eval_ctx["config_profile_sha256"] = str(req.config_profile_sha256).strip()
    if req.layer_preset:
        clean_preset = str(req.layer_preset).strip()
        eval_ctx["layer_preset"] = clean_preset
        if req.available_presets:
            allowed_presets = [str(p).strip() for p in req.available_presets if str(p).strip()]
            if allowed_presets and clean_preset.lower() not in {p.lower() for p in allowed_presets}:
                sel_ok = False
                blockers.append(
                    _issue(
                        "selection",
                        "invalid_layer_preset",
                        f"Unknown layer_preset {clean_preset!r}; runtime advertises {allowed_presets}",
                    )
                )
    try:
        eff_nudge_policy, eff_nudge_retries = normalize_nudge_config(req.nudge_policy, req.nudge_retries)
        eval_ctx["nudge_policy"] = eff_nudge_policy
        eval_ctx["nudge_retries_max"] = eff_nudge_retries
    except ValueError as exc:
        sel_ok = False
        code = "invalid_nudge_policy" if "nudge_policy" in str(exc) else "invalid_nudge_retries"
        blockers.append(_issue("selection", code, str(exc)))
        eval_ctx["nudge_policy"] = str(req.nudge_policy or "none")
        eval_ctx["nudge_retries_max"] = 0
    if req.nudge_feedback_schedule is not None:
        from osiris_bench.constants import normalize_nudge_feedback_schedule

        try:
            eff_sched = normalize_nudge_feedback_schedule(req.nudge_feedback_schedule)
            if eff_sched:
                eval_ctx["nudge_feedback_schedule"] = eff_sched
        except ValueError as exc:
            sel_ok = False
            msg = str(exc)
            code = "prohibited_assistance_level" if "Prohibited" in msg else "invalid_nudge_feedback_schedule"
            blockers.append(_issue("selection", code, msg))
    if req.nudge_feedback_level is not None or int(eval_ctx.get("nudge_retries_max") or 0) > 0:
        from osiris_bench.constants import normalize_nudge_feedback_level

        try:
            fallback_lvl = (
                req.nudge_feedback_level
                if req.nudge_feedback_level is not None
                else (eval_ctx.get("nudge_feedback_schedule") or [None])[0]
            )
            eval_ctx["nudge_feedback_level"] = normalize_nudge_feedback_level(fallback_lvl)
        except ValueError as exc:
            sel_ok = False
            msg = str(exc)
            code = "prohibited_assistance_level" if "Prohibited" in msg else "invalid_nudge_feedback_level"
            blockers.append(_issue("selection", code, msg))
    axes["selection"] = {"status": "PASS" if sel_ok else "BLOCK"}

    # Axis 1: Hardware & runtime identity
    hw = req.hardware or detect_hardware()
    if req.runtime_id.endswith("_cli"):
        hw_sig = "remote-cli-harness"
    elif req.runtime_id == "openai_compat" and is_openai_hosted_url(req.base_url):
        hw_sig = "remote-openai-api"
    else:
        resolved_hw = (
            str(req.resolved_config.get("hardware_signature") or "").strip()
            if isinstance(req.resolved_config, dict)
            else ""
        )
        hw_sig = resolved_hw or str(hw.get("hardware_signature") or "unknown")
    if req.mode == "strict" and (req.runtime_id == "openai_compat" or req.runtime_id.endswith("_cli")):
        blockers.append(
            _issue(
                "identity",
                "strict_requires_conformance_runtime",
                "strict mode requires a runtime exposing applied-config metadata (e.g. llama_server) or use --mode remote",
            )
        )
    if (
        req.runtime_id == "openai_compat"
        and is_openai_hosted_url(req.base_url)
        and req.api_key_env
        and not os.environ.get(req.api_key_env)
    ):
        warnings.append(
            _issue(
                "identity",
                "missing_api_key_env",
                f"Environment variable {req.api_key_env!r} is not set for hosted OpenAI API endpoint",
                severity="warn",
            )
        )
    axes["identity"] = {
        "status": "PASS" if not any(b["axis"] == "identity" for b in blockers) else "BLOCK",
        "hardware_signature": hw_sig,
        "runtime_id": req.runtime_id,
        "mode": req.mode,
    }

    # Axis 2: Parameter completeness
    missing_axes: list[str] = []
    if req.mode == "strict":
        for ax in STRICT_REQUIRED_AXES:
            if req.settings.get(ax) is None:
                missing_axes.append(ax)
        if missing_axes:
            blockers.append(
                _issue("parameters", "missing_required_axes", f"Strict mode missing parameter axes: {missing_axes}")
            )
    eff_parallel, eff_ctx_per_slot = _effective_slot_context(req.settings)
    axes["parameters"] = {
        "status": "PASS" if not missing_axes else "BLOCK",
        "missing_axes": missing_axes,
        "settings_hash": compute_settings_hash(req.settings),
        **({"parallel": eff_parallel} if eff_parallel is not None else {}),
        **({"ctx_per_slot": eff_ctx_per_slot} if eff_ctx_per_slot is not None else {}),
    }

    # Axis 3: Policy / setting sanity + test-driven runtime_contract parity
    ctx_val = req.settings.get("ctx_size")
    role_spec = resolve_role_spec(req.role_id)
    min_ctx = int((role_spec.get("slas") or {}).get("min_ctx") or 0)
    if req.mode == "strict" and isinstance(ctx_val, int) and ctx_val < min_ctx:
        blockers.append(
            _issue("policy", "ctx_below_role_sla", f"ctx_size ({ctx_val}) < role '{req.role_id}' min_ctx ({min_ctx})")
        )
    contract = req.runtime_contract if isinstance(req.runtime_contract, dict) else {}
    limitation = _resolve_model_limitation(req.model_limitations, req.model_id)
    limitation_reason = str(limitation.get("limitation_reason") or "").strip()
    limitation_skew: list[dict[str, Any]] = []
    setting_skew: list[dict[str, Any]] = []
    out_of_envelope = False
    if contract or req.promotion_eligible:
        req_warmups = int(contract.get("warmups") if contract.get("warmups") is not None else 1)
        if int(req.warmups) < req_warmups:
            msg = f"warmups ({req.warmups}) < required minimum ({req_warmups}) for parity/promotion-eligible run"
            if req.allow_setting_skew:
                warnings.append(_issue("policy", "insufficient_warmups", msg, severity="warn"))
                setting_skew.append({"field": "warmups", "contract": req_warmups, "effective": int(req.warmups)})
            else:
                blockers.append(_issue("policy", "insufficient_warmups", msg))
    if contract:
        c_cps = contract.get("ctx_per_slot")
        if isinstance(c_cps, int) and not isinstance(c_cps, bool) and c_cps > 0:
            if eff_ctx_per_slot is None:
                if req.allow_setting_skew:
                    setting_skew.append({"field": "ctx_per_slot", "contract": c_cps, "effective": None})
                    warnings.append(
                        _issue(
                            "policy",
                            "runtime_contract_unobserved",
                            f"ctx_per_slot unobserved against contract ({c_cps}); allowed via --allow-setting-skew",
                            severity="warn",
                        )
                    )
                else:
                    blockers.append(
                        _issue(
                            "policy",
                            "runtime_contract_ctx_per_slot_unobserved",
                            f"Effective ctx_per_slot is unobserved; cannot satisfy runtime_contract.ctx_per_slot ({c_cps})",
                        )
                    )
            elif eff_ctx_per_slot != c_cps:
                max_lim_cps = limitation.get("max_ctx_per_slot")
                if (
                    isinstance(max_lim_cps, int)
                    and not isinstance(max_lim_cps, bool)
                    and max_lim_cps < c_cps
                    and eff_ctx_per_slot <= max_lim_cps
                    and limitation_reason
                ):
                    out_of_envelope = True
                    entry = {
                        "field": "ctx_per_slot",
                        "contract": c_cps,
                        "effective": eff_ctx_per_slot,
                        "max_ctx_per_slot": max_lim_cps,
                        "limitation_reason": limitation_reason,
                    }
                    limitation_skew.append(entry)
                    warnings.append(
                        _issue(
                            "policy",
                            "runtime_contract_limitation_skew",
                            f"ctx_per_slot ({eff_ctx_per_slot}) != contract ({c_cps}); covered by declared limitation: {limitation_reason}",
                            severity="warn",
                        )
                    )
                elif req.allow_setting_skew:
                    setting_skew.append({"field": "ctx_per_slot", "contract": c_cps, "effective": eff_ctx_per_slot})
                    warnings.append(
                        _issue(
                            "policy",
                            "runtime_contract_setting_skew",
                            f"ctx_per_slot ({eff_ctx_per_slot}) != contract ({c_cps}); allowed via --allow-setting-skew",
                            severity="warn",
                        )
                    )
                else:
                    blockers.append(
                        _issue(
                            "policy",
                            "runtime_contract_ctx_per_slot_mismatch",
                            f"Effective ctx_per_slot ({eff_ctx_per_slot}) != runtime_contract.ctx_per_slot ({c_cps})",
                        )
                    )
        c_par = contract.get("parallel")
        if isinstance(c_par, int) and not isinstance(c_par, bool) and c_par > 0:
            if eff_parallel is None:
                if req.allow_setting_skew:
                    setting_skew.append({"field": "parallel", "contract": c_par, "effective": None})
                    warnings.append(
                        _issue(
                            "policy",
                            "runtime_contract_unobserved",
                            f"parallel unobserved against contract ({c_par}); allowed via --allow-setting-skew",
                            severity="warn",
                        )
                    )
                else:
                    blockers.append(
                        _issue(
                            "policy",
                            "runtime_contract_parallel_unobserved",
                            f"Effective parallel is unobserved; cannot satisfy runtime_contract.parallel ({c_par})",
                        )
                    )
            elif eff_parallel != c_par:
                lim_par = limitation.get("parallel")
                if (
                    isinstance(lim_par, int)
                    and not isinstance(lim_par, bool)
                    and eff_parallel == lim_par
                    and limitation_reason
                ):
                    out_of_envelope = True
                    limitation_skew.append(
                        {
                            "field": "parallel",
                            "contract": c_par,
                            "effective": eff_parallel,
                            "limitation_reason": limitation_reason,
                        }
                    )
                    warnings.append(
                        _issue(
                            "policy",
                            "runtime_contract_limitation_skew",
                            f"parallel ({eff_parallel}) != contract ({c_par}); covered by declared limitation: {limitation_reason}",
                            severity="warn",
                        )
                    )
                elif req.allow_setting_skew:
                    setting_skew.append({"field": "parallel", "contract": c_par, "effective": eff_parallel})
                    warnings.append(
                        _issue(
                            "policy",
                            "runtime_contract_setting_skew",
                            f"parallel ({eff_parallel}) != contract ({c_par}); allowed via --allow-setting-skew",
                            severity="warn",
                        )
                    )
                else:
                    blockers.append(
                        _issue(
                            "policy",
                            "runtime_contract_parallel_mismatch",
                            f"Effective parallel ({eff_parallel}) != runtime_contract.parallel ({c_par})",
                        )
                    )
        for float_key in ("temperature", "top_p"):
            c_val = contract.get(float_key)
            if not (isinstance(c_val, (int, float)) and not isinstance(c_val, bool)):
                continue
            e_val = req.settings.get(float_key)
            if not (isinstance(e_val, (int, float)) and not isinstance(e_val, bool)):
                if req.allow_setting_skew:
                    setting_skew.append({"field": float_key, "contract": float(c_val), "effective": None})
                    warnings.append(
                        _issue(
                            "policy",
                            "runtime_contract_unobserved",
                            f"{float_key} unobserved against contract ({c_val}); allowed via --allow-setting-skew",
                            severity="warn",
                        )
                    )
                else:
                    blockers.append(
                        _issue(
                            "policy",
                            "runtime_contract_param_unobserved",
                            f"Effective {float_key} is unobserved; cannot satisfy runtime_contract.{float_key} ({c_val})",
                        )
                    )
            elif abs(float(e_val) - float(c_val)) > 1e-6:
                if req.allow_setting_skew:
                    setting_skew.append({"field": float_key, "contract": float(c_val), "effective": float(e_val)})
                    warnings.append(
                        _issue(
                            "policy",
                            "runtime_contract_setting_skew",
                            f"{float_key} ({e_val}) != contract ({c_val}); allowed via --allow-setting-skew",
                            severity="warn",
                        )
                    )
                else:
                    blockers.append(
                        _issue(
                            "policy",
                            "runtime_contract_param_mismatch",
                            f"Effective {float_key} ({e_val}) != runtime_contract.{float_key} ({c_val})",
                        )
                    )
        for timeout_key in ("max_turn_wall_s", "stream_idle_timeout_s"):
            tv = contract.get(timeout_key)
            if tv is not None and (not isinstance(tv, (int, float)) or isinstance(tv, bool) or float(tv) <= 0):
                blockers.append(
                    _issue(
                        "policy",
                        "invalid_runtime_contract_timeout",
                        f"runtime_contract.{timeout_key} must be > 0, got {tv!r}",
                    )
                )
        raw_tp = contract.get("thinking_policy")
        if raw_tp is not None:
            tp_clean = str(raw_tp).strip().lower()
            if tp_clean not in {"on", "off", "auto", "default", "unspecified"}:
                blockers.append(
                    _issue(
                        "policy",
                        "invalid_runtime_contract_thinking_policy",
                        f"Invalid runtime_contract.thinking_policy {raw_tp!r}",
                    )
                )
    raw_mmt = req.settings.get("min_max_tokens")
    if isinstance(raw_mmt, (int, float)) and not isinstance(raw_mmt, bool) and int(raw_mmt) > 0:
        mmt = int(raw_mmt)
        if eff_ctx_per_slot is not None and mmt >= eff_ctx_per_slot:
            blockers.append(
                _issue(
                    "policy",
                    "min_max_tokens_exceeds_ctx_per_slot",
                    f"min_max_tokens ({mmt}) >= effective ctx_per_slot ({eff_ctx_per_slot})",
                )
            )
        lim_mo = limitation.get("max_output_tokens") or req.settings.get("max_output_tokens")
        if isinstance(lim_mo, int) and not isinstance(lim_mo, bool) and lim_mo > 0 and mmt > lim_mo:
            blockers.append(
                _issue(
                    "policy",
                    "min_max_tokens_exceeds_max_output_tokens",
                    f"min_max_tokens ({mmt}) > max_output_tokens ({lim_mo})",
                )
            )
    policy_axis: dict[str, Any] = {
        "status": "PASS" if not any(b["axis"] == "policy" for b in blockers) else "BLOCK",
    }
    if contract:
        policy_axis["runtime_contract"] = dict(contract)
    if limitation_skew:
        policy_axis["limitation_skew"] = limitation_skew
    if setting_skew:
        policy_axis["setting_skew"] = setting_skew
    if out_of_envelope:
        policy_axis["out_of_envelope"] = True
    axes["policy"] = policy_axis

    # Axis 4: Hardware fit (skipped with advisory in remote mode; live managed --fit downgrades heuristic block)
    vram_fits = req.vram_fit.get("fits", True)
    if req.mode == "strict" and not vram_fits:
        if req.runtime_managed_fit:
            warnings.append(
                _issue(
                    "hardware_fit",
                    "heuristic_vram_bypassed_live_managed_fit",
                    f"Heuristic VRAM estimate ({req.vram_fit.get('required_gib')} GiB) exceeds usable "
                    f"({req.vram_fit.get('usable_vram_gib')} GiB), but live non-synthetic server reports --fit managed offload",
                    severity="warn",
                )
            )
        else:
            blockers.append(
                _issue(
                    "hardware_fit",
                    "insufficient_vram",
                    f"Estimated VRAM required ({req.vram_fit.get('required_gib')} GiB) exceeds usable ({req.vram_fit.get('usable_vram_gib')} GiB)",
                )
            )
    elif req.mode == "remote" and not vram_fits:
        warnings.append(_issue("hardware_fit", "remote_vram_advisory", "Local VRAM check does not fit; ignored in remote mode", severity="warn"))
    axes["hardware_fit"] = {
        "status": "PASS" if not any(b["axis"] == "hardware_fit" for b in blockers) else "BLOCK",
        "vram_fit": req.vram_fit,
        **({"runtime_managed_fit": True} if req.runtime_managed_fit else {}),
    }

    # Axis 5: Role-to-probe coverage & rubric hash integrity
    pack_ids = req.probe_pack_ids or list(role_spec.get("probe_packs") or [])
    loaded_packs: list[dict[str, Any]] = []
    covered_caps: set[str] = set()
    if req.loaded_packs is not None and len(req.loaded_packs) > 0:
        loaded_packs = list(req.loaded_packs)
        for pack in loaded_packs:
            covered_caps.update(pack.get("covers_capabilities") or [])
    else:
        for pid in pack_ids:
            try:
                pack = load_probe_pack(pid)
                loaded_packs.append(pack)
                covered_caps.update(pack.get("covers_capabilities") or [])
            except Exception as exc:
                blockers.append(_issue("coverage", "invalid_probe_pack", f"Probe pack {pid!r} failed validation: {exc}"))
    required_caps = set(role_spec.get("required_capabilities") or [])
    uncovered = sorted(required_caps - covered_caps)
    if uncovered:
        blockers.append(_issue("coverage", "uncovered_capabilities", f"Role '{req.role_id}' missing probe coverage for: {uncovered}"))
    axes["coverage"] = {
        "status": "PASS" if not uncovered and not any(b["axis"] == "coverage" for b in blockers) else "BLOCK",
        "pack_ids": [p["pack_id"] for p in loaded_packs],
        "covered_capabilities": sorted(covered_caps),
        "uncovered_capabilities": uncovered,
    }

    # Axis 6: Existing verified evidence cache check (full stratum + hash key)
    settings_hash = compute_settings_hash(req.settings)
    from osiris_bench.scoring.calibration import compute_pack_set_hash

    pack_set_hash = compute_pack_set_hash([p["pack_id"] for p in loaded_packs]) if loaded_packs else None
    cache_hit = None
    if req.index_store is not None and hasattr(req.index_store, "find_cached_run"):
        try:
            cache_hit = req.index_store.find_cached_run(
                req.model_id,
                req.runtime_id,
                hw_sig,
                req.role_id,
                settings_hash,
                eval_layer=eval_ctx.get("eval_layer"),
                tool_surface=eval_ctx.get("tool_surface"),
                tool_protocol=eval_ctx.get("tool_protocol"),
                harness_id=eval_ctx.get("harness_id"),
                harness_version=eval_ctx.get("harness_version"),
                layer_preset=eval_ctx.get("layer_preset"),
                nudge_policy=eval_ctx.get("nudge_policy"),
                nudge_retries_max=eval_ctx.get("nudge_retries_max"),
                nudge_feedback_level=eval_ctx.get("nudge_feedback_level"),
                nudge_feedback_schedule=eval_ctx.get("nudge_feedback_schedule"),
                pack_set_hash=pack_set_hash,
                config_profile_sha256=eval_ctx.get("config_profile_sha256"),
            )
        except TypeError:
            cache_hit = req.index_store.find_cached_run(req.model_id, req.runtime_id, hw_sig, req.role_id, settings_hash)
    axes["evidence_reuse"] = {"status": "PASS", "cache_hit": cache_hit is not None, "cached_run": cache_hit}

    target_key = f"{req.model_id}|{req.runtime_id}|{hw_sig}|{req.role_id}|{settings_hash}"
    core: dict[str, Any] = {
        "schema_version": SCHEMA_PREFLIGHT,
        "generated_at": utc_now(),
        "status": "PASS" if not blockers else "BLOCK",
        "mode": req.mode,
        "selection": {
            "model_id": req.model_id,
            "runtime_id": req.runtime_id,
            "role_id": req.role_id,
            "base_url": req.base_url,
            "warmups": int(req.warmups),
            "repetitions": max(1, int(req.repetitions)),
        },
        "target": {
            "target_key": target_key,
            "model_id": req.model_id,
            "runtime_id": req.runtime_id,
            "hardware_signature": hw_sig,
            "settings": dict(req.settings),
            "settings_hash": settings_hash,
            **({"eval_context": eval_ctx} if eval_ctx else {}),
        },
        "role_spec": role_spec,
        "probe_pack_ids": [p["pack_id"] for p in loaded_packs],
        "probe_pack_hashes": {p["pack_id"]: canonical_sha256(p) for p in loaded_packs},
        "axes": axes,
        "blockers": blockers,
        "warnings": warnings,
        **({"limitation_skew": limitation_skew} if limitation_skew else {}),
        **({"setting_skew": setting_skew} if setting_skew else {}),
        **({"out_of_envelope": True} if out_of_envelope else {}),
    }
    resolved_summary = sanitize_resolved_config(req.resolved_config)
    if resolved_summary is not None:
        core["resolved_config"] = resolved_summary
    core["dossier_sha256"] = canonical_sha256(core)
    return core
