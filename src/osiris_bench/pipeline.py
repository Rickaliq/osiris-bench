"""End-to-end Osiris Bench pipeline orchestrator (preflight -> run -> grade -> postflight -> receipt -> index)."""

from __future__ import annotations

import inspect
import json
import logging
import math
from pathlib import Path
from typing import Any

from osiris_bench.config.resolver import EffectiveConfigResolver, extract_runtime_declared_settings
from osiris_bench.config.schema import compute_config_profile_sha256, compute_turn1_fingerprint
from osiris_bench.constants import (
    DEFAULT_NUDGE_FEEDBACK_LEVEL,
    SCHEMA_ABLATION,
    normalize_nudge_feedback_level,
    normalize_nudge_feedback_schedule,
    safe_id,
    utc_stamp,
)
from osiris_bench.gates.postflight import (
    classify_model_disposition,
    classify_probe_outcome,
    verify_postflight,
)
from osiris_bench.gates.preflight import PreflightRequest, detect_live_managed_fit, run_preflight
from osiris_bench.gates.remediation import propose_remediation
from osiris_bench.hardware.probe import detect_hardware
from osiris_bench.nudge_runner import count_item_flip_regressions, run_nudge_retries, run_pushback_check
from osiris_bench.packs.registry import load_probe_pack
from osiris_bench.plugins import discover_runtime_adapters
from osiris_bench.receipts import turn1_snapshot
from osiris_bench.receipts.bundle import write_receipt_bundle
from osiris_bench.scoring.calibration import compute_paired_ablation
from osiris_bench.scoring.graders import grade_probe_with_receipts
from osiris_bench.store.index import DEFAULT_INDEX_DB, IndexStore, default_runs_dir
from osiris_bench.tool_loop import run_tool_loop

logger = logging.getLogger(__name__)


_IMAGE_PART_EST_TOKENS = 256
_IMAGE_HIGH_DETAIL_EST_TOKENS = 1024


def _estimate_prompt_tokens(payload: dict[str, Any]) -> int:
    """Deterministic stdlib estimate of prompt tokens including framing and image parts."""
    msgs = payload.get("messages") or []
    tools = payload.get("tools") or []
    chars = 0
    image_tokens = 0
    for msg in msgs:
        if not isinstance(msg, dict):
            chars += len(json.dumps(msg, ensure_ascii=False))
            continue
        content = msg.get("content")
        if isinstance(content, list):
            non_image_parts: list[Any] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") in {"image_url", "input_image"}:
                    img_meta = part.get("image_url") if isinstance(part.get("image_url"), dict) else {}
                    detail = str(img_meta.get("detail") or part.get("detail") or "").strip().lower()
                    image_tokens += (
                        _IMAGE_HIGH_DETAIL_EST_TOKENS if detail == "high" else _IMAGE_PART_EST_TOKENS
                    )
                else:
                    non_image_parts.append(part)
            stripped = {**msg, "content": non_image_parts}
            chars += len(json.dumps(stripped, ensure_ascii=False))
        else:
            chars += len(json.dumps(msg, ensure_ascii=False))
    if tools:
        chars += len(json.dumps(tools, ensure_ascii=False))
    return int(math.ceil(chars / 3.0)) + image_tokens + (4 * len(msgs))


def _deduplicate_pack_probes(packs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Deduplicate probes across packs by ``(probe_id, rubric_sha256)``, preserving first-seen order."""
    seen: dict[tuple[str, str], str] = {}
    deduped_packs: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for pack in packs:
        pack_id = str(pack.get("pack_id") or "")
        kept: list[dict[str, Any]] = []
        for probe in pack.get("probes") or []:
            key = (str(probe.get("probe_id") or ""), str(probe.get("rubric_sha256") or ""))
            if key in seen:
                skipped.append(
                    {
                        "probe_id": key[0],
                        "pack_id": pack_id,
                        "kept_from_pack_id": seen[key],
                    }
                )
                continue
            seen[key] = pack_id
            kept.append(probe)
        if kept:
            deduped_packs.append({**pack, "probes": kept})
    return deduped_packs, skipped


def _resolve_slot_and_output_limits(
    *,
    settings: dict[str, Any],
    runtime_obs: dict[str, Any],
    model_limitations: dict[str, Any] | None,
    model_id: str,
) -> tuple[int | None, int | None]:
    """Return ``(ctx_per_slot, model_max_output_tokens)`` from live obs, settings, and limitations."""
    ctx_per_slot: int | None = None
    for src in (runtime_obs, settings):
        if not isinstance(src, dict):
            continue
        raw_cps = src.get("ctx_per_slot")
        if isinstance(raw_cps, int) and not isinstance(raw_cps, bool) and raw_cps > 0:
            ctx_per_slot = raw_cps
            break
        raw_ctx = src.get("ctx_size")
        if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0:
            raw_par = src.get("parallel")
            par = raw_par if isinstance(raw_par, int) and not isinstance(raw_par, bool) and raw_par > 0 else 1
            ctx_per_slot = raw_ctx // par
            break

    max_out: int | None = None
    lim: dict[str, Any] = {}
    if isinstance(model_limitations, dict):
        nested = model_limitations.get(model_id)
        lim = nested if isinstance(nested, dict) else model_limitations
    for src in (runtime_obs, lim, settings):
        if not isinstance(src, dict):
            continue
        raw_mo = src.get("max_output_tokens")
        if isinstance(raw_mo, int) and not isinstance(raw_mo, bool) and raw_mo > 0:
            max_out = raw_mo
            break
    return ctx_per_slot, max_out


def _apply_output_ceiling(
    payload: dict[str, Any],
    *,
    probe: dict[str, Any],
    eff_min_max_tokens: int,
    ctx_per_slot: int | None,
    model_max_output_tokens: int | None,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Compute effective ``max_tokens`` dynamically unless probe is ``budget_constrained``."""
    out = dict(payload)
    budget_constrained = probe.get("budget_constrained") is True
    est_prompt = _estimate_prompt_tokens(out)
    orig_max_tokens = out.get("max_tokens")
    max_tokens_floored = False
    ceiling_error: str | None = None

    if budget_constrained:
        policy = "budget_constrained"
    elif eff_min_max_tokens > 0:
        if int(orig_max_tokens or 0) < eff_min_max_tokens:
            out["max_tokens"] = eff_min_max_tokens
            max_tokens_floored = True
        policy = "override_floor"
    else:
        out.pop("max_tokens", None)
        if ctx_per_slot is not None and ctx_per_slot > 0:
            margin = 512 if ctx_per_slot >= 4096 else 256
            if est_prompt >= ctx_per_slot:
                ceiling_error = f"prompt_exceeds_ctx_per_slot:{est_prompt}>{ctx_per_slot}"
                policy = "prompt_exceeds_ctx"
            else:
                avail = ctx_per_slot - est_prompt - margin
                if avail < 64:
                    avail = max(16, ctx_per_slot - est_prompt)
                eff_cap = min(model_max_output_tokens, avail) if model_max_output_tokens is not None else avail
                out["max_tokens"] = eff_cap
                policy = "dynamic_ceiling"
        elif model_max_output_tokens is not None:
            out["max_tokens"] = model_max_output_tokens
            policy = "model_max_output_tokens"
        else:
            policy = "unbounded_default"

    meta = {
        "effective_max_tokens": out.get("max_tokens"),
        "max_tokens_floored": max_tokens_floored,
        "max_tokens_policy": policy,
        "budget_constrained": budget_constrained,
        "est_prompt_tokens": est_prompt,
        "ctx_per_slot": ctx_per_slot,
    }
    return out, meta, ceiling_error


def _has_live_runtime_obs(obs: dict[str, Any] | None) -> bool:
    if not isinstance(obs, dict):
        return False
    return bool(
        obs.get("props")
        or obs.get("server_props")
        or obs.get("argv")
        or obs.get("slots")
        or obs.get("server_slots")
    )


def _call_adapter_execute(
    adapter: Any,
    payload: dict[str, Any],
    *,
    turn_wall_timeout_s: float | None = None,
    stream_idle_timeout_s: float | None = None,
) -> Any:
    """Invoke ``adapter.execute_request`` passing timeout kwargs only if accepted."""
    fn = adapter.execute_request
    extra: dict[str, Any] = {}
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if turn_wall_timeout_s is not None and (has_varkw or "turn_wall_timeout_s" in params):
            extra["turn_wall_timeout_s"] = float(turn_wall_timeout_s)
        if stream_idle_timeout_s is not None and (has_varkw or "stream_idle_timeout_s" in params):
            extra["stream_idle_timeout_s"] = float(stream_idle_timeout_s)
    except (TypeError, ValueError):
        pass
    return fn(payload, **extra) if extra else fn(payload)


def _infer_eval_context(
    *,
    runtime_id: str,
    adapter: Any | None,
    adapter_options: dict[str, Any] | None,
    packs: list[dict[str, Any]] | None,
    eval_layer: str | None,
    tool_surface: str | None,
    tool_protocol: str | None,
    harness_id: str | None,
    layer_preset: str | None,
    nudge_retries: int = 0,
) -> dict[str, str | None]:
    """Derive honest default (eval_layer, tool_surface, tool_protocol, harness_id) metadata."""
    opts = adapter_options or {}
    eff_preset = layer_preset or opts.get("layer_preset")
    is_cli = runtime_id.endswith("_cli") or getattr(adapter, "runtime_kind", "") == "cli_harness"
    has_loop = any(
        isinstance(pr.get("tool_loop"), dict)
        for pk in (packs or [])
        for pr in (pk.get("probes") or [])
    )
    has_tools = any(
        bool((pr.get("input") or {}).get("tools"))
        for pk in (packs or [])
        for pr in (pk.get("probes") or [])
    )
    max_tools = max(
        (len((pr.get("input") or {}).get("tools") or []) for pk in (packs or []) for pr in (pk.get("probes") or [])),
        default=0,
    )
    if eval_layer:
        eff_layer = str(eval_layer).strip().lower()
    elif has_loop:
        eff_layer = "agent_harness"
    elif is_cli:
        eff_layer = str(getattr(adapter, "default_eval_layer", "prompt_wrapped"))
    elif eff_preset and str(eff_preset).strip().lower() not in {"benchmark_raw", "raw", "none"}:
        eff_layer = "hooked_runtime"
    else:
        eff_layer = str(getattr(adapter, "default_eval_layer", "bare_model"))

    if tool_protocol:
        eff_proto = str(tool_protocol).strip().lower()
    elif has_loop:
        eff_proto = "live_tool_loop"
    elif is_cli and has_tools:
        eff_proto = "prompt_emulated_tool_call"
    elif has_tools:
        eff_proto = "native_tool_call"
    else:
        eff_proto = "none"

    if tool_surface:
        eff_surface = str(tool_surface).strip().lower()
    elif not has_tools and not has_loop:
        eff_surface = "none"
    elif max_tools == 1:
        eff_surface = "single_cli"
    elif max_tools >= 10:
        eff_surface = "full_mcp"
    else:
        eff_surface = "narrow_tools"

    if harness_id:
        eff_harness = str(harness_id).strip().lower()
    elif is_cli:
        eff_harness = str(getattr(adapter, "default_harness_id", runtime_id))
    elif eff_layer == "bare_model":
        eff_harness = "none"
    else:
        eff_harness = str(getattr(adapter, "default_harness_id", runtime_id if eff_layer != "simple_tools" else "none"))

    return {
        "eval_layer": eff_layer,
        "tool_surface": eff_surface,
        "tool_protocol": eff_proto,
        "harness_id": eff_harness,
        "layer_preset": str(eff_preset).strip() if eff_preset else None,
    }


class OsirisPipeline:
    """Single orchestration entrypoint shared by CLI, Python API, and future UI/MCP layers."""

    def __init__(
        self,
        *,
        runs_dir: Path | str | None = None,
        index_db_path: Path | str = DEFAULT_INDEX_DB,
        resolver: EffectiveConfigResolver | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir) if runs_dir is not None else default_runs_dir()
        self.index_store = IndexStore(index_db_path)
        self.resolver = resolver or EffectiveConfigResolver(index_store=self.index_store)

    def _build_adapter(
        self,
        *,
        runtime_id: str,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        adapter_options: dict[str, Any] | None = None,
    ) -> Any:
        adapters = discover_runtime_adapters()
        cls = adapters.get(runtime_id)
        if cls is None:
            raise ValueError(f"Unknown runtime_id {runtime_id!r}. Available: {sorted(adapters)}")
        kwargs: dict[str, Any] = {
            "base_url": base_url,
            "model": model_id,
            "api_key": api_key,
            "api_key_env": api_key_env,
        }
        if adapter_options:
            kwargs.update({k: v for k, v in adapter_options.items() if v is not None})
        return cls(**kwargs)

    def _build_preflight_kwargs(
        self,
        *,
        model_id: str,
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 1,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        adapter: Any | None = None,
        api_key: str | None = None,
        adapter_options: dict[str, Any] | None = None,
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        tool_protocol: str | None = None,
        harness_id: str | None = None,
        layer_preset: str | None = None,
        config_profile_id: str | None = None,
        config_profile_sha256: str | None = None,
        nudge_policy: str | None = None,
        nudge_retries: int | None = None,
        nudge_feedback_level: str | None = None,
        nudge_feedback_schedule: str | list[str] | tuple[str, ...] | None = None,
        runtime_obs_override: dict[str, Any] | None = None,
        runtime_contract: dict[str, Any] | None = None,
        model_limitations: dict[str, Any] | None = None,
        allow_setting_skew: bool = False,
        promotion_eligible: bool = False,
        turn1_fingerprint: str | None = None,
        loaded_packs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "model_id": model_id,
            "runtime_id": runtime_id,
            "role_id": role_id,
            "mode": mode,
            "base_url": base_url,
            "overrides": overrides,
            "probe_pack_ids": probe_pack_ids,
            "warmups": warmups,
            "repetitions": repetitions,
            "hardware": hardware,
            "api_key_env": api_key_env,
            "adapter": adapter,
            "api_key": api_key,
            "adapter_options": adapter_options,
            "eval_layer": eval_layer,
            "tool_surface": tool_surface,
            "tool_protocol": tool_protocol,
            "harness_id": harness_id,
            "layer_preset": layer_preset,
            "config_profile_id": config_profile_id,
            "config_profile_sha256": config_profile_sha256,
            "nudge_policy": nudge_policy,
            "nudge_retries": nudge_retries,
            "nudge_feedback_level": nudge_feedback_level,
            "nudge_feedback_schedule": nudge_feedback_schedule,
            "runtime_obs_override": runtime_obs_override,
            "runtime_contract": runtime_contract,
            "model_limitations": model_limitations,
            "allow_setting_skew": allow_setting_skew,
            "promotion_eligible": promotion_eligible,
            "turn1_fingerprint": turn1_fingerprint,
            "loaded_packs": loaded_packs,
        }

    def _preflight_with_resolved(
        self,
        *,
        model_id: str,
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 1,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        adapter: Any | None = None,
        api_key: str | None = None,
        adapter_options: dict[str, Any] | None = None,
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        tool_protocol: str | None = None,
        harness_id: str | None = None,
        layer_preset: str | None = None,
        config_profile_id: str | None = None,
        config_profile_sha256: str | None = None,
        nudge_policy: str | None = None,
        nudge_retries: int | None = None,
        nudge_feedback_level: str | None = None,
        nudge_feedback_schedule: str | list[str] | tuple[str, ...] | None = None,
        runtime_obs_override: dict[str, Any] | None = None,
        runtime_contract: dict[str, Any] | None = None,
        model_limitations: dict[str, Any] | None = None,
        allow_setting_skew: bool = False,
        promotion_eligible: bool = False,
        turn1_fingerprint: str | None = None,
        loaded_packs: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        hw = hardware or detect_hardware()
        pre_obs: dict[str, Any] = dict(runtime_obs_override) if isinstance(runtime_obs_override, dict) else {}
        probe_rt = adapter
        if probe_rt is None and runtime_id not in {"openai_compat"} and not runtime_id.endswith("_cli"):
            try:
                cand_rt = self._build_adapter(
                    runtime_id=runtime_id,
                    base_url=base_url,
                    model_id=model_id,
                    api_key=api_key,
                    api_key_env=api_key_env,
                    adapter_options=adapter_options,
                )
                if getattr(cand_rt, "supports_applied_config_probe", False):
                    probe_rt = cand_rt
            except Exception as exc:
                logger.debug("Skipping pre-resolve runtime probe for %r: %s", runtime_id, exc)
        if not pre_obs and probe_rt is not None and getattr(probe_rt, "supports_applied_config_probe", False):
            try:
                pre_obs = probe_rt.observe_runtime_config() or {}
            except Exception as exc:
                logger.debug("Pre-resolve observe_runtime_config failed for %r: %s", runtime_id, exc)
                pre_obs = {}

        resolved = self.resolver.resolve(
            model_id=model_id,
            runtime_id=runtime_id,
            role_id=role_id,
            base_url=base_url,
            hardware=hw,
            overrides=overrides,
            runtime_obs=pre_obs or None,
        )
        resolved_full = resolved.to_dict()
        runtime_managed_fit = False
        if mode == "strict" and not resolved.vram_fit.get("fits", True):
            runtime_managed_fit = detect_live_managed_fit(pre_obs)
        loaded_for_ctx: list[dict[str, Any]] = list(loaded_packs) if loaded_packs else []
        if not loaded_for_ctx:
            for pid in list(probe_pack_ids or []):
                try:
                    loaded_for_ctx.append(load_probe_pack(pid))
                except (FileNotFoundError, ValueError, OSError) as exc:
                    logger.debug("Skipping pack %r during eval_context inference (preflight will report): %s", pid, exc)
        if not loaded_for_ctx:
            try:
                from osiris_bench.packs.registry import resolve_role_spec

                for pid in resolve_role_spec(role_id).get("probe_packs") or []:
                    loaded_for_ctx.append(load_probe_pack(pid))
            except (FileNotFoundError, ValueError, OSError) as exc:
                logger.debug("Skipping role %r packs during eval_context inference (preflight will report): %s", role_id, exc)
        eval_ctx = _infer_eval_context(
            runtime_id=runtime_id,
            adapter=probe_rt,
            adapter_options=adapter_options,
            packs=loaded_for_ctx,
            eval_layer=eval_layer,
            tool_surface=tool_surface,
            tool_protocol=tool_protocol,
            harness_id=harness_id,
            layer_preset=layer_preset,
            nudge_retries=int(nudge_retries or 0),
        )
        obs_presets = pre_obs.get("available_presets") if isinstance(pre_obs.get("available_presets"), list) else None
        obs_harness_ver = str(pre_obs.get("harness_version") or "").strip() or None
        obs_harness_sha = str(pre_obs.get("harness_config_sha256") or "").strip() or None
        dossier = run_preflight(
            PreflightRequest(
                model_id=model_id,
                runtime_id=runtime_id,
                role_id=role_id,
                mode=mode,
                base_url=base_url,
                settings=resolved.settings,
                vram_fit=resolved.vram_fit,
                hardware=hw,
                probe_pack_ids=list(probe_pack_ids or []),
                warmups=warmups,
                repetitions=repetitions,
                index_store=self.index_store,
                api_key_env=api_key_env,
                resolved_config=resolved_full,
                runtime_managed_fit=runtime_managed_fit,
                eval_layer=eval_ctx["eval_layer"],
                tool_surface=eval_ctx["tool_surface"],
                tool_protocol=eval_ctx["tool_protocol"],
                harness_id=eval_ctx["harness_id"],
                harness_version=obs_harness_ver,
                harness_config_sha256=obs_harness_sha,
                layer_preset=eval_ctx["layer_preset"],
                available_presets=obs_presets,
                config_profile_id=config_profile_id,
                config_profile_sha256=config_profile_sha256,
                nudge_policy=nudge_policy,
                nudge_retries=nudge_retries,
                nudge_feedback_level=nudge_feedback_level,
                nudge_feedback_schedule=nudge_feedback_schedule,
                runtime_contract=runtime_contract,
                model_limitations=model_limitations,
                allow_setting_skew=allow_setting_skew,
                promotion_eligible=promotion_eligible,
                turn1_fingerprint=turn1_fingerprint,
                loaded_packs=loaded_for_ctx or None,
            )
        )
        return dossier, resolved_full

    def preflight(
        self,
        *,
        model_id: str,
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 1,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        adapter: Any | None = None,
        api_key: str | None = None,
        adapter_options: dict[str, Any] | None = None,
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        tool_protocol: str | None = None,
        harness_id: str | None = None,
        layer_preset: str | None = None,
        config_profile_id: str | None = None,
        config_profile_sha256: str | None = None,
        nudge_policy: str | None = None,
        nudge_retries: int | None = None,
        nudge_feedback_level: str | None = None,
        nudge_feedback_schedule: str | list[str] | tuple[str, ...] | None = None,
        runtime_contract: dict[str, Any] | None = None,
        model_limitations: dict[str, Any] | None = None,
        allow_setting_skew: bool = False,
        promotion_eligible: bool = False,
        turn1_snapshot_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        dossier, _ = self._preflight_with_resolved(
            model_id=model_id,
            runtime_id=runtime_id,
            role_id=role_id,
            mode=mode,
            base_url=base_url,
            overrides=overrides,
            probe_pack_ids=probe_pack_ids,
            warmups=warmups,
            repetitions=repetitions,
            hardware=hardware,
            api_key_env=api_key_env,
            adapter=adapter,
            api_key=api_key,
            adapter_options=adapter_options,
            eval_layer=eval_layer,
            tool_surface=tool_surface,
            tool_protocol=tool_protocol,
            harness_id=harness_id,
            layer_preset=layer_preset,
            config_profile_id=config_profile_id,
            config_profile_sha256=config_profile_sha256,
            nudge_policy=nudge_policy,
            nudge_retries=nudge_retries,
            nudge_feedback_level=nudge_feedback_level,
            nudge_feedback_schedule=nudge_feedback_schedule,
            runtime_contract=runtime_contract,
            model_limitations=model_limitations,
            allow_setting_skew=allow_setting_skew,
            promotion_eligible=promotion_eligible,
        )
        return dossier

    def run(
        self,
        *,
        model_id: str,
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 1,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        adapter: Any | None = None,
        adapter_options: dict[str, Any] | None = None,
        enforce_schema: str = "off",
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        tool_protocol: str | None = None,
        harness_id: str | None = None,
        layer_preset: str | None = None,
        config_profile_id: str | None = None,
        config_profile_sha256: str | None = None,
        nudge_policy: str | None = None,
        nudge_retries: int | None = None,
        nudge_feedback_level: str | None = None,
        nudge_feedback_schedule: str | list[str] | tuple[str, ...] | None = None,
        run_pushback: bool = False,
        run_id: str | None = None,
        output_dir: Path | None = None,
        runtime_contract: dict[str, Any] | None = None,
        model_limitations: dict[str, Any] | None = None,
        allow_setting_skew: bool = False,
        promotion_eligible: bool = False,
        turn1_fingerprint: str | None = None,
        turn1_cache: dict[tuple[str, str, int], dict[str, Any]] | None = None,
        turn1_snapshot_dir: Path | str | None = None,
        preloaded_packs: list[dict[str, Any]] | None = None,
        runtime_obs_cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run full preflight -> execution -> grading -> postflight -> receipt -> index flow."""
        effective_opts = dict(adapter_options or {})
        if layer_preset is not None and "layer_preset" not in effective_opts:
            effective_opts["layer_preset"] = layer_preset
        rt = adapter or self._build_adapter(
            runtime_id=runtime_id,
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            api_key_env=api_key_env,
            adapter_options=effective_opts,
        )
        runtime_obs: dict[str, Any]
        if isinstance(runtime_obs_cache, dict) and runtime_obs_cache:
            runtime_obs = dict(runtime_obs_cache)
        else:
            try:
                runtime_obs = rt.observe_runtime_config() or {}
            except Exception as exc:
                logger.debug("observe_runtime_config failed for %r: %s", runtime_id, exc)
                runtime_obs = {}
        preflight_had_live_obs = _has_live_runtime_obs(runtime_obs)

        shared_packs: list[dict[str, Any]] | None = list(preloaded_packs) if preloaded_packs else None
        if shared_packs is None and probe_pack_ids:
            loaded_tmp: list[dict[str, Any]] = []
            for pid in probe_pack_ids:
                try:
                    loaded_tmp.append(load_probe_pack(pid))
                except (FileNotFoundError, ValueError, OSError):
                    loaded_tmp = []
                    break
            if loaded_tmp:
                shared_packs = loaded_tmp

        pf_kwargs = self._build_preflight_kwargs(
            model_id=model_id,
            runtime_id=runtime_id,
            role_id=role_id,
            mode=mode,
            base_url=base_url,
            overrides=overrides,
            probe_pack_ids=probe_pack_ids,
            warmups=warmups,
            repetitions=repetitions,
            hardware=hardware,
            api_key_env=api_key_env,
            adapter=rt,
            api_key=api_key,
            adapter_options=effective_opts,
            eval_layer=eval_layer,
            tool_surface=tool_surface,
            tool_protocol=tool_protocol,
            harness_id=harness_id,
            layer_preset=layer_preset,
            config_profile_id=config_profile_id,
            config_profile_sha256=config_profile_sha256,
            nudge_policy=nudge_policy,
            nudge_retries=nudge_retries,
            nudge_feedback_level=nudge_feedback_level,
            nudge_feedback_schedule=nudge_feedback_schedule,
            runtime_obs_override=runtime_obs or None,
            runtime_contract=runtime_contract,
            model_limitations=model_limitations,
            allow_setting_skew=allow_setting_skew,
            promotion_eligible=promotion_eligible,
            turn1_fingerprint=turn1_fingerprint,
            loaded_packs=shared_packs,
        )
        dossier, resolved_meta = self._preflight_with_resolved(**pf_kwargs)
        if dossier.get("status") != "PASS":
            return {"ok": False, "stage": "preflight", "dossier": dossier, "resolved_config": resolved_meta}

        pack_refs = list(probe_pack_ids) if probe_pack_ids else list(dossier["probe_pack_ids"])
        raw_packs = shared_packs if shared_packs is not None else [load_probe_pack(pid) for pid in pack_refs]
        packs, skipped_duplicate_probes = _deduplicate_pack_probes(raw_packs)
        if turn1_snapshot_dir is not None and turn1_cache is None:
            turn1_cache, _ = turn1_snapshot.load_turn1_cache_from_run_dir(turn1_snapshot_dir, expected_turn1_fingerprint=turn1_fingerprint, expected_pack_rubrics=turn1_snapshot.expected_rubrics_from_packs(packs))
        if skipped_duplicate_probes:
            logger.info(
                "Deduplicated %d overlapping probe(s) across packs: %s",
                len(skipped_duplicate_probes),
                ", ".join(f"{d['pack_id']}/{d['probe_id']} (kept {d['kept_from_pack_id']})" for d in skipped_duplicate_probes),
            )

        eff_min_max_tokens = 0
        raw_mmt = (overrides or {}).get("min_max_tokens")
        if isinstance(raw_mmt, (int, float)) and not isinstance(raw_mmt, bool) and int(raw_mmt) > 0:
            eff_min_max_tokens = int(raw_mmt)
        contract_eff = runtime_contract if isinstance(runtime_contract, dict) else {}
        eff_turn_wall_s = contract_eff.get("max_turn_wall_s")
        eff_stream_idle_s = contract_eff.get("stream_idle_timeout_s")
        ctx_per_slot, model_max_output_tokens = _resolve_slot_and_output_limits(
            settings=(dossier.get("target") or {}).get("settings") or {},
            runtime_obs=runtime_obs,
            model_limitations=model_limitations,
            model_id=model_id,
        )
        probe_results: list[dict[str, Any]] = []
        # Warmup requests excluded from steady-state TPS & accuracy.
        if warmups > 0 and packs and packs[0].get("probes"):
            w_probe = packs[0]["probes"][0]
            for w_idx in range(1, warmups + 1):
                w_payload, _w_cmeta, w_cerr = _apply_output_ceiling(
                    dict(w_probe["input"]),
                    probe=w_probe,
                    eff_min_max_tokens=eff_min_max_tokens,
                    ctx_per_slot=ctx_per_slot,
                    model_max_output_tokens=model_max_output_tokens,
                )
                if w_cerr is not None:
                    logger.warning("Skipping warmup %d for probe %s: %s", w_idx, w_probe.get("probe_id"), w_cerr)
                    continue
                w_res = _call_adapter_execute(
                    rt,
                    w_payload,
                    turn_wall_timeout_s=eff_turn_wall_s,
                    stream_idle_timeout_s=eff_stream_idle_s,
                )
                probe_results.append(
                    {
                        "phase": "warmup",
                        "pack_id": packs[0]["pack_id"],
                        "probe_id": w_probe["probe_id"],
                        "rubric_sha256": w_probe["rubric_sha256"],
                        "repeat_index": w_idx,
                        "first_pass_ok": None,
                        "recovered_ok": None,
                        "detail": "warmup_excluded",
                        "finish_reason": w_res.finish_reason,
                        "prompt_tokens": w_res.prompt_tokens,
                        "completion_tokens": w_res.completion_tokens,
                        "ttft_ms": w_res.ttft_ms,
                        "total_ms": w_res.total_ms,
                        "prefill_tps": w_res.prefill_tps,
                        "decode_tps": w_res.decode_tps,
                        "cost_usd": getattr(w_res, "cost_usd", None),
                        "api_duration_ms": getattr(w_res, "api_duration_ms", None),
                        "metadata": getattr(w_res, "metadata", {}) or {},
                        "error": w_res.error,
                    }
                )
            # Lazy-loading runtimes may only expose live n_ctx/slots/argv after warmup.
            # Refresh before measured probes so prompt_exceeds_ctx_per_slot checks use live limits.
            if not _has_live_runtime_obs(runtime_obs):
                post_warm_obs = rt.observe_runtime_config() or {}
                if _has_live_runtime_obs(post_warm_obs) or not runtime_obs:
                    runtime_obs = post_warm_obs
                    post_warm_declared = extract_runtime_declared_settings(runtime_obs)
                    merged_settings = {
                        **((dossier.get("target") or {}).get("settings") or {}),
                        **post_warm_declared,
                    }
                    ctx_per_slot, model_max_output_tokens = _resolve_slot_and_output_limits(
                        settings=merged_settings,
                        runtime_obs=runtime_obs,
                        model_limitations=model_limitations,
                        model_id=model_id,
                    )

        # Measured repetitions
        for rep_idx in range(1, max(1, repetitions) + 1):
            for pack in packs:
                for probe in pack.get("probes") or []:
                    payload, ceiling_meta, ceiling_error = _apply_output_ceiling(
                        dict(probe["input"]),
                        probe=probe,
                        eff_min_max_tokens=eff_min_max_tokens,
                        ctx_per_slot=ctx_per_slot,
                        model_max_output_tokens=model_max_output_tokens,
                    )
                    if ceiling_error is not None:
                        eff_ctx = ((dossier.get("target") or {}).get("eval_context") or {})
                        probe_results.append(
                            {
                                "phase": "warm",
                                "pack_id": pack["pack_id"],
                                "probe_id": probe["probe_id"],
                                "rubric_sha256": probe["rubric_sha256"],
                                "repeat_index": rep_idx,
                                "first_pass_ok": False,
                                "recovered_ok": False,
                                "detail": ceiling_error,
                                "finish_reason": None,
                                "prompt_tokens": ceiling_meta["est_prompt_tokens"],
                                "completion_tokens": 0,
                                "ttft_ms": None,
                                "total_ms": 0.0,
                                "prefill_tps": None,
                                "decode_tps": None,
                                "cost_usd": None,
                                "api_duration_ms": None,
                                "metadata": {
                                    **ceiling_meta,
                                    "stop_reason": "prompt_exceeds_ctx",
                                    "infra_error": True,
                                    "outcome": "failed_error",
                                    "outcome_class": "failed_infra",
                                    "nudge_policy": str(eff_ctx.get("nudge_policy") or "none"),
                                    "nudge_attempts": 0,
                                },
                                "error": ceiling_error,
                            }
                        )
                        continue
                    had_native_rf = bool(payload.get("response_format"))
                    schema_obj = (probe.get("rubric") or {}).get("schema")
                    if had_native_rf:
                        schema_mode = "native_response_format"
                    elif enforce_schema == "auto" and isinstance(schema_obj, dict):
                        payload["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {"name": probe["probe_id"], "schema": schema_obj, "strict": True},
                        }
                        schema_mode = "injected_response_format"
                    else:
                        schema_mode = "prompt_only"
                    if isinstance(probe.get("tool_loop"), dict):
                        def _exec_loop(req_p: dict[str, Any]) -> Any:
                            return _call_adapter_execute(
                                rt,
                                req_p,
                                turn_wall_timeout_s=eff_turn_wall_s,
                                stream_idle_timeout_s=eff_stream_idle_s,
                            )

                        loop_out = run_tool_loop(rt, probe, base_payload=payload, execute_fn=_exec_loop)
                        first_item_receipts: list[dict[str, Any]] = []
                        final_item_receipts: list[dict[str, Any]] = []
                        if loop_out.error:
                            first_ok, rec_ok, detail = False, False, f"runtime_error:{loop_out.error}"
                        else:
                            first_ok, first_detail, first_item_receipts = grade_probe_with_receipts(
                                grader=str(probe["grader"]),
                                rubric=dict(probe["rubric"]),
                                content=loop_out.first_turn_content,
                                tool_calls=loop_out.first_turn_tool_calls,
                                item_solvability=probe.get("item_solvability"),
                            )
                            rec_ok, detail, final_item_receipts = grade_probe_with_receipts(
                                grader=str(probe["grader"]),
                                rubric=dict(probe["rubric"]),
                                content=loop_out.final_content,
                                tool_calls=loop_out.final_tool_calls,
                                item_solvability=probe.get("item_solvability"),
                            )
                            if first_ok and not rec_ok:
                                rec_ok = False
                            if not first_ok and rec_ok:
                                detail = f"recovered_after_{loop_out.turns}_turns: {detail} (turn1={first_detail})"
                        tl_item_flips = count_item_flip_regressions(first_item_receipts, final_item_receipts)
                        eff_ctx = ((dossier.get("target") or {}).get("eval_context") or {})
                        eff_pol = str(eff_ctx.get("nudge_policy") or "none")
                        eff_max = int(eff_ctx.get("nudge_retries_max") or 0)
                        eff_layer_tl = str(eff_ctx.get("eval_layer") or "unspecified").strip().lower()
                        meta = {
                            **ceiling_meta,
                            "schema_enforcement_mode": schema_mode,
                            "grammar_constrained": schema_mode in {"native_response_format", "injected_response_format"},
                            "prompt_scaffolded": eff_layer_tl in {"prompt_wrapped", "simple_tools", "hooked_runtime", "agent_harness"},
                            "grader": str(probe["grader"]),
                            "tool_loop_turns": loop_out.turns,
                            "interventions": loop_out.interventions,
                            "nudge_policy": eff_pol,
                            "nudge_attempts": 0,
                            "nudge_ms": 0.0,
                            "nudge_prompt_tokens": 0,
                            "nudge_completion_tokens": 0,
                            "nudge_skip_reason": "handled_by_tool_loop" if eff_max > 0 else None,
                            "assistance_level": (
                                "L0_bare_turn1" if (loop_out.turns <= 1 or first_ok) else "L3_diagnostic_verifier"
                            ),
                            "turns_to_pass": (1 if first_ok else (loop_out.turns if rec_ok else None)),
                            "ttc_ms": round(float(loop_out.total_ms or 0.0), 2),
                            "final_finish_reason": loop_out.finish_reason,
                            "outcome": (
                                "failed_error"
                                if loop_out.error
                                else ("pass_at_1" if first_ok else ("pass_tool_loop" if rec_ok else "failed"))
                            ),
                            **({"item_solvability": probe["item_solvability"]} if probe.get("item_solvability") is not None else {}),
                            **({"item_receipts": final_item_receipts} if final_item_receipts else {}),
                            **({"item_flip_regression_count": tl_item_flips} if tl_item_flips > 0 else {}),
                            **({"nudge_flip_regression": True} if (first_ok and not rec_ok) else {}),
                        }
                        meta["outcome_class"] = classify_probe_outcome(
                            first_pass_ok=first_ok,
                            recovered_ok=rec_ok,
                            finish_reason=loop_out.finish_reason,
                            error=loop_out.error,
                            detail=detail,
                            metadata=meta,
                        )
                        meta["disposition"] = classify_model_disposition(
                            first_pass_ok=first_ok,
                            recovered_ok=rec_ok,
                            finish_reason=loop_out.finish_reason,
                            error=loop_out.error,
                            detail=detail,
                            metadata=meta,
                            item_solvability=probe.get("item_solvability") if isinstance(probe.get("item_solvability"), str) else None,
                            grader=str(probe["grader"]),
                        )
                        probe_results.append(
                            {
                                "phase": "warm",
                                "pack_id": pack["pack_id"],
                                "probe_id": probe["probe_id"],
                                "rubric_sha256": probe["rubric_sha256"],
                                "repeat_index": rep_idx,
                                "first_pass_ok": first_ok,
                                "recovered_ok": rec_ok,
                                "detail": detail,
                                "finish_reason": loop_out.finish_reason,
                                "prompt_tokens": loop_out.prompt_tokens,
                                "completion_tokens": loop_out.completion_tokens,
                                "ttft_ms": loop_out.ttft_ms,
                                "total_ms": loop_out.total_ms,
                                "prefill_tps": loop_out.prefill_tps,
                                "decode_tps": loop_out.decode_tps,
                                "cost_usd": loop_out.cost_usd,
                                "api_duration_ms": loop_out.api_duration_ms,
                                "metadata": meta,
                                "error": loop_out.error,
                                **({"item_receipts": final_item_receipts} if final_item_receipts else {}),
                            }
                        )
                        continue
                    t1_key = (str(pack["pack_id"]), str(probe["probe_id"]), int(rep_idx))
                    cached_t1 = turn1_cache.get(t1_key) if isinstance(turn1_cache, dict) else None
                    if cached_t1 is not None:
                        res = cached_t1["res"]
                        first_error = cached_t1["first_error"]
                        first_ok = cached_t1["first_ok"]
                        first_detail = cached_t1["first_detail"]
                        first_item_receipts = list(cached_t1.get("first_item_receipts") or [])
                        turn1_reused = True
                    else:
                        res = _call_adapter_execute(
                            rt,
                            payload,
                            turn_wall_timeout_s=eff_turn_wall_s,
                            stream_idle_timeout_s=eff_stream_idle_s,
                        )
                        first_error = res.error
                        if res.error:
                            first_ok, first_detail, first_item_receipts = False, f"runtime_error:{res.error}", []
                        else:
                            first_ok, first_detail, first_item_receipts = grade_probe_with_receipts(
                                grader=str(probe["grader"]),
                                rubric=dict(probe["rubric"]),
                                content=res.content,
                                tool_calls=res.tool_calls,
                                item_solvability=probe.get("item_solvability"),
                            )
                        turn1_reused = False
                        if isinstance(turn1_cache, dict):
                            turn1_cache[t1_key] = {
                                "res": res,
                                "first_error": first_error,
                                "first_ok": first_ok,
                                "first_detail": first_detail,
                                "first_item_receipts": list(first_item_receipts),
                            }
                    rec_ok = first_ok
                    detail = first_detail
                    final_item_receipts = list(first_item_receipts)
                    turn1_ms = float(res.total_ms or 0.0)
                    turn1_prompt_tokens = int(res.prompt_tokens or 0)
                    turn1_completion_tokens = int(res.completion_tokens or 0)
                    turn1_finish_reason = res.finish_reason
                    final_finish_reason = res.finish_reason
                    total_ms_cum = turn1_ms
                    prompt_tokens_cum = turn1_prompt_tokens
                    completion_tokens_cum = turn1_completion_tokens
                    cost_usd_cum = getattr(res, "cost_usd", None)
                    api_ms_cum = getattr(res, "api_duration_ms", None)
                    nudge_ms_cum = 0.0
                    nudge_prompt_tokens_cum = 0
                    nudge_completion_tokens_cum = 0
                    nudge_cost_usd_cum: float | None = None
                    nudge_skip_reason: str | None = None
                    pushback_attempted = False
                    pushback_held_ok: bool | None = None
                    turns_to_pass: int | None = 1 if first_ok else None
                    nudge_attempts = 0
                    meta = dict(getattr(res, "metadata", {}) or {})
                    meta.setdefault("schema_enforcement_mode", schema_mode)
                    meta.update(ceiling_meta)
                    eff_ctx = ((dossier.get("target") or {}).get("eval_context") or {})
                    eff_layer = str(eff_ctx.get("eval_layer") or "unspecified").strip().lower()
                    meta["grammar_constrained"] = schema_mode in {"native_response_format", "injected_response_format"}
                    meta["prompt_scaffolded"] = eff_layer in {"prompt_wrapped", "simple_tools", "hooked_runtime", "agent_harness"}
                    meta["grader"] = str(probe["grader"])
                    if probe.get("item_solvability") is not None:
                        meta["item_solvability"] = probe["item_solvability"]
                    eff_nudge_policy = str(eff_ctx.get("nudge_policy") or "none")
                    nudge_max = max(0, int(eff_ctx.get("nudge_retries_max") or 0))
                    eff_nudge_feedback_schedule = normalize_nudge_feedback_schedule(
                        eff_ctx.get("nudge_feedback_schedule")
                    )
                    eff_nudge_feedback_level = normalize_nudge_feedback_level(
                        eff_ctx.get("nudge_feedback_level")
                        or (eff_nudge_feedback_schedule[0] if eff_nudge_feedback_schedule else DEFAULT_NUDGE_FEEDBACK_LEVEL)
                    )
                    meta["nudge_policy"] = eff_nudge_policy
                    if nudge_max > 0 or eff_ctx.get("nudge_feedback_level") or eff_nudge_feedback_schedule:
                        meta["nudge_feedback_level"] = eff_nudge_feedback_level
                    if eff_nudge_feedback_schedule:
                        meta["nudge_feedback_schedule"] = eff_nudge_feedback_schedule
                    def _exec_turn(req_p: dict[str, Any]) -> Any:
                        return _call_adapter_execute(
                            rt,
                            req_p,
                            turn_wall_timeout_s=eff_turn_wall_s,
                            stream_idle_timeout_s=eff_stream_idle_s,
                        )

                    nudge_feedback_sent: str | None = None
                    nudge_max_feedback_level: str | None = None
                    nudge_history: list[dict[str, Any]] = []
                    followup: Any | None = None
                    if first_ok:
                        outcome = "pass_at_1"
                        pb_prompt = probe.get("pushback_prompt")
                        if (
                            isinstance(pb_prompt, str)
                            and pb_prompt.strip()
                            and (run_pushback or (eff_nudge_policy != "none" and nudge_max > 0 and probe.get("pushback_expected_hold") is True))
                        ):
                            followup = run_pushback_check(
                                execute_fn=_exec_turn,
                                probe=probe,
                                payload=payload,
                                turn1_content=res.content or "",
                                first_detail=first_detail,
                                turn1_finish_reason=turn1_finish_reason,
                                first_item_receipts=first_item_receipts,
                            )
                    elif first_error:
                        outcome = "failed_error"
                        nudge_skip_reason = "runtime_error" if nudge_max > 0 else None
                    elif str(first_detail or "").startswith("invalid_rubric:"):
                        outcome = "failed_error"
                        nudge_skip_reason = "invalid_rubric" if nudge_max > 0 else None
                    elif nudge_max <= 0 or eff_nudge_policy == "none":
                        outcome = "failed"
                    elif eff_nudge_policy == "auto_on_recoverable" and turn1_finish_reason == "length":
                        outcome, nudge_skip_reason = "skipped_unrecoverable", "length_truncation"
                    else:
                        followup = run_nudge_retries(
                            execute_fn=_exec_turn,
                            probe=probe,
                            payload=payload,
                            turn1_content=res.content or "",
                            first_detail=first_detail,
                            turn1_finish_reason=turn1_finish_reason,
                            first_item_receipts=first_item_receipts,
                            nudge_policy=eff_nudge_policy,
                            nudge_max=nudge_max,
                            feedback_level=eff_nudge_feedback_level,
                            feedback_schedule=eff_nudge_feedback_schedule,
                        )
                    if followup is not None:
                        pushback_attempted = followup.pushback_attempted
                        pushback_held_ok = followup.pushback_held_ok
                        outcome, rec_ok, detail = followup.outcome, followup.recovered_ok, followup.detail
                        turns_to_pass = followup.turns_to_pass if followup.turns_to_pass is not None else turns_to_pass
                        nudge_attempts, nudge_skip_reason = followup.nudge_attempts, followup.nudge_skip_reason
                        nudge_feedback_sent, nudge_max_feedback_level = followup.nudge_feedback_sent, followup.max_feedback_level
                        nudge_history = followup.nudge_history
                        final_item_receipts, final_finish_reason = followup.final_item_receipts, followup.final_finish_reason
                        nudge_ms_cum += followup.nudge_ms
                        nudge_prompt_tokens_cum += followup.nudge_prompt_tokens
                        nudge_completion_tokens_cum += followup.nudge_completion_tokens
                        total_ms_cum += followup.nudge_ms
                        prompt_tokens_cum += followup.nudge_prompt_tokens
                        completion_tokens_cum += followup.nudge_completion_tokens
                        if followup.nudge_cost_usd is not None:
                            nudge_cost_usd_cum = (nudge_cost_usd_cum or 0.0) + followup.nudge_cost_usd
                            cost_usd_cum = (cost_usd_cum or 0.0) + followup.nudge_cost_usd
                        if followup.api_duration_ms_delta:
                            api_ms_cum = (api_ms_cum or 0.0) + followup.api_duration_ms_delta
                        if followup.truncated_on_retry:
                            meta["truncated_on_retry"] = True
                    item_flips = count_item_flip_regressions(first_item_receipts, final_item_receipts)
                    if pushback_attempted:
                        meta["pushback_attempted"] = True
                        meta["pushback_held_ok"] = pushback_held_ok
                        if pushback_held_ok is False:
                            meta["nudge_flip_regression"] = True
                        meta["assistance_level"] = "L1_blind_retry"
                    elif nudge_attempts > 0:
                        meta["assistance_level"] = nudge_max_feedback_level or eff_nudge_feedback_level
                        if nudge_feedback_sent is not None:
                            meta["nudge_feedback_sent"] = nudge_feedback_sent
                        if nudge_history:
                            meta["nudge_history"] = nudge_history
                    else:
                        meta["assistance_level"] = "L0_bare_turn1"
                    if final_item_receipts:
                        meta["item_receipts"] = final_item_receipts
                    if item_flips > 0:
                        meta["item_flip_regression_count"] = item_flips
                    meta["turn1_ms"] = round(turn1_ms, 2)
                    meta["turn1_reused"] = turn1_reused
                    if turn1_fingerprint:
                        meta["turn1_fingerprint"] = turn1_fingerprint
                    meta["turn1_prompt_tokens"] = turn1_prompt_tokens
                    meta["turn1_completion_tokens"] = turn1_completion_tokens
                    meta["turn1_finish_reason"] = turn1_finish_reason
                    meta["final_finish_reason"] = final_finish_reason
                    meta["nudge_attempts"] = nudge_attempts
                    meta["nudge_ms"] = round(nudge_ms_cum, 2)
                    meta["nudge_prompt_tokens"] = nudge_prompt_tokens_cum
                    meta["nudge_completion_tokens"] = nudge_completion_tokens_cum
                    meta["nudge_cost_usd"] = round(nudge_cost_usd_cum, 6) if nudge_cost_usd_cum is not None else None
                    meta["nudge_skip_reason"] = nudge_skip_reason
                    meta["outcome"] = outcome
                    meta["outcome_class"] = classify_probe_outcome(
                        first_pass_ok=first_ok,
                        recovered_ok=rec_ok,
                        finish_reason=final_finish_reason,
                        error=first_error,
                        detail=detail,
                        metadata=meta,
                    )
                    meta["disposition"] = classify_model_disposition(
                        first_pass_ok=first_ok,
                        recovered_ok=rec_ok,
                        finish_reason=final_finish_reason,
                        error=first_error,
                        detail=detail,
                        metadata=meta,
                        item_solvability=probe.get("item_solvability") if isinstance(probe.get("item_solvability"), str) else None,
                        grader=str(probe["grader"]),
                    )
                    meta["turns_to_pass"] = turns_to_pass
                    meta["ttc_ms"] = round(total_ms_cum, 2)
                    probe_results.append(
                        {
                            "phase": "warm",
                            "pack_id": pack["pack_id"],
                            "probe_id": probe["probe_id"],
                            "rubric_sha256": probe["rubric_sha256"],
                            "repeat_index": rep_idx,
                            "first_pass_ok": first_ok,
                            "recovered_ok": rec_ok,
                            "detail": detail,
                            "finish_reason": res.finish_reason,
                            "prompt_tokens": prompt_tokens_cum,
                            "completion_tokens": completion_tokens_cum,
                            "ttft_ms": res.ttft_ms,
                            "total_ms": round(total_ms_cum, 2),
                            "prefill_tps": res.prefill_tps,
                            "decode_tps": res.decode_tps,
                            "cost_usd": cost_usd_cum,
                            "api_duration_ms": api_ms_cum,
                            "metadata": meta,
                            "error": first_error,
                            "turn1_response": turn1_snapshot.build_turn1_response_snapshot(res, first_ok=first_ok, first_detail=first_detail, first_item_receipts=first_item_receipts),
                            **({"item_receipts": final_item_receipts} if final_item_receipts else {}),
                        }
                    )

        # Re-observe after warmup/measured requests for lazy-loading runtimes
        # whose live config endpoints are unavailable before the first request.
        if not _has_live_runtime_obs(runtime_obs):
            refreshed_obs = rt.observe_runtime_config() or {}
            if _has_live_runtime_obs(refreshed_obs) or not runtime_obs:
                runtime_obs = refreshed_obs

        had_runtime_declared = any(
            isinstance(v, dict) and v.get("source") == "runtime_declared"
            for v in (resolved_meta.get("provenance") or {}).values()
        )
        if (not had_runtime_declared or (not preflight_had_live_obs and _has_live_runtime_obs(runtime_obs))) and extract_runtime_declared_settings(runtime_obs):
            refresh_kwargs = dict(pf_kwargs)
            refresh_kwargs["runtime_obs_override"] = runtime_obs
            refreshed_dossier, refreshed_meta = self._preflight_with_resolved(**refresh_kwargs)
            if refreshed_dossier.get("status") == "PASS":
                dossier = refreshed_dossier
                resolved_meta = refreshed_meta

        measured_hv = next(
            (
                str((r.get("metadata") or {}).get("harness_version") or "").strip()
                for r in probe_results
                if not r.get("is_warmup") and (r.get("metadata") or {}).get("harness_version")
            ),
            None,
        )
        measured_hsha = next(
            (
                str((r.get("metadata") or {}).get("harness_config_sha256") or "").strip()
                for r in probe_results
                if not r.get("is_warmup") and (r.get("metadata") or {}).get("harness_config_sha256")
            ),
            None,
        )
        measured_eval_ctx = dict(dossier.get("target", {}).get("eval_context") or {})
        if measured_hv:
            measured_eval_ctx["harness_version"] = measured_hv
        if measured_hsha:
            measured_eval_ctx["harness_config_sha256"] = measured_hsha

        teardown_info: dict[str, Any] | None = (
            {"status": "NOT_APPLICABLE", "reason": "stateless_remote_endpoint"}
            if mode == "remote"
            else None
        )
        verdict = verify_postflight(
            dossier=dossier,
            probe_results=probe_results,
            runtime_obs=runtime_obs,
            telemetry={},
            teardown=teardown_info,
        )
        remediation = propose_remediation(
            settings=dossier["target"]["settings"],
            postflight_verdict=verdict,
            probe_results=probe_results,
        )

        effective_run_id = run_id or f"{utc_stamp()}-{safe_id(model_id)}-{safe_id(role_id)}"
        run_dir = output_dir or (self.runs_dir / effective_run_id)
        receipt_paths = write_receipt_bundle(
            run_dir=run_dir,
            run_id=effective_run_id,
            dossier=dossier,
            probe_results=probe_results,
            postflight_verdict=verdict,
            runtime_obs=runtime_obs,
            eval_context_override=measured_eval_ctx,
        )
        self.index_store.index_run_dir(run_dir)

        return {
            "ok": verdict.get("verdict") != "FAILED",
            "run_id": effective_run_id,
            "verdict": verdict,
            "remediation": remediation,
            "receipt_paths": receipt_paths,
            "resolved_config": resolved_meta,
            "eval_context": measured_eval_ctx,
        }

    def ablate(
        self,
        *,
        model_id: str,
        conditions: list[dict[str, Any]],
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 0,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        adapter_factory: Any | None = None,
        enforce_schema: str = "off",
        run_prefix: str | None = None,
        runtime_contract: dict[str, Any] | None = None,
        model_limitations: dict[str, Any] | None = None,
        allow_setting_skew: bool = False,
        promotion_eligible: bool = False,
        turn1_snapshot_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Run the same (model, hardware, settings, pack_set) across ordered layer conditions.

        First condition is treated as baseline; each subsequent condition gets a paired
        per-probe delta matrix quantifying harness/tool lift vs. tax.
        """
        if len(conditions) < 2:
            raise ValueError("ablate requires at least 2 conditions (baseline + candidate)")
        prefix = run_prefix or f"abl-{utc_stamp()}-{safe_id(model_id)[:24]}"
        run_summaries: list[dict[str, Any]] = []
        indexed_records: list[dict[str, Any]] = []
        turn1_caches: dict[str, dict[tuple[str, str, int], dict[str, Any]]] = {}
        shared_packs: list[dict[str, Any]] | None = None
        if probe_pack_ids:
            try:
                shared_packs = [load_probe_pack(pid) for pid in probe_pack_ids]
            except (FileNotFoundError, ValueError, OSError):
                shared_packs = None

        for idx, cond in enumerate(conditions):
            label = safe_id(str(cond.get("label") or f"c{idx}"))
            cond_runtime = str(cond.get("runtime_id") or runtime_id)
            cond_mode = str(cond.get("mode") or mode)
            cond_base_url = str(cond.get("base_url") or base_url)
            cond_opts = dict(cond.get("adapter_options") or {})
            cond_preset = cond.get("layer_preset") if cond.get("layer_preset") is not None else cond_opts.get("layer_preset")
            merged_overrides = {**(overrides or {}), **(cond.get("overrides") or {})} or None
            cond_nudge_retries = int(cond["nudge_retries"]) if cond.get("nudge_retries") is not None else None
            cond_profile_id = str(cond.get("config_profile_id") or label).strip() or label
            cond_profile_sha = str(cond.get("config_profile_sha256") or "").strip() or compute_config_profile_sha256(
                {
                    "eval_layer": cond.get("eval_layer"),
                    "tool_surface": cond.get("tool_surface"),
                    "tool_protocol": cond.get("tool_protocol"),
                    "harness_id": cond.get("harness_id"),
                    "layer_preset": cond_preset,
                    "nudge_policy": cond.get("nudge_policy"),
                    "nudge_retries_max": cond_nudge_retries or 0,
                    "nudge_feedback_level": cond.get("nudge_feedback_level"),
                    "nudge_feedback_schedule": cond.get("nudge_feedback_schedule"),
                    "overrides": merged_overrides or {},
                    "adapter_options": cond_opts,
                }
            )
            turn1_fp = compute_turn1_fingerprint(
                {
                    "model_id": model_id,
                    "runtime_id": cond_runtime,
                    "mode": cond_mode,
                    "base_url": cond_base_url,
                    "eval_layer": cond.get("eval_layer"),
                    "tool_surface": cond.get("tool_surface"),
                    "tool_protocol": cond.get("tool_protocol"),
                    "harness_id": cond.get("harness_id"),
                    "layer_preset": cond_preset,
                    "overrides": merged_overrides or {},
                    "adapter_options": cond_opts,
                    "enforce_schema": enforce_schema,
                    "probe_pack_ids": probe_pack_ids,
                }
            )
            t1_cache_hit = turn1_fp in turn1_caches
            t1_cache = turn1_caches.setdefault(turn1_fp, {})
            if turn1_snapshot_dir is not None and not t1_cache:
                t1_cache, _ = turn1_snapshot.load_turn1_cache_from_run_dir(turn1_snapshot_dir, expected_turn1_fingerprint=turn1_fp, expected_pack_rubrics=turn1_snapshot.expected_rubrics_from_packs(shared_packs) if shared_packs else None)
                turn1_caches[turn1_fp], t1_cache_hit = t1_cache, True
            # Skip redundant warmups when reusing an already-executed Turn 1 cache in the same ablation.
            eff_warmups = 0 if (t1_cache_hit and t1_cache) else warmups
            cond_adapter = adapter_factory(cond) if callable(adapter_factory) else cond.get("adapter")
            rid = f"{prefix}-{idx}-{label}"
            res = self.run(
                model_id=model_id,
                runtime_id=cond_runtime,
                role_id=role_id,
                mode=cond_mode,
                base_url=cond_base_url,
                api_key=api_key,
                api_key_env=api_key_env,
                overrides=merged_overrides,
                probe_pack_ids=probe_pack_ids,
                warmups=eff_warmups,
                repetitions=repetitions,
                hardware=hardware,
                adapter=cond_adapter,
                adapter_options=cond_opts,
                enforce_schema=enforce_schema,
                eval_layer=cond.get("eval_layer"),
                tool_surface=cond.get("tool_surface"),
                tool_protocol=cond.get("tool_protocol"),
                harness_id=cond.get("harness_id"),
                layer_preset=cond_preset,
                config_profile_id=cond_profile_id,
                config_profile_sha256=cond_profile_sha,
                nudge_policy=cond.get("nudge_policy"),
                nudge_retries=cond_nudge_retries,
                nudge_feedback_level=cond.get("nudge_feedback_level"),
                nudge_feedback_schedule=cond.get("nudge_feedback_schedule"),
                run_id=rid,
                runtime_contract=runtime_contract,
                model_limitations=model_limitations,
                allow_setting_skew=allow_setting_skew,
                promotion_eligible=promotion_eligible,
                turn1_fingerprint=turn1_fp,
                turn1_cache=t1_cache,
                preloaded_packs=shared_packs,
            )
            run_summaries.append(
                {
                    "label": label,
                    "stage": cond.get("stage"),
                    "config_profile_id": cond_profile_id,
                    "config_profile_sha256": cond_profile_sha,
                    "turn1_fingerprint": turn1_fp,
                    "turn1_reused": bool(t1_cache_hit and t1_cache),
                    "run_id": rid,
                    "ok": bool(res.get("ok")),
                    "verdict": (res.get("verdict") or {}).get("verdict") if isinstance(res.get("verdict"), dict) else None,
                    "eval_context": res.get("eval_context") or {},
                    "failure_stage": res.get("stage"),
                }
            )
            if res.get("stage") != "preflight":
                found = [r for r in self.index_store.list_runs() if r.get("run_id") == rid]
                if found:
                    rec = found[0]
                    rec.setdefault("turn1_fingerprint", turn1_fp)
                    indexed_records.append(rec)
                else:
                    indexed_records.append(
                        {"run_id": rid, "verdict": (res.get("verdict") or {}).get("verdict"), "turn1_fingerprint": turn1_fp, "samples": []}
                    )
            else:
                indexed_records.append({"run_id": rid, "verdict": "BLOCKED", "turn1_fingerprint": turn1_fp, "samples": []})

        baseline_rec = indexed_records[0]
        comparisons = [
            {
                "baseline_label": run_summaries[0]["label"],
                "candidate_label": run_summaries[i]["label"],
                **compute_paired_ablation(baseline_rec, indexed_records[i]),
            }
            for i in range(1, len(indexed_records))
        ]
        return {
            "schema_version": SCHEMA_ABLATION,
            "model_id": model_id,
            "role_id": role_id,
            "repetitions": repetitions,
            "conditions": run_summaries,
            "comparisons": comparisons,
            "ok": all(c["ok"] for c in run_summaries),
        }
