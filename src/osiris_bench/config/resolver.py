"""Multi-tier EffectiveConfigResolver with explicit per-field provenance.

Cascade order (lowest to highest precedence):
  Tier 4: Hardware Envelope (VRAM headroom & safe context)
  Tier 3: Engine Constraints (unsupported/opaque endpoint advisories)
  Tier 2: Architecture & Family Priors (architecture_priors.yaml)
  Tier 1: Verified Local Evidence (osiris.sqlite3 working configs)
  Tier 1b: Live Managed Runtime Declared Config (non-synthetic argv/props)
  Tier 5: Explicit User Overrides (with non-blocking policy advisories)
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from osiris_bench.adapters.openai_compat import is_openai_hosted_url
from osiris_bench.hardware.memory import estimate_compute_scratch_gib, estimate_kv_gib
from osiris_bench.hardware.probe import (
    detect_hardware,
    estimate_vram_fit,
    reconcile_hardware_target,
)

PRIORS_PATH = Path(__file__).resolve().parent / "architecture_priors.yaml"

QUANT_BITS_ESTIMATE: dict[str, float] = {
    "f16": 16.0,
    "fp16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.56,
    "q5_k_m": 5.69,
    "q5_k_s": 5.54,
    "q5_0": 5.5,
    "q4_k_m": 4.85,
    "q4_k_s": 4.58,
    "q4_0": 4.5,
    "iq4_xs": 4.25,
    "iq4_nl": 4.5,
    "q3_k_m": 3.91,
    "q3_k_s": 3.5,
    "q2_k": 3.0,
}

_DECIMAL_PARAM_RE = re.compile(r"(?:^|[-_.\s])(\d+)\.(\d+)\s*[bB](?:$|[-_.\s])")
_MULTIDIGIT_PARAM_RE = re.compile(r"(?:^|[-_.\s])(\d{2,})\s*[bB](?:$|[-_.\s])")
_HYPHEN_PARAM_RE = re.compile(r"(?:^|[-_.\s])(\d+)-(\d)\s*[bB](?:$|[-_.\s])")
_PARAM_RE = re.compile(r"(?:^|[-_.\s])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_.\s])")
_QUANT_RE = re.compile(
    r"(?:^|[-_.\s])((?:ud[-_])?(?:iq[1-4][-_](?:xxs|xs|s|m|nl)|q[2-8][-_](?:k(?:[-_](?:xxs|xs|s|m|l|xl))?|0|1)|fp16|bf16))(?:$|[-_.\s])",
    re.I,
)


@lru_cache(maxsize=4)
def load_architecture_priors(path: Path | None = None) -> dict[str, Any]:
    target = path or PRIORS_PATH
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid architecture priors YAML in {target}")
    return raw


def _norm_alias(text: str) -> str:
    return re.sub(r"[-_.\s]+", "_", str(text or "").lower()).strip("_")


def parse_params_b(model_id: str, explicit_params_b: float | None = None) -> float | None:
    if isinstance(explicit_params_b, (int, float)) and explicit_params_b > 0:
        return float(explicit_params_b)
    text = model_id or ""
    m_dec = _DECIMAL_PARAM_RE.search(text)
    if m_dec:
        return float(f"{m_dec.group(1)}.{m_dec.group(2)}")
    m_multi = _MULTIDIGIT_PARAM_RE.search(text)
    if m_multi:
        return float(m_multi.group(1))
    m_hyph = _HYPHEN_PARAM_RE.search(text)
    if m_hyph:
        return float(f"{m_hyph.group(1)}.{m_hyph.group(2)}")
    m = _PARAM_RE.search(text)
    return float(m.group(1)) if m else None


def parse_quant(model_id: str, explicit_quant: str | None = None) -> str | None:
    if explicit_quant:
        return str(explicit_quant).strip()
    m = _QUANT_RE.search(model_id or "")
    return m.group(1).upper().replace("-", "_") if m else None


def estimate_quant_bits(quant: str | None) -> float | None:
    if not quant:
        return None
    norm = re.sub(r"[^a-z0-9_]", "", quant.strip().lower())
    if norm in QUANT_BITS_ESTIMATE:
        return QUANT_BITS_ESTIMATE[norm]
    for k, v in QUANT_BITS_ESTIMATE.items():
        if k in norm:
            return v
    m = re.search(r"(?:q|iq)(\d+)", norm)
    return float(m.group(1)) if m else None


def infer_model_family(
    model_id: str,
    priors: dict[str, Any],
    *,
    architecture: str | None = None,
) -> tuple[str, dict[str, Any]]:
    families = priors.get("model_families") or {}
    for raw_text in (model_id, architecture or ""):
        if not raw_text:
            continue
        low = raw_text.lower()
        norm = _norm_alias(low)
        matches: list[tuple[int, str, dict[str, Any]]] = []
        for fam_id, spec in families.items():
            if fam_id in {"default_dense", "default_moe"}:
                continue
            for alias in [fam_id, *(spec.get("aliases") or [])]:
                a_raw = str(alias).lower().strip()
                a_norm = _norm_alias(a_raw)
                if a_norm and (a_raw in low or a_norm in norm):
                    matches.append((len(a_norm), fam_id, spec))
        if matches:
            matches.sort(key=lambda item: item[0], reverse=True)
            _, fam_id, spec = matches[0]
            return fam_id, spec
    is_moe = bool(re.search(r"(?:moe|-a\d+(?:\.\d+)?b|a\d+b)", (model_id or "").lower()))
    fallback_id = "default_moe" if is_moe else "default_dense"
    return fallback_id, families.get(fallback_id) or {
        "display_name": "Generic MoE Backbone" if is_moe else "Generic Dense Backbone",
        "attention_family": "gqa",
        "sparsity_profile": "moe_fine_shared" if is_moe else "dense",
        "supports_thinking": False,
        "default_kv_policy": "recommended_default",
        "default_ctx_size": 16384,
        "recommended_batch_ubatch": [512, 512],
    }


def _extract_flag_value(tokens: list[str], *flags: str) -> str | None:
    for idx, tok in enumerate(tokens):
        for flag in flags:
            if tok == flag and idx + 1 < len(tokens):
                return tokens[idx + 1].strip()
            if tok.startswith(f"{flag}="):
                return tok.split("=", 1)[1].strip()
    return None


def extract_runtime_declared_settings(runtime_obs: dict[str, Any] | None) -> dict[str, Any]:
    """Extract live, non-synthetic engine settings declared by a managed runtime.

    Returns {} when runtime_obs is empty, marked synthetic, or lacks live argv/props.
    """
    if not isinstance(runtime_obs, dict) or not runtime_obs:
        return {}
    props = runtime_obs.get("server_props") if isinstance(runtime_obs.get("server_props"), dict) else {}
    source = str(runtime_obs.get("source") or runtime_obs.get("resolution_source") or props.get("source") or "").strip().lower()
    if source == "synthetic" or props.get("synthetic") is True:
        return {}

    argv = runtime_obs.get("argv")
    if isinstance(argv, (list, tuple)) and argv:
        tokens = [str(tok) for tok in argv]
    else:
        cli_args = str(runtime_obs.get("cli_args") or "").strip()
        if cli_args:
            try:
                tokens = shlex.split(cli_args)
            except ValueError:
                tokens = cli_args.split()
        else:
            tokens = []

    slots = runtime_obs.get("server_slots") if isinstance(runtime_obs.get("server_slots"), list) else []
    default_gen = props.get("default_generation_settings") if isinstance(props.get("default_generation_settings"), dict) else {}

    declared: dict[str, Any] = {}

    # Integer CLI/props flags
    for key, prop_keys, flags in (
        ("ctx_size", ("n_ctx",), ("--ctx-size", "-c")),
        ("batch_size", ("n_batch",), ("--batch-size", "-b")),
        ("ubatch_size", ("n_ubatch",), ("--ubatch-size", "-ub")),
        ("parallel", ("total_slots",), ("--parallel", "-np")),
        ("n_gpu_layers", ("n_gpu_layers",), ("--n-gpu-layers", "-ngl", "--gpu-layers")),
    ):
        raw_val: Any = None
        for pk in prop_keys:
            if props.get(pk) is not None:
                raw_val = props.get(pk)
                break
            if pk == "n_ctx" and default_gen.get("n_ctx") is not None:
                raw_val = default_gen.get("n_ctx")
                break
        if raw_val is None and key == "parallel" and slots:
            raw_val = len(slots)
        flag_val = _extract_flag_value(tokens, *flags) if tokens else None
        if flag_val is not None and flag_val.lstrip("-").isdigit():
            # Prefer explicit launch argv when available because some servers report per-slot values in /props.
            declared[key] = int(flag_val)
        elif raw_val is not None and not isinstance(raw_val, bool):
            try:
                declared[key] = int(raw_val)
            except (TypeError, ValueError):
                pass
        elif key in ("ctx_size", "parallel"):
            # Lazy-loading managed runtimes may expose catalog-declared ctx_size/parallel
            # before engine startup without synthetic/live server_props or argv.
            top_val = runtime_obs.get(key)
            if top_val is not None and not isinstance(top_val, bool):
                try:
                    iv = int(top_val)
                    if iv > 0:
                        declared[key] = iv
                except (TypeError, ValueError):
                    pass

    # String KV cache flags
    for key, flags in (
        ("cache_type_k", ("--cache-type-k", "-ctk")),
        ("cache_type_v", ("--cache-type-v", "-ctv")),
    ):
        val = props.get(key)
        if val is None and tokens:
            val = _extract_flag_value(tokens, *flags)
        if isinstance(val, str) and val.strip():
            declared[key] = val.strip().lower()

    # Boolean flash attention flag
    fa_val = props.get("flash_attn")
    if fa_val is None and tokens:
        fa_val = _extract_flag_value(tokens, "--flash-attn", "-fa")
    if isinstance(fa_val, bool):
        declared["flash_attn"] = fa_val
    elif isinstance(fa_val, str) and fa_val.strip():
        low = fa_val.strip().lower()
        if low in {"1", "true", "on", "enabled"}:
            declared["flash_attn"] = True
        elif low in {"0", "false", "off", "disabled"}:
            declared["flash_attn"] = False

    # Speculative / draft head flags (ensures dossiers distinguish draft vs bare runs)
    for key, prop_keys, flags in (
        ("spec_type", ("spec_type",), ("--spec-type",)),
        ("draft_model_path", ("draft_model_path", "spec_draft_model"), ("--spec-draft-model", "--model-draft", "-md")),
    ):
        s_val = next((props.get(pk) for pk in prop_keys if props.get(pk) is not None), None)
        if s_val is None and tokens:
            s_val = _extract_flag_value(tokens, *flags)
        if isinstance(s_val, str) and s_val.strip():
            declared[key] = s_val.strip()

    for key, prop_keys, flags in (
        ("spec_draft_n_max", ("spec_draft_n_max", "draft_max"), ("--spec-draft-n-max", "--draft-max")),
        ("draft_n_gpu_layers", ("draft_n_gpu_layers", "n_gpu_layers_draft"), ("--n-gpu-layers-draft", "--draft-n-gpu-layers", "-ngld")),
    ):
        i_val = next((props.get(pk) for pk in prop_keys if props.get(pk) is not None), None)
        flag_val = _extract_flag_value(tokens, *flags) if tokens else None
        if flag_val is not None and flag_val.lstrip("-").isdigit():
            declared[key] = int(flag_val)
        elif i_val is not None and not isinstance(i_val, bool):
            try:
                declared[key] = int(i_val)
            except (TypeError, ValueError):
                pass

    p_min_raw = props.get("spec_draft_p_min")
    if p_min_raw is None:
        p_min_raw = props.get("draft_p_min")
    if p_min_raw is None and tokens:
        p_min_raw = _extract_flag_value(tokens, "--spec-draft-p-min", "--draft-p-min")
    if p_min_raw is not None and not isinstance(p_min_raw, bool):
        try:
            declared["spec_draft_p_min"] = float(p_min_raw)
        except (TypeError, ValueError):
            pass

    return declared


@dataclass
class ResolvedConfig:
    model_id: str
    runtime_id: str
    hardware_signature: str
    role_id: str
    family_id: str
    family_display_name: str
    is_moe: bool
    params_b: float | None
    quantization: str | None
    supports_thinking: bool
    settings: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)
    advisories: list[dict[str, Any]] = field(default_factory=list)
    vram_fit: dict[str, Any] = field(default_factory=dict)
    config_origin_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "runtime_id": self.runtime_id,
            "hardware_signature": self.hardware_signature,
            "role_id": self.role_id,
            "family_id": self.family_id,
            "family_display_name": self.family_display_name,
            "is_moe": self.is_moe,
            "params_b": self.params_b,
            "quantization": self.quantization,
            "supports_thinking": self.supports_thinking,
            "settings": self.settings,
            "provenance": self.provenance,
            "advisories": self.advisories,
            "vram_fit": self.vram_fit,
            "config_origin_counts": self.config_origin_counts,
        }


class EffectiveConfigResolver:
    """Resolve benchmark settings across 5 tiers with explicit per-field provenance."""

    def __init__(
        self,
        *,
        priors_path: Path | None = None,
        index_store: Any | None = None,
    ) -> None:
        self.priors = load_architecture_priors(priors_path)
        self.index_store = index_store

    def resolve(
        self,
        *,
        model_id: str,
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        base_url: str = "",
        hardware: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
        runtime_obs: dict[str, Any] | None = None,
        weight_gib: float | None = None,
        params_b: float | None = None,
        quantization: str | None = None,
        architecture: str | None = None,
    ) -> ResolvedConfig:
        is_cli_runtime = runtime_id.endswith("_cli")
        is_hosted_openai = runtime_id == "openai_compat" and is_openai_hosted_url(base_url)
        hw = hardware or detect_hardware()
        if is_cli_runtime:
            hw_sig = "remote-cli-harness"
            vram_gib = 0.0
        elif is_hosted_openai:
            hw_sig = "remote-openai-api"
            vram_gib = 0.0
        else:
            hw_sig, vram_gib = reconcile_hardware_target(hw, runtime_obs)

        fam_id, fam_spec = infer_model_family(model_id, self.priors, architecture=architecture)
        resolved_params = parse_params_b(model_id, params_b)
        resolved_quant = parse_quant(model_id, quantization)
        is_moe = str(fam_spec.get("sparsity_profile") or "dense") != "dense"
        supports_thinking = bool(fam_spec.get("supports_thinking"))
        attn_family = str(fam_spec.get("attention_family") or "gqa")

        settings: dict[str, Any] = {}
        provenance: dict[str, dict[str, Any]] = {}
        advisories: list[dict[str, Any]] = []

        def _set(key: str, value: Any, tier: int, source: str, reason: str) -> None:
            settings[key] = value
            provenance[key] = {"value": value, "tier": tier, "source": source, "reason": reason}

        if is_cli_runtime or is_hosted_openai:
            # Remote CLI harnesses and hosted APIs do not expose local llama.cpp engine flags or GPU envelopes.
            for k, v in (overrides or {}).items():
                if v is not None:
                    _set(k, v, 5, "user_override", "explicit CLI/config override")
            note = (
                "remote CLI harness; local GPU envelope not applicable"
                if is_cli_runtime
                else "hosted API endpoint; local GPU envelope not applicable"
            )
            return ResolvedConfig(
                model_id=model_id,
                runtime_id=runtime_id,
                hardware_signature=hw_sig,
                role_id=role_id,
                family_id=fam_id,
                family_display_name=str(fam_spec.get("display_name") or fam_id),
                is_moe=is_moe,
                params_b=resolved_params,
                quantization=resolved_quant,
                supports_thinking=supports_thinking,
                settings=settings,
                provenance=provenance,
                advisories=advisories,
                vram_fit={"fits": True, "note": note},
            )

        # Tier 2: Architecture & Family Priors
        kv_policies = self.priors.get("kv_cache_policy") or {}
        small_floor = kv_policies.get("small_model_floor") or {}
        if not is_moe and resolved_params is not None and resolved_params < float(small_floor.get("max_params_b") or 8.0):
            kv_pol = small_floor
            kv_reason = f"small dense floor (<{small_floor.get('max_params_b', 8)}B)"
        else:
            kv_pol = kv_policies.get(str(fam_spec.get("default_kv_policy") or "recommended_default")) or {}
            kv_reason = f"family prior ({fam_id})"

        batch, ubatch = (fam_spec.get("recommended_batch_ubatch") or [512, 512])[:2]
        _set("ctx_size", int(fam_spec.get("default_ctx_size") or 16384), 2, "family_prior", f"default ctx for {fam_id}")
        _set("batch_size", int(batch), 2, "family_prior", f"default batch for {fam_id}")
        _set("ubatch_size", int(ubatch), 2, "family_prior", f"default ubatch for {fam_id}")
        _set("cache_type_k", str(kv_pol.get("cache_type_k") or "q8_0"), 2, "family_prior", kv_reason)
        _set("cache_type_v", str(kv_pol.get("cache_type_v") or "q8_0"), 2, "family_prior", kv_reason)
        _set("flash_attn", bool(kv_pol.get("flash_attn", True)), 2, "family_prior", kv_reason)
        _set("parallel", min(2, int(fam_spec.get("max_parallel_slots") or 1)) if is_moe else 1, 2, "family_prior", "MoE slot cap" if is_moe else "dense default")
        _set("n_gpu_layers", 99 if vram_gib > 0 else 0, 4, "hardware_envelope", "full GPU offload when GPU detected" if vram_gib > 0 else "CPU-only host")

        # Quant floor advisory
        q_bits = estimate_quant_bits(resolved_quant)
        if q_bits is not None and resolved_params is not None:
            for floor in self.priors.get("quantization_floors") or []:
                max_p = floor.get("max_params_b")
                if max_p is None or resolved_params <= float(max_p):
                    if q_bits < float(floor.get("warn_below_bits") or 0.0):
                        advisories.append(
                            {
                                "level": "warning",
                                "code": "below_quant_floor",
                                "message": f"{resolved_quant} (~{q_bits:.2f} bpw) is below recommended floor {floor.get('min_recommended_quant')} for {floor.get('id')}.",
                            }
                        )
                    break

        # Tier 3: Engine constraints
        if runtime_id == "openai_compat":
            for k in ("cache_type_k", "cache_type_v", "flash_attn", "batch_size", "ubatch_size", "n_gpu_layers"):
                provenance[k] = {
                    **provenance[k],
                    "tier": 3,
                    "source": "engine_constraint",
                    "reason": "advisory only on opaque openai_compat endpoint",
                }

        # Tier 1: Verified local evidence (overrides priors/envelope if present)
        verified_settings: dict[str, Any] = {}
        if self.index_store is not None and hasattr(self.index_store, "get_verified_working_config"):
            wc = self.index_store.get_verified_working_config(model_id, runtime_id, hw_sig)
            if isinstance(wc, dict) and isinstance(wc.get("settings"), dict):
                verified_settings = dict(wc["settings"])
                for k, v in verified_settings.items():
                    _set(k, v, 1, "verified_working_config", f"approved config from run {wc.get('run_id', 'local')}")

        # Tier 1b: Live managed runtime declared config (non-synthetic argv/props).
        # Adopted only for fields not explicitly overridden by the user so explicit
        # user declarations remain strictly fail-closed in postflight conformance.
        runtime_declared = extract_runtime_declared_settings(runtime_obs)
        if runtime_declared:
            rt_source = str(
                (runtime_obs or {}).get("source")
                or (runtime_obs or {}).get("resolution_source")
                or (runtime_obs or {}).get("ctx_per_slot_source")
                or ("live" if ((runtime_obs or {}).get("server_props") or (runtime_obs or {}).get("argv")) else "declared")
            ).strip()
            rt_hash = str((runtime_obs or {}).get("config_sha256") or "").strip()
            rt_reason = f"live managed runtime config (source={rt_source}" + (f", sha={rt_hash[:12]}" if rt_hash else "") + ")"
            drifted_from_verified: list[str] = []
            for k, v in runtime_declared.items():
                if k in verified_settings and str(verified_settings[k]).lower() != str(v).lower():
                    drifted_from_verified.append(f"{k}: verified={verified_settings[k]} live={v}")
                _set(k, v, 1, "runtime_declared", rt_reason)
            if drifted_from_verified:
                advisories.append(
                    {
                        "level": "warning",
                        "code": "runtime_differs_from_verified_config",
                        "message": "Live managed runtime differs from last verified working config: "
                        + ", ".join(sorted(drifted_from_verified)),
                    }
                )

        # Tier 5: Explicit user overrides (highest precedence)
        for k, v in (overrides or {}).items():
            if v is not None:
                _set(k, v, 5, "user_override", "explicit CLI/config override")

        # Policy advisory for symmetric q4_0/q4_0 KV cache on reasoning models
        kv_pair = f"{str(settings.get('cache_type_k', '')).lower()}/{str(settings.get('cache_type_v', '')).lower()}"
        avoid_list = set(kv_policies.get("avoid_when_reasoning") or [])
        if supports_thinking and kv_pair in avoid_list:
            advisories.append(
                {
                    "level": "warning",
                    "code": "kv_q4_on_reasoning",
                    "message": f"KV cache {kv_pair} may degrade accuracy on reasoning model family '{fam_id}'.",
                }
            )

        # VRAM fit estimate
        est_weight = weight_gib
        if est_weight is None and resolved_params is not None:
            bpw = q_bits or 4.85
            est_weight = round(resolved_params * bpw / 8.0, 2)
        kv_geom = fam_spec.get("kv_geometry") if isinstance(fam_spec.get("kv_geometry"), dict) else {}
        kv_gib = estimate_kv_gib(
            ctx_size=int(settings.get("ctx_size") or 16384),
            params_b=resolved_params,
            attention_family=attn_family,
            cache_type_k=str(settings.get("cache_type_k") or "q8_0"),
            cache_type_v=str(settings.get("cache_type_v") or "q8_0"),
            n_layers=kv_geom.get("n_layers"),
            n_kv_heads=kv_geom.get("n_kv_heads"),
            head_dim=kv_geom.get("head_dim"),
            sliding_window=kv_geom.get("sliding_window"),
            n_swa_layers=kv_geom.get("n_swa_layers"),
            n_full_layers=kv_geom.get("n_full_layers"),
        )
        scratch_gib = estimate_compute_scratch_gib(
            batch_size=int(settings.get("batch_size") or 512),
            ctx_size=int(settings.get("ctx_size") or 16384),
        )
        vram_fit = (
            estimate_vram_fit(
                weight_gib=est_weight,
                kv_gib=kv_gib,
                scratch_gib=scratch_gib,
                available_vram_gib=vram_gib,
            )
            if est_weight is not None
            else {"fits": True, "note": "weight size unknown; skipped fit block", "kv_gib": kv_gib, "scratch_gib": scratch_gib}
        )

        origin_counts: dict[str, int] = {}
        for meta in provenance.values():
            src = str(meta.get("source") or "unknown")
            origin_counts[src] = origin_counts.get(src, 0) + 1

        return ResolvedConfig(
            model_id=model_id,
            runtime_id=runtime_id,
            hardware_signature=hw_sig,
            role_id=role_id,
            family_id=fam_id,
            family_display_name=str(fam_spec.get("display_name") or fam_id),
            is_moe=is_moe,
            params_b=resolved_params,
            quantization=resolved_quant,
            supports_thinking=supports_thinking,
            settings=settings,
            provenance=provenance,
            advisories=advisories,
            vram_fit=vram_fit,
            config_origin_counts=origin_counts,
        )
