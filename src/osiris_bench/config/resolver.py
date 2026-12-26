"""5-tier EffectiveConfigResolver with per-field provenance.

Cascade order (lowest to highest precedence):
  Tier 4: Hardware Envelope (VRAM headroom & safe context)
  Tier 3: Engine Constraints (unsupported flag stripping / prerequisites)
  Tier 2: Architecture & Family Priors (architecture_priors.yaml)
  Tier 1: Verified Local Evidence (osiris.sqlite3 working configs)
  Tier 5: Explicit User Overrides (with non-blocking policy advisories)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from osiris_bench.adapters.openai_compat import is_openai_hosted_url
from osiris_bench.hardware.memory import estimate_compute_scratch_gib, estimate_kv_gib
from osiris_bench.hardware.probe import detect_hardware, estimate_vram_fit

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
    m = _PARAM_RE.search(model_id or "")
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
        "recommended_batch_ubatch": [512, 256],
    }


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
            hw_sig = str(hw.get("hardware_signature") or "unknown")
            vram_gib = float(hw.get("primary_vram_gib") or 0.0)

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

        batch, ubatch = (fam_spec.get("recommended_batch_ubatch") or [512, 256])[:2]
        _set("ctx_size", int(fam_spec.get("default_ctx_size") or 16384), 2, "family_prior", f"default ctx for {fam_id}")
        _set("batch_size", int(batch), 2, "family_prior", f"default batch for {fam_id}")
        _set("ubatch_size", int(ubatch), 2, "family_prior", f"default ubatch for {fam_id}")
        _set("cache_type_k", str(kv_pol.get("cache_type_k") or "q8_0"), 2, "family_prior", kv_reason)
        _set("cache_type_v", str(kv_pol.get("cache_type_v") or "q4_0"), 2, "family_prior", kv_reason)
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
        if self.index_store is not None and hasattr(self.index_store, "get_verified_working_config"):
            wc = self.index_store.get_verified_working_config(model_id, runtime_id, hw_sig)
            if isinstance(wc, dict) and isinstance(wc.get("settings"), dict):
                for k, v in wc["settings"].items():
                    _set(k, v, 1, "verified_working_config", f"approved config from run {wc.get('run_id', 'local')}")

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
        kv_gib = estimate_kv_gib(
            ctx_size=int(settings.get("ctx_size") or 16384),
            params_b=resolved_params,
            attention_family=attn_family,
            cache_type_k=str(settings.get("cache_type_k") or "q8_0"),
            cache_type_v=str(settings.get("cache_type_v") or "q4_0"),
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
        )
