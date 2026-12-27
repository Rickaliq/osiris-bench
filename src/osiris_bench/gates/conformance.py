"""Applied-config conformance adapters verifying declared settings against runtime observations."""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from typing import Any

from osiris_bench.plugins import discover_conformance_adapters

ConformanceAdapterFn = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
_CONFORMANCE_ADAPTERS: dict[str, ConformanceAdapterFn] = {}


def register_conformance_adapter(name: str, fn: ConformanceAdapterFn) -> None:
    _CONFORMANCE_ADAPTERS[str(name).strip()] = fn


def _extract_cli_flag(text: str, *flags: str) -> str | None:
    for flag in flags:
        m = re.search(rf"(?:^|\s){re.escape(flag)}(?:\s+|=)([^\s]+)", text)
        if m:
            return m.group(1).strip()
    return None


def parse_llama_family_conformance(
    expected_settings: dict[str, Any],
    runtime_obs: dict[str, Any],
) -> dict[str, Any]:
    """Verify llama.cpp-family applied settings via /props, /slots, or server logs."""
    logs = str(runtime_obs.get("server_logs") or "")
    props = runtime_obs.get("server_props") or {}
    slots = runtime_obs.get("server_slots") or []
    slot0 = slots[0] if isinstance(slots, list) and slots else {}
    cli_text = str(runtime_obs.get("cli_args") or "")
    if not cli_text and isinstance(runtime_obs.get("argv"), (list, tuple)) and runtime_obs["argv"]:
        cli_text = shlex.join(str(x) for x in runtime_obs["argv"])
    combined = f"{cli_text}\n{logs}".strip()

    if not props and not slots and not combined:
        return {
            "status": "APPLIED_UNVERIFIED",
            "adapter": "llama_server",
            "observed": {},
            "mismatches": ["No /props, /slots, or server logs available to verify applied config"],
        }

    observed: dict[str, Any] = {}
    mismatches: list[str] = []
    default_gen = props.get("default_generation_settings") if isinstance(props.get("default_generation_settings"), dict) else {}

    # 1. Context size (n_ctx)
    obs_ctx = props.get("n_ctx")
    if obs_ctx is None:
        per_slot_ctx = default_gen.get("n_ctx") or (slot0.get("n_ctx") if isinstance(slot0, dict) else None)
        if per_slot_ctx is not None:
            total_slots = int(props.get("total_slots") or (len(slots) if isinstance(slots, list) and slots else 0) or expected_settings.get("parallel") or 1)
            obs_ctx = int(per_slot_ctx) * total_slots if total_slots > 1 else int(per_slot_ctx)
    if obs_ctx is None and combined:
        m = re.search(r"n_ctx\s*=\s*(\d+)", combined)
        if m:
            obs_ctx = int(m.group(1))
        else:
            cli_ctx = _extract_cli_flag(combined, "--ctx-size", "-c")
            if cli_ctx and cli_ctx.isdigit():
                obs_ctx = int(cli_ctx)
    if obs_ctx is not None:
        observed["ctx_size"] = int(obs_ctx)
    exp_ctx = expected_settings.get("ctx_size")
    if exp_ctx is not None:
        if obs_ctx is None:
            mismatches.append("ctx_size not observed in runtime props/slots/logs")
        elif int(obs_ctx) < int(exp_ctx):
            mismatches.append(f"applied ctx_size ({obs_ctx}) < declared ctx_size ({exp_ctx})")

    # 2. KV cache types
    for key, log_pat, flags in (
        ("cache_type_k", r"(?:type_k|cache_type_k)\s*[=:]\s*([a-z0-9_]+)", ("--cache-type-k", "-ctk")),
        ("cache_type_v", r"(?:type_v|cache_type_v)\s*[=:]\s*([a-z0-9_]+)", ("--cache-type-v", "-ctv")),
    ):
        obs_val = props.get(key)
        if obs_val is None and combined:
            m = re.search(log_pat, combined, re.IGNORECASE)
            obs_val = m.group(1).lower() if m else _extract_cli_flag(combined, *flags)
        if obs_val is not None:
            observed[key] = str(obs_val).lower()
            exp_val = expected_settings.get(key)
            if exp_val is not None and str(obs_val).lower() != str(exp_val).lower():
                mismatches.append(f"applied {key} ({obs_val}) != declared ({exp_val})")

    # 3. Flash attention
    exp_fa = expected_settings.get("flash_attn")
    obs_fa = props.get("flash_attn")
    if obs_fa is None and combined:
        m = re.search(r"flash_attn\s*=\s*(1|0|true|false|on|off|enabled|disabled)", combined, re.IGNORECASE)
        if m:
            obs_fa = m.group(1).lower() in {"1", "true", "on", "enabled"}
        else:
            cli_fa = _extract_cli_flag(combined, "--flash-attn", "-fa")
            if cli_fa is not None:
                obs_fa = cli_fa.lower() in {"1", "true", "on", "enabled"}
    if obs_fa is not None:
        observed["flash_attn"] = bool(obs_fa)
        if exp_fa is not None and bool(obs_fa) != (
            str(exp_fa).lower() in {"1", "true", "on", "enabled"} if not isinstance(exp_fa, bool) else exp_fa
        ):
            mismatches.append(f"applied flash_attn ({obs_fa}) != declared ({exp_fa})")

    # 4. Batch / micro-batch / GPU layers
    for key, prop_key, log_pat, flags in (
        ("batch_size", "n_batch", r"n_batch\s*[=:]\s*(\d+)", ("--batch-size", "-b")),
        ("ubatch_size", "n_ubatch", r"n_ubatch\s*[=:]\s*(\d+)", ("--ubatch-size", "-ub")),
        ("n_gpu_layers", "n_gpu_layers", r"n_gpu_layers\s*[=:]\s*(\d+)", ("--n-gpu-layers", "-ngl")),
    ):
        obs_int = props.get(prop_key) or default_gen.get(prop_key)
        if obs_int is None and combined:
            m = re.search(log_pat, combined, re.IGNORECASE)
            if m:
                obs_int = int(m.group(1))
            else:
                cli_int = _extract_cli_flag(combined, *flags)
                if cli_int is not None and cli_int.lstrip("-").isdigit():
                    obs_int = int(cli_int)
        if obs_int is not None:
            observed[key] = int(obs_int)
            exp_int = expected_settings.get(key)
            if exp_int is not None and int(obs_int) != int(exp_int):
                mismatches.append(f"applied {key} ({obs_int}) != declared ({exp_int})")

    return {
        "status": "FAILED" if mismatches else "VERIFIED",
        "adapter": "llama_server",
        "observed": observed,
        "mismatches": mismatches,
    }


def unverified_conformance_adapter(
    expected_settings: dict[str, Any],
    runtime_obs: dict[str, Any],
) -> dict[str, Any]:
    return {
        "status": "APPLIED_UNVERIFIED",
        "adapter": "unverified",
        "observed": {},
        "mismatches": ["Runtime does not expose applied-config conformance metadata"],
    }


def get_conformance_adapter(adapter_id: str) -> ConformanceAdapterFn:
    if not _CONFORMANCE_ADAPTERS:
        _CONFORMANCE_ADAPTERS["llama_server"] = parse_llama_family_conformance
        _CONFORMANCE_ADAPTERS["openai_compat"] = unverified_conformance_adapter
        _CONFORMANCE_ADAPTERS["claude_cli"] = unverified_conformance_adapter
        _CONFORMANCE_ADAPTERS["agy_cli"] = unverified_conformance_adapter
        _CONFORMANCE_ADAPTERS["codex_cli"] = unverified_conformance_adapter
        for name, fn in discover_conformance_adapters().items():
            _CONFORMANCE_ADAPTERS.setdefault(name, fn)
    return _CONFORMANCE_ADAPTERS.get(adapter_id, unverified_conformance_adapter)
