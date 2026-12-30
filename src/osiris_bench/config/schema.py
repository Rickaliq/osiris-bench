"""User-facing osiris.yaml configuration loader and generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from osiris_bench.constants import SCHEMA_CONFIG, SCHEMA_MATRIX, canonical_sha256, normalize_nudge_config
from osiris_bench.hardware.probe import detect_hardware
from osiris_bench.store.index import default_index_db, default_runs_dir

DEFAULT_CONFIG_PATH = Path("osiris.yaml")
ALLOWED_MATRIX_STAGES: frozenset[str] = frozenset({"A", "B", "C"})


def compute_config_profile_sha256(profile: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 over canonical config-profile fields."""
    canonical = {
        "eval_layer": profile.get("eval_layer"),
        "tool_surface": profile.get("tool_surface"),
        "tool_protocol": profile.get("tool_protocol"),
        "harness_id": profile.get("harness_id"),
        "layer_preset": profile.get("layer_preset"),
        "nudge_policy": profile.get("nudge_policy"),
        "nudge_retries_max": int(profile.get("nudge_retries_max") or 0),
        "overrides": dict(profile.get("overrides") or {}),
        "adapter_options": dict(profile.get("adapter_options") or {}),
    }
    return canonical_sha256(canonical)


def validate_matrix_spec(raw: dict[str, Any], *, known_roles: set[str] | None = None) -> dict[str, Any]:
    """Validate an osiris-matrix/v1 experiment matrix spec fail-closed."""
    if not isinstance(raw, dict):
        raise ValueError("Matrix spec must be a mapping")
    schema_ver = str(raw.get("schema_version") or SCHEMA_MATRIX).strip()
    if schema_ver != SCHEMA_MATRIX:
        raise ValueError(f"Unsupported matrix schema_version {schema_ver!r}; expected {SCHEMA_MATRIX!r}")
    matrix_id = str(raw.get("matrix_id") or "").strip()
    if not matrix_id:
        raise ValueError("Matrix spec requires non-empty 'matrix_id'")
    role_id = str(raw.get("role_id") or "router_triage").strip()
    if known_roles is not None and role_id not in known_roles:
        raise ValueError(f"Unknown role_id {role_id!r}; expected one of {sorted(known_roles)}")
    raw_conditions = raw.get("conditions")
    if not isinstance(raw_conditions, list) or len(raw_conditions) < 2:
        raise ValueError("Matrix spec requires at least 2 entries in 'conditions'")
    base_overrides = dict(raw.get("base_overrides") or {})
    if not isinstance(raw.get("base_overrides") or {}, dict):
        raise ValueError("'base_overrides' must be a mapping")
    seen_ids: set[str] = set()
    conditions: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_conditions):
        if not isinstance(entry, dict):
            raise ValueError(f"conditions[{idx}] must be a mapping")
        cid = str(entry.get("id") or entry.get("label") or "").strip()
        if not cid:
            raise ValueError(f"conditions[{idx}] requires non-empty 'id' or 'label'")
        if cid in seen_ids:
            raise ValueError(f"Duplicate condition id {cid!r} in matrix {matrix_id!r}")
        seen_ids.add(cid)
        stage = str(entry.get("stage") or ("A" if idx == 0 else "B")).strip().upper()
        if stage not in ALLOWED_MATRIX_STAGES:
            raise ValueError(f"Invalid stage {stage!r} in condition {cid!r}; expected {sorted(ALLOWED_MATRIX_STAGES)}")
        n_pol, n_ret = normalize_nudge_config(
            entry.get("nudge_policy"),
            int(entry["nudge_retries"]) if entry.get("nudge_retries") is not None else None,
        )
        cond_overrides = dict(entry.get("overrides") or {})
        cond_opts = dict(entry.get("adapter_options") or {})
        merged_overrides = {**base_overrides, **cond_overrides}
        profile_id = str(entry.get("config_profile_id") or cid).strip()
        profile_sha = str(entry.get("config_profile_sha256") or "").strip() or compute_config_profile_sha256(
            {
                "eval_layer": entry.get("eval_layer"),
                "tool_surface": entry.get("tool_surface"),
                "tool_protocol": entry.get("tool_protocol"),
                "harness_id": entry.get("harness_id"),
                "layer_preset": entry.get("layer_preset"),
                "nudge_policy": n_pol,
                "nudge_retries_max": n_ret,
                "overrides": merged_overrides,
                "adapter_options": cond_opts,
            }
        )
        norm: dict[str, Any] = {
            **entry,
            "id": cid,
            "label": cid,
            "stage": stage,
            "nudge_policy": n_pol,
            "nudge_retries": n_ret,
            "overrides": merged_overrides,
            "adapter_options": cond_opts,
            "config_profile_id": profile_id,
            "config_profile_sha256": profile_sha,
        }
        conditions.append(norm)
    packs = [str(p).strip() for p in (raw.get("packs") or []) if str(p).strip()]
    force_include = [str(x).strip() for x in (raw.get("force_include") or []) if str(x).strip()]
    runtime_contract: dict[str, Any] | None = None
    raw_contract = raw.get("runtime_contract")
    if raw_contract is not None:
        if not isinstance(raw_contract, dict):
            raise ValueError("'runtime_contract' must be a mapping")
        runtime_contract = {}
        for int_key in ("ctx_per_slot", "parallel"):
            if raw_contract.get(int_key) is not None:
                iv = int(raw_contract[int_key])
                if iv <= 0:
                    raise ValueError(f"runtime_contract.{int_key} must be > 0, got {iv}")
                runtime_contract[int_key] = iv
        if raw_contract.get("warmups") is not None:
            wv = int(raw_contract["warmups"])
            if wv < 0:
                raise ValueError(f"runtime_contract.warmups must be >= 0, got {wv}")
            runtime_contract["warmups"] = wv
        if raw_contract.get("temperature") is not None:
            tv = float(raw_contract["temperature"])
            if tv < 0:
                raise ValueError(f"runtime_contract.temperature must be >= 0, got {tv}")
            runtime_contract["temperature"] = tv
        if raw_contract.get("top_p") is not None:
            tp = float(raw_contract["top_p"])
            if not (0.0 < tp <= 1.0):
                raise ValueError(f"runtime_contract.top_p must be in (0, 1], got {tp}")
            runtime_contract["top_p"] = tp
        for pos_float_key in ("max_turn_wall_s", "stream_idle_timeout_s"):
            if raw_contract.get(pos_float_key) is not None:
                fv = float(raw_contract[pos_float_key])
                if fv <= 0:
                    raise ValueError(f"runtime_contract.{pos_float_key} must be > 0, got {fv}")
                runtime_contract[pos_float_key] = fv
        if raw_contract.get("thinking_policy") is not None:
            runtime_contract["thinking_policy"] = str(raw_contract["thinking_policy"]).strip()
    model_limitations: dict[str, Any] | None = None
    raw_lims = raw.get("model_limitations")
    if raw_lims is not None:
        if not isinstance(raw_lims, dict):
            raise ValueError("'model_limitations' must be a mapping")
        model_limitations = dict(raw_lims)
    eff_warmups = int(raw.get("warmups") if raw.get("warmups") is not None else 0)
    if runtime_contract is not None and raw.get("warmups") is None and runtime_contract.get("warmups") is not None:
        eff_warmups = int(runtime_contract["warmups"])
    return {
        "schema_version": SCHEMA_MATRIX,
        "matrix_id": matrix_id,
        "role_id": role_id,
        "model_id": str(raw.get("model_id") or "").strip() or None,
        "runtime_id": str(raw.get("runtime_id") or "openai_compat").strip(),
        "mode": str(raw.get("mode") or "remote").strip(),
        "base_url": str(raw.get("base_url") or "").strip() or None,
        "suite": str(raw.get("suite") or "").strip() or None,
        "packs": packs,
        "warmups": eff_warmups,
        "repetitions": int(raw.get("repetitions") if raw.get("repetitions") is not None else 1),
        "enforce_schema": str(raw.get("enforce_schema") or "off").strip(),
        "base_overrides": base_overrides,
        "min_max_tokens": (
            int(raw["min_max_tokens"])
            if raw.get("min_max_tokens") is not None and int(raw["min_max_tokens"]) > 0
            else None
        ),
        "force_include": force_include,
        **({"runtime_contract": runtime_contract} if runtime_contract is not None else {}),
        **({"model_limitations": model_limitations} if model_limitations is not None else {}),
        "conditions": conditions,
    }


def load_matrix_spec(path: Path, *, known_roles: set[str] | None = None) -> dict[str, Any]:
    """Load and validate an osiris-matrix/v1 YAML or JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Matrix spec not found: {path}")
    text = path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid matrix spec in {path}: expected mapping")
    return validate_matrix_spec(raw, known_roles=known_roles)


def build_default_config(
    *,
    hardware: dict[str, Any] | None = None,
    base_url: str = "http://127.0.0.1:8080/v1",
    runtime: str = "openai_compat",
    runs_dir: str | None = None,
    index_db: str | None = None,
) -> dict[str, Any]:
    """Build a portable starter osiris.yaml config from auto-detected hardware."""
    hw = hardware or detect_hardware()
    resolved_runs_dir = runs_dir if runs_dir is not None else str(default_runs_dir())
    resolved_index_db = index_db if index_db is not None else str(default_index_db())
    return {
        "schema_version": SCHEMA_CONFIG,
        "defaults": {
            "runtime": runtime,
            "base_url": base_url,
            "api_key_env": "OPENAI_API_KEY",
            "mode": "remote" if (runtime == "openai_compat" or runtime.endswith("_cli")) else "strict",
            "runs_dir": resolved_runs_dir,
            "index_db": resolved_index_db,
        },
        "hardware": {
            "detected_signature": hw.get("hardware_signature"),
            "os_family": hw.get("os_family"),
            "arch": hw.get("arch"),
            "cpu_threads": hw.get("cpu_threads"),
            "ram_total_gib": hw.get("ram_total_gib"),
            "primary_vram_gib": hw.get("primary_vram_gib"),
            "gpus": hw.get("gpus") or [],
            "custom_lanes": {},
        },
        "overrides": {},
    }


def write_config(config: dict[str, Any], path: Path = DEFAULT_CONFIG_PATH) -> Path:
    """Write osiris.yaml cleanly and return its resolved path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path.resolve()


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load osiris.yaml if present, else return an empty dict."""
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid config YAML in {path}: expected mapping")
    return raw
