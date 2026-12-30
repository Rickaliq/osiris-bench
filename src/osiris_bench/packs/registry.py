"""Role catalog and hash-pinned declarative probe pack loader/validator."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from osiris_bench.constants import (
    ID_RE,
    SCHEMA_PROBE_PACK,
    SCHEMA_ROLE_SPEC,
    SHA256_RE,
    SUPPORTED_CAPABILITIES,
    SUPPORTED_GRADERS,
    SUPPORTED_MODALITIES,
    canonical_sha256,
)
from osiris_bench.plugins import discover_plugin_probe_packs

BUILTIN_PACKS_DIR = Path(__file__).resolve().parent / "builtin"
ROLES_YAML_PATH = Path(__file__).resolve().parent.parent / "config" / "roles.yaml"
SUITES_YAML_PATH = Path(__file__).resolve().parent.parent / "config" / "suites.yaml"


@lru_cache(maxsize=4)
def load_suites(path: Path | None = None) -> dict[str, Any]:
    target = path or SUITES_YAML_PATH
    if not target.is_file():
        return {"tiers": {}, "capability_axes": {}, "suites": {}}
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return raw if isinstance(raw, dict) else {"tiers": {}, "capability_axes": {}, "suites": {}}


def resolve_suite_packs(
    *,
    suite_id: str | None = None,
    tiers: list[str] | None = None,
) -> list[str]:
    """Resolve a named suite and/or list of target tiers (T0..T3) into pack IDs."""
    cfg = load_suites()
    selected: list[str] = []
    if suite_id:
        suites = cfg.get("suites") or {}
        key = str(suite_id).strip().lower()
        if key not in suites:
            raise ValueError(f"Unknown suite {suite_id!r}. Available: {sorted(suites)}")
        for pid in suites[key].get("packs") or []:
            if pid not in selected:
                selected.append(str(pid))
    if tiers:
        wanted = {t.strip().upper() for t in tiers if t.strip()}
        for meta in list_probe_packs():
            tier = str(meta.get("target_tier") or "T0").upper()
            if tier in wanted and meta["pack_id"] not in selected:
                selected.append(meta["pack_id"])
    return selected


@lru_cache(maxsize=4)
def load_roles(path: Path | None = None) -> dict[str, dict[str, Any]]:
    target = path or ROLES_YAML_PATH
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    roles = raw.get("roles") if isinstance(raw, dict) else None
    if not isinstance(roles, dict):
        raise ValueError(f"Invalid roles YAML in {target}")
    return roles


def resolve_role_spec(role_id: str) -> dict[str, Any]:
    """Normalize a built-in role ID into an osiris-role-requirement/v1 dict."""
    roles = load_roles()
    key = str(role_id or "").strip().lower()
    if key not in roles:
        raise ValueError(f"Unknown role_id {role_id!r}. Available: {sorted(roles)}")
    raw = roles[key]
    return {
        "schema_version": SCHEMA_ROLE_SPEC,
        "role_id": key,
        "label": str(raw.get("label") or key),
        "description": str(raw.get("description") or ""),
        "modality": str(raw.get("modality") or "text"),
        "required_capabilities": list(raw.get("required_capabilities") or []),
        "min_vram_gib": float(raw.get("min_vram_gib") or 0.0),
        "slas": dict(raw.get("slas") or {}),
        "probe_packs": list(raw.get("probe_packs") or []),
    }


def validate_probe_pack(pack: dict[str, Any]) -> list[str]:
    """Validate an osiris-probe-pack/v1 dict including strict rubric SHA-256 verification."""
    errors: list[str] = []
    if not isinstance(pack, dict):
        return ["probe pack must be a JSON object"]
    if pack.get("schema_version") != SCHEMA_PROBE_PACK:
        errors.append(f"schema_version must be {SCHEMA_PROBE_PACK!r}")
    pid = pack.get("pack_id")
    if not isinstance(pid, str) or not ID_RE.fullmatch(pid):
        errors.append("pack_id must be a valid identifier")
    if pack.get("modality") not in SUPPORTED_MODALITIES:
        errors.append(f"modality must be one of {sorted(SUPPORTED_MODALITIES)}")
    for cap in pack.get("covers_capabilities") or []:
        if cap not in SUPPORTED_CAPABILITIES:
            errors.append(f"unsupported capability {cap!r}")
    probes = pack.get("probes")
    if not isinstance(probes, list) or not probes:
        errors.append("probes must be a non-empty list")
        return errors
    for idx, probe in enumerate(probes):
        if not isinstance(probe, dict):
            errors.append(f"probes[{idx}] must be an object")
            continue
        if not isinstance(probe.get("probe_id"), str) or not ID_RE.fullmatch(probe["probe_id"]):
            errors.append(f"probes[{idx}].probe_id is invalid")
        if probe.get("grader") not in SUPPORTED_GRADERS:
            errors.append(f"probes[{idx}].grader unsupported: {probe.get('grader')!r}")
        rubric = probe.get("rubric")
        if not isinstance(rubric, dict):
            errors.append(f"probes[{idx}].rubric must be an object")
            continue
        rec_sha = str(probe.get("rubric_sha256") or "")
        if not SHA256_RE.fullmatch(rec_sha):
            errors.append(f"probes[{idx}].rubric_sha256 must be a 64-char lowercase hex SHA-256")
        else:
            actual_sha = canonical_sha256(rubric)
            if rec_sha != actual_sha:
                errors.append(
                    f"probes[{idx}] ({probe.get('probe_id')}) rubric_sha256 mismatch: expected {actual_sha}, got {rec_sha}"
                )
        if probe.get("grader") == "pytest_exec":
            harness = str(rubric.get("test_harness") or "").strip()
            if harness and not re.search(r"^\s*(?:async\s+)?def\s+test_|^\s*class\s+Test", harness, re.MULTILINE):
                errors.append(
                    f"probes[{idx}] ({probe.get('probe_id')}) pytest_exec test_harness has no def test_* or class Test* (causes pytest exit code 5)"
                )
    return errors


def _iter_pack_files() -> list[Path]:
    files = sorted(BUILTIN_PACKS_DIR.glob("*.json")) if BUILTIN_PACKS_DIR.is_dir() else []
    files.extend(discover_plugin_probe_packs())
    return files


def list_probe_packs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in _iter_pack_files():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("pack_id"):
            raw_probes = [p for p in (obj.get("probes") or []) if isinstance(p, dict)]
            graders = sorted({str(p.get("grader")) for p in raw_probes if p.get("grader")})
            out.append(
                {
                    "pack_id": obj["pack_id"],
                    "version": obj.get("version", "1.0.0"),
                    "title": str(obj.get("title") or obj["pack_id"]),
                    "description": str(obj.get("description") or ""),
                    "capability_axis": obj.get("capability_axis"),
                    "target_tier": str(obj.get("target_tier") or "T0"),
                    "failure_mode": obj.get("failure_mode"),
                    "est_prompt_tokens": obj.get("est_prompt_tokens"),
                    "tags": list(obj.get("tags") or []),
                    "modality": obj.get("modality", "text"),
                    "covers_capabilities": list(obj.get("covers_capabilities") or []),
                    "graders": graders,
                    "probe_count": len(raw_probes),
                    "probes": [
                        {
                            "probe_id": str(p.get("probe_id") or ""),
                            "description": str(p.get("description") or ""),
                            "grader": str(p.get("grader") or ""),
                            "covers_capabilities": list(p.get("covers_capabilities") or []),
                        }
                        for p in raw_probes
                    ],
                    "path": str(path),
                }
            )
    return out


def load_probe_pack(pack_id_or_path: str | Path) -> dict[str, Any]:
    """Load and validate a probe pack by built-in/plugin pack_id or explicit JSON file path."""
    cand = Path(str(pack_id_or_path))
    if cand.is_file():
        obj = json.loads(cand.read_text(encoding="utf-8"))
    else:
        target_id = str(pack_id_or_path).strip()
        obj = None
        for path in _iter_pack_files():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("pack_id") == target_id:
                obj = data
                break
        if obj is None:
            raise FileNotFoundError(f"Probe pack not found: {pack_id_or_path!r}")
    errors = validate_probe_pack(obj)
    if errors:
        raise ValueError(f"Invalid probe pack {pack_id_or_path!r}: {'; '.join(errors)}")
    return obj
