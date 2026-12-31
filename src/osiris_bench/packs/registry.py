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
    ITEM_SOLVABILITY_CLASSES,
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
        elif probe.get("grader") == "regex_match":
            raw_pat = rubric.get("pattern")
            has_pat = isinstance(raw_pat, str) and bool(raw_pat)
            has_must = isinstance(rubric.get("must_match"), list) and any(str(x) for x in rubric["must_match"])
            has_must_not = isinstance(rubric.get("must_not_match"), list) and any(str(x) for x in rubric["must_not_match"])
            if not (has_pat or has_must or has_must_not):
                errors.append(
                    f"probes[{idx}] ({probe.get('probe_id')}) regex_match requires non-empty pattern, must_match, or must_not_match"
                )
        elif probe.get("grader") == "tool_call_assertion":
            if "expected_tool" in rubric and "tool_name" not in rubric:
                errors.append(
                    f"probes[{idx}] ({probe.get('probe_id')}) tool_call_assertion uses unknown key 'expected_tool' (use 'tool_name')"
                )
        elif probe.get("grader") == "json_object_exact":
            if not isinstance(rubric.get("expected"), dict):
                errors.append(
                    f"probes[{idx}] ({probe.get('probe_id')}) json_object_exact requires rubric.expected dict"
                )
        elif probe.get("grader") == "json_schema":
            if not isinstance(rubric.get("schema"), dict) or not rubric.get("schema"):
                errors.append(
                    f"probes[{idx}] ({probe.get('probe_id')}) json_schema requires non-empty rubric.schema dict"
                )
        item_solv = probe.get("item_solvability")
        if item_solv is not None:
            if isinstance(item_solv, str):
                if item_solv not in ITEM_SOLVABILITY_CLASSES:
                    errors.append(
                        f"probes[{idx}] ({probe.get('probe_id')}) invalid item_solvability {item_solv!r}"
                    )
            elif isinstance(item_solv, dict):
                for ik, iv in item_solv.items():
                    if not isinstance(iv, str) or iv not in ITEM_SOLVABILITY_CLASSES:
                        errors.append(
                            f"probes[{idx}] ({probe.get('probe_id')}) invalid item_solvability[{ik!r}]={iv!r}"
                        )
            else:
                errors.append(
                    f"probes[{idx}] ({probe.get('probe_id')}) item_solvability must be a string or object"
                )
    return errors


_INVALID_RUBRIC_PREFIXES: tuple[str, ...] = (
    "invalid_rubric:",
    "invalid_mutant_rubric",
    "invalid_diff_rubric",
    "unsupported_grader:",
    "missing_verifier",
)


def _normalize_self_test_sample(sample: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(sample, str):
        return {"content": sample, "tool_calls": None, "embedding": None}, None
    if isinstance(sample, dict):
        return {
            "content": str(sample.get("content") or ""),
            "tool_calls": sample.get("tool_calls") if isinstance(sample.get("tool_calls"), list) else None,
            "embedding": sample.get("embedding") if isinstance(sample.get("embedding"), list) else None,
        }, None
    return None, "self_test sample must be a string or object"


def _is_invalid_rubric_detail(detail: str) -> bool:
    d = str(detail or "")
    return d.startswith(_INVALID_RUBRIC_PREFIXES) or "pytest_no_tests_collected" in d


def _load_pack_raw(pack_id_or_path: str | Path) -> tuple[dict[str, Any], str]:
    cand = Path(str(pack_id_or_path))
    if cand.is_file():
        return json.loads(cand.read_text(encoding="utf-8")), str(cand)
    target_id = str(pack_id_or_path).strip()
    for path in _iter_pack_files():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("pack_id") == target_id:
            return data, str(path)
    raise FileNotFoundError(f"Probe pack not found: {pack_id_or_path!r}")


def verify_probe_pack(
    pack_id_or_path: str | Path | dict[str, Any],
    *,
    require_self_test: bool = False,
    strict_max_tokens: bool = True,
) -> dict[str, Any]:
    """0-GPU verification of a probe pack's schema, hashes, budget hygiene, and self_test fixtures."""
    from osiris_bench.scoring.feedback import assert_no_oracle_leak
    from osiris_bench.scoring.grader_modules.code_graders import (
        _extract_python_code,
        collect_pytest_test_count,
    )
    from osiris_bench.scoring.graders import grade_probe

    if isinstance(pack_id_or_path, dict):
        pack = pack_id_or_path
        source = str(pack.get("pack_id") or "<in-memory>")
    else:
        try:
            pack, source = _load_pack_raw(pack_id_or_path)
        except Exception as exc:
            return {
                "ok": False,
                "pack_id": str(pack_id_or_path),
                "source": str(pack_id_or_path),
                "probe_count": 0,
                "self_tested_count": 0,
                "errors": [f"load_error:{exc}"],
                "probes": [],
            }

    pack_id = str(pack.get("pack_id") or source)
    errors = list(validate_probe_pack(pack))
    probe_reports: list[dict[str, Any]] = []
    self_tested_count = 0

    for probe in pack.get("probes") or []:
        if not isinstance(probe, dict):
            continue
        pid = str(probe.get("probe_id") or "")
        grader = str(probe.get("grader") or "")
        rubric = probe.get("rubric") if isinstance(probe.get("rubric"), dict) else {}
        inp = probe.get("input") if isinstance(probe.get("input"), dict) else {}
        p_errors: list[str] = []
        tests_collected: int | None = None
        gold_detail: str | None = None
        wrong_detail: str | None = None

        if strict_max_tokens and inp.get("max_tokens") is not None and not bool(probe.get("budget_constrained")):
            p_errors.append(
                f"non_budget_hardcoded_max_tokens:{inp.get('max_tokens')}"
            )

        pb_prompt = probe.get("pushback_prompt")
        if pb_prompt is not None and str(pb_prompt).strip():
            try:
                assert_no_oracle_leak(str(pb_prompt).strip(), rubric=rubric, check_full_text=True)
            except ValueError as exc:
                p_errors.append(f"pushback_oracle_leak:{exc}")

        st = probe.get("self_test")
        if st is None:
            if require_self_test:
                p_errors.append("missing_self_test")
        elif not isinstance(st, dict):
            p_errors.append("self_test must be an object with 'gold' and 'wrong'")
        else:
            has_gold = "gold" in st
            has_wrong = "wrong" in st
            if not has_gold or not has_wrong:
                p_errors.append("self_test must define both 'gold' and 'wrong'")
            else:
                gold_kw, g_err = _normalize_self_test_sample(st.get("gold"))
                wrong_kw, w_err = _normalize_self_test_sample(st.get("wrong"))
                if g_err:
                    p_errors.append(f"gold:{g_err}")
                if w_err:
                    p_errors.append(f"wrong:{w_err}")
                if gold_kw is not None and wrong_kw is not None and grader in SUPPORTED_GRADERS:
                    self_tested_count += 1
                    g_ok, g_det = grade_probe(grader=grader, rubric=rubric, **gold_kw)
                    gold_detail = g_det
                    if not g_ok or _is_invalid_rubric_detail(g_det):
                        p_errors.append(f"self_test_gold_failed:{g_det}")
                    elif grader == "pytest_exec":
                        code = _extract_python_code(gold_kw["content"])
                        harness = str(rubric.get("test_harness") or "")
                        preamble = str(rubric.get("preamble") or "")
                        c_rc, collected, _ = collect_pytest_test_count(
                            f"{preamble}\n\n{code}\n\n{harness}\n",
                            timeout_s=int(rubric.get("timeout_s") or 15),
                        )
                        tests_collected = collected
                        if c_rc == 5 or collected <= 0:
                            p_errors.append(f"self_test_gold_no_tests_collected:{collected}")
                    w_ok, w_det = grade_probe(grader=grader, rubric=rubric, **wrong_kw)
                    wrong_detail = w_det
                    if w_ok:
                        p_errors.append(f"self_test_wrong_unexpectedly_passed:{w_det}")
                    elif _is_invalid_rubric_detail(w_det):
                        p_errors.append(f"self_test_wrong_invalid_rubric:{w_det}")

        for e in p_errors:
            errors.append(f"{pid}: {e}")
        probe_reports.append(
            {
                "probe_id": pid,
                "grader": grader,
                "ok": not p_errors,
                "has_self_test": isinstance(st, dict),
                "tests_collected": tests_collected,
                "gold_detail": gold_detail,
                "wrong_detail": wrong_detail,
                "errors": p_errors,
            }
        )

    return {
        "ok": not errors,
        "pack_id": pack_id,
        "source": source,
        "probe_count": len(probe_reports),
        "self_tested_count": self_tested_count,
        "errors": errors,
        "probes": probe_reports,
    }


def verify_probe_packs(
    targets: list[str | Path] | None = None,
    *,
    require_self_test: bool = False,
    strict_max_tokens: bool = True,
) -> dict[str, Any]:
    """Verify multiple probe packs (IDs, JSON files, or directories); defaults to all builtin/plugin packs."""
    resolved: list[str | Path] = []
    if not targets:
        resolved = [str(p) for p in _iter_pack_files()]
    else:
        for t in targets:
            cand = Path(str(t))
            if cand.is_dir():
                resolved.extend(str(p) for p in sorted(cand.glob("*.json")))
            else:
                resolved.append(t)
    reports = [
        verify_probe_pack(
            item,
            require_self_test=require_self_test,
            strict_max_tokens=strict_max_tokens,
        )
        for item in resolved
    ]
    failed = [r for r in reports if not r["ok"]]
    return {
        "ok": not failed,
        "pack_count": len(reports),
        "passed_count": len(reports) - len(failed),
        "failed_count": len(failed),
        "probe_count": sum(r["probe_count"] for r in reports),
        "self_tested_count": sum(r["self_tested_count"] for r in reports),
        "packs": reports,
    }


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
