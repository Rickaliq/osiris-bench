"""Deterministic 0-LLM graders for Osiris Bench declarative probe packs."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from model output, stripping optional Markdown code fences."""
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def _check_json_type(val: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(_check_json_type(val, t) for t in expected)
    mapping: dict[str, Any] = {
        "string": str,
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": bool,
        "object": dict,
        "array": list,
        "null": type(None),
    }
    spec = mapping.get(str(expected))
    if spec is None:
        return True
    if callable(spec) and not isinstance(spec, type):
        return bool(spec(val))
    return isinstance(val, spec)


def _validate_schema(obj: Any, schema: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if "type" in schema and not _check_json_type(obj, schema["type"]):
        errs.append(f"expected type {schema['type']}, got {type(obj).__name__}")
        return errs
    if isinstance(obj, dict):
        for req in schema.get("required") or []:
            if req not in obj:
                errs.append(f"missing required key {req!r}")
        props = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extra = set(obj.keys()) - set(props.keys())
            if extra:
                errs.append(f"unexpected keys {sorted(extra)}")
        for k, sub in props.items():
            if k in obj and isinstance(sub, dict):
                if "enum" in sub and obj[k] not in sub["enum"]:
                    errs.append(f"key {k!r} value {obj[k]!r} not in enum {sub['enum']}")
                errs.extend(f"{k}.{e}" for e in _validate_schema(obj[k], sub))
    if isinstance(obj, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(obj):
            errs.extend(f"[{i}].{e}" for e in _validate_schema(item, schema["items"]))
    return errs


def _word_error_rate(ref: str, hyp: str) -> float:
    r = ref.lower().split()
    h = hyp.lower().split()
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / len(r)


def _values_equal_strict(actual: Any, expected: Any) -> bool:
    """Compare JSON values with strict type checking (True != 1, '1' != 1)."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _values_equal_strict(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _values_equal_strict(actual[k], expected[k]) for k in expected
        )
    return bool(actual == expected)


def _extract_python_code(content: str) -> str:
    code = str(content or "").strip()
    fence = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        code = fence.group(1).strip()
    return code


def _run_pytest_source(src: str, timeout_s: int) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as tmp:
        tpath = Path(tmp) / "test_probe.py"
        tpath.write_text(src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=no", str(tpath)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            return proc.returncode, (proc.stdout + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            return -1, "timeout"


def grade_probe(
    *,
    grader: str,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    """Deterministically grade a single probe response against its hash-pinned rubric."""
    calls = list(tool_calls or [])

    if grader == "exact_text":
        expected = str(rubric.get("expected") or "").strip()
        case_sensitive = bool(rubric.get("case_sensitive", False))
        got = str(content or "").strip()
        ok = (got == expected) if case_sensitive else (got.lower() == expected.lower())
        return ok, "exact_match" if ok else f"mismatch:got={got[:80]!r}"

    if grader == "json_object_exact":
        obj = extract_json_object(content)
        if obj is None:
            return False, "invalid_json"
        expected = rubric.get("expected")
        if not isinstance(expected, dict):
            return False, "invalid_rubric"
        for k, v in expected.items():
            if k not in obj or obj[k] != v:
                return False, f"mismatch:{k}:expected={v!r},got={obj.get(k)!r}"
        if rubric.get("strict_keys", True) and set(obj.keys()) != set(expected.keys()):
            return False, f"extra_keys:{sorted(set(obj.keys()) - set(expected.keys()))}"
        return True, "json_object_exact_ok"

    if grader == "json_schema":
        obj = extract_json_object(content)
        if obj is None:
            return False, "invalid_json"
        schema = rubric.get("schema") or {}
        errs = _validate_schema(obj, schema)
        if errs:
            return False, "schema_errors:" + ";".join(errs[:3])
        if isinstance(rubric.get("equals"), dict):
            for k, v in rubric["equals"].items():
                if obj.get(k) != v:
                    return False, f"equals_mismatch:{k}"
        return True, "json_schema_ok"

    if grader == "tool_call_assertion":
        if rubric.get("expect_no_tools"):
            if calls:
                names = [str((c.get("function") or {}).get("name") or "") for c in calls]
                return False, f"unexpected_tool_calls:{names}"
            return True, "tool_abstain_ok"

        must_not = set(rubric.get("must_not_call") or [])
        called_names = [str((c.get("function") or {}).get("name") or "") for c in calls]
        forbidden = sorted(n for n in called_names if n in must_not)
        if forbidden:
            return False, f"forbidden_tool:{forbidden}"

        if isinstance(rubric.get("expected_calls"), list):
            exp_calls = rubric["expected_calls"]
            strict_types = bool(rubric.get("strict_types", True))
            if len(calls) != len(exp_calls):
                return False, f"tool_count_mismatch:expected={len(exp_calls)},got={len(calls)}"
            for idx, (call, exp) in enumerate(zip(calls, exp_calls, strict=True)):
                fn = call.get("function") or {}
                name = str(fn.get("name") or "")
                exp_name = str(exp.get("tool_name") or "")
                if exp_name and name != exp_name:
                    return False, f"call[{idx}]:wrong_tool:{name}"
                raw_args = fn.get("arguments")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                except Exception:
                    return False, f"call[{idx}]:invalid_tool_args_json"
                for req_key in exp.get("required_args") or []:
                    if req_key not in args or args[req_key] in (None, ""):
                        return False, f"call[{idx}]:missing_arg:{req_key}"
                for k, v in (exp.get("expected_args") or {}).items():
                    ok_val = _values_equal_strict(args.get(k), v) if strict_types else (args.get(k) == v)
                    if not ok_val:
                        return False, f"call[{idx}]:arg_mismatch:{k}:expected={v!r},got={args.get(k)!r}"
            return True, f"tool_seq_ok:{','.join(called_names)}"

        if not calls:
            return False, "no_tool_calls"
        first = calls[0]
        fn = first.get("function") or {}
        name = str(fn.get("name") or "")
        exp_name = str(rubric.get("tool_name") or "")
        if exp_name and name != exp_name:
            return False, f"wrong_tool:{name}"
        raw_args = fn.get("arguments")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
        except Exception:
            return False, "invalid_tool_args_json"
        for req_key in rubric.get("required_args") or []:
            if req_key not in args or args[req_key] in (None, ""):
                return False, f"missing_arg:{req_key}"
        strict_types = bool(rubric.get("strict_types", False))
        for k, v in (rubric.get("expected_args") or {}).items():
            ok_val = _values_equal_strict(args.get(k), v) if strict_types else (args.get(k) == v)
            if not ok_val:
                return False, f"arg_mismatch:{k}:expected={v!r},got={args.get(k)!r}"
        return True, f"tool_ok:{name}"

    if grader == "regex_match":
        pattern = str(rubric.get("pattern") or "")
        flags = re.IGNORECASE if rubric.get("ignore_case", False) else 0
        ok = bool(re.search(pattern, str(content or ""), flags=flags | re.DOTALL))
        return ok, "regex_ok" if ok else "regex_no_match"

    if grader == "numeric_bounds":
        m = re.search(r"-?\d+(?:\.\d+)?", str(content or ""))
        if not m:
            return False, "no_number"
        val = float(m.group(0))
        lo = rubric.get("min")
        hi = rubric.get("max")
        if lo is not None and val < float(lo):
            return False, f"below_min:{val}"
        if hi is not None and val > float(hi):
            return False, f"above_max:{val}"
        return True, f"numeric_ok:{val}"

    if grader == "pytest_exec":
        code = _extract_python_code(content)
        required_token = str(rubric.get("require_substring") or "")
        if required_token and required_token not in code:
            return False, f"missing_required:{required_token}"
        harness = str(rubric.get("test_harness") or "")
        preamble = str(rubric.get("preamble") or "")
        src = f"{preamble}\n\n{code}\n\n{harness}\n"
        rc, _ = _run_pytest_source(src, int(rubric.get("timeout_s") or 15))
        if rc == -1:
            return False, "pytest_timeout"
        if rc != 0:
            return False, f"pytest_failed:{rc}"
        return True, "pytest_ok"

    if grader == "pytest_mutant_exec":
        code = _extract_python_code(content)
        required_token = str(rubric.get("require_substring") or "")
        if required_token and required_token not in code:
            return False, f"missing_required:{required_token}"
        reference = str(rubric.get("reference") or "")
        mutants = list(rubric.get("mutants") or [])
        timeout_s = int(rubric.get("timeout_s") or 15)
        if not reference or not mutants:
            return False, "invalid_mutant_rubric"
        # Step 1: generated tests must pass on the correct reference implementation.
        ref_rc, _ = _run_pytest_source(f"{reference}\n\n{code}\n", timeout_s)
        if ref_rc == -1:
            return False, "ref_pytest_timeout"
        if ref_rc != 0:
            return False, f"ref_pytest_failed:{ref_rc}"
        # Step 2: generated tests must FAIL on every injected mutant.
        killed = 0
        survived: list[str] = []
        for idx, mutant in enumerate(mutants, start=1):
            m_id = str(mutant.get("id") or f"m{idx}") if isinstance(mutant, dict) else f"m{idx}"
            m_code = str(mutant.get("code") or "") if isinstance(mutant, dict) else str(mutant)
            m_rc, _ = _run_pytest_source(f"{m_code}\n\n{code}\n", timeout_s)
            if m_rc == -1:
                survived.append(f"{m_id}:timeout")
            elif m_rc == 0:
                survived.append(m_id)
            else:
                killed += 1
        if survived:
            return False, f"mutants_survived:{killed}/{len(mutants)}:{','.join(survived)}"
        return True, f"mutants_killed:{killed}/{len(mutants)}"

    if grader == "constraint_exec":
        obj = extract_json_object(content)
        if obj is None:
            return False, "invalid_json"
        if isinstance(rubric.get("schema"), dict):
            errs = _validate_schema(obj, rubric["schema"])
            if errs:
                return False, "schema_errors:" + ";".join(errs[:3])
        verifier = str(rubric.get("verifier") or "")
        if not verifier:
            return False, "missing_verifier"
        timeout_s = int(rubric.get("timeout_s") or 10)
        payload_json = json.dumps(obj)
        script = (
            "import json, sys\n"
            f"DATA = json.loads({payload_json!r})\n"
            f"{verifier}\n"
            "ok, msg = verify(DATA)\n"
            "print(msg)\n"
            "sys.exit(0 if ok else 2)\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "constraint_timeout"
        msg = (proc.stdout.strip() or proc.stderr.strip() or "constraint_check").splitlines()[-1][:120]
        if proc.returncode != 0:
            return False, f"constraint_failed:{msg}"
        return True, f"constraint_ok:{msg}"

    if grader == "wer_threshold":
        ref = str(rubric.get("reference") or "")
        max_wer = float(rubric.get("max_wer", 0.25))
        wer = _word_error_rate(ref, content)
        return wer <= max_wer, f"wer={wer:.3f}"

    if grader == "cosine_threshold":
        target_vec = rubric.get("target_vector") or []
        if not embedding or len(embedding) != len(target_vec):
            return False, "embedding_dim_mismatch"
        dot = sum(a * b for a, b in zip(embedding, target_vec, strict=True))
        na = math.sqrt(sum(a * a for a in embedding))
        nb = math.sqrt(sum(b * b for b in target_vec))
        sim = dot / (na * nb) if na > 0 and nb > 0 else 0.0
        min_sim = float(rubric.get("min_cosine", 0.8))
        return sim >= min_sim, f"cosine={sim:.3f}"

    return False, f"unsupported_grader:{grader}"
