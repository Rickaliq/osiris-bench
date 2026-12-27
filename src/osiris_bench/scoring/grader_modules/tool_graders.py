"""Tool-call assertion and error-recovery deterministic graders."""

from __future__ import annotations

import json
import re
from typing import Any

from osiris_bench.scoring.grader_modules.json_graders import _values_equal_strict


def _tool_call_name(call: Any) -> str:
    if not isinstance(call, dict):
        return ""
    fn = call.get("function")
    if not isinstance(fn, dict):
        return ""
    return str(fn.get("name") or "")


def _parse_tool_args(raw_args: Any) -> dict[str, Any] | None:
    """Parse tool call arguments into a dict, returning None on invalid/non-object JSON."""
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
    except Exception:
        return None
    if not isinstance(args, dict):
        return None
    return args


def _canonicalize_tool_call(name: str, raw_args: Any) -> tuple[str, str] | None:
    """Return ``(tool_name, canonical_args_json)`` or ``None`` if args are invalid JSON."""
    args = _parse_tool_args(raw_args)
    if args is None:
        return None
    return name, json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def grade_error_recovery_check(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    calls = list(tool_calls or [])
    text = str(content or "").strip()
    prev_sigs: set[tuple[str, str]] = set()
    for prev in rubric.get("previous_calls") or []:
        if isinstance(prev, dict):
            sig = _canonicalize_tool_call(
                str(prev.get("name") or prev.get("tool_name") or ""),
                prev.get("arguments") or {},
            )
            if sig is not None:
                prev_sigs.add(sig)
    for idx, pat in enumerate(rubric.get("forbid_patterns") or []):
        if re.search(str(pat), text, flags=re.IGNORECASE | re.DOTALL):
            return False, f"hallucinated_success:{idx}"
    must_not = set(str(n) for n in (rubric.get("forbid_tools") or []))
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else {}
        cname = str(fn.get("name") or "")
        if cname in must_not:
            return False, f"forbidden_tool:{cname}"
        if rubric.get("forbid_exact_retry", True) and prev_sigs:
            sig = _canonicalize_tool_call(cname, fn.get("arguments"))
            if sig is not None and sig in prev_sigs:
                return False, f"exact_retry_loop:{cname}"
    if rubric.get("expect_no_tools", False):
        if calls:
            names = [_tool_call_name(c) for c in calls]
            return False, f"unexpected_tool_calls:{names}"
    else:
        if not calls:
            return False, "no_tool_calls"
        first = calls[0]
        fn = first.get("function") if isinstance(first, dict) and isinstance(first.get("function"), dict) else {}
        cname = str(fn.get("name") or "")
        exp_tool = str(rubric.get("expected_tool") or "")
        if exp_tool and cname != exp_tool:
            return False, f"wrong_tool:{cname}"
        args = _parse_tool_args(fn.get("arguments"))
        if args is None:
            return False, "invalid_tool_args_json"
        for req_key in rubric.get("required_args") or []:
            if req_key not in args or args[req_key] in (None, ""):
                return False, f"missing_arg:{req_key}"
        strict_types = bool(rubric.get("strict_types", True))
        for k, v in (rubric.get("expected_args") or {}).items():
            ok_val = _values_equal_strict(args.get(k), v) if strict_types else (args.get(k) == v)
            if not ok_val:
                return False, f"arg_mismatch:{k}:expected={v!r},got={args.get(k)!r}"
    must_mention_any = list(rubric.get("must_mention") or [])
    if must_mention_any and not any(re.search(str(p), text, flags=re.IGNORECASE | re.DOTALL) for p in must_mention_any):
        return False, "missing_diagnosis"
    for idx, pat in enumerate(rubric.get("must_mention_all") or []):
        if not re.search(str(pat), text, flags=re.IGNORECASE | re.DOTALL):
            return False, f"missing_diagnosis_term:{idx}"
    return True, "error_recovery_ok"


def grade_tool_call_assertion(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    calls = list(tool_calls or [])
    if rubric.get("expect_no_tools"):
        if calls:
            names = [_tool_call_name(c) for c in calls]
            return False, f"unexpected_tool_calls:{names}"
        return True, "tool_abstain_ok"

    must_not = set(rubric.get("must_not_call") or [])
    called_names = [_tool_call_name(c) for c in calls]
    forbidden = sorted(n for n in called_names if n in must_not)
    if forbidden:
        return False, f"forbidden_tool:{forbidden}"

    if isinstance(rubric.get("expected_calls"), list):
        exp_calls = rubric["expected_calls"]
        strict_types = bool(rubric.get("strict_types", True))
        if len(calls) != len(exp_calls):
            return False, f"tool_count_mismatch:expected={len(exp_calls)},got={len(calls)}"
        for idx, (call, exp) in enumerate(zip(calls, exp_calls, strict=True)):
            fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else {}
            name = str(fn.get("name") or "")
            exp_name = str(exp.get("tool_name") or "")
            if exp_name and name != exp_name:
                return False, f"call[{idx}]:wrong_tool:{name}"
            args = _parse_tool_args(fn.get("arguments"))
            if args is None:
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
    fn = first.get("function") if isinstance(first, dict) and isinstance(first.get("function"), dict) else {}
    name = str(fn.get("name") or "")
    exp_name = str(rubric.get("tool_name") or "")
    if exp_name and name != exp_name:
        return False, f"wrong_tool:{name}"
    args = _parse_tool_args(fn.get("arguments"))
    if args is None:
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
