"""Deterministic 0-LLM graders registry for Osiris Bench declarative probe packs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from osiris_bench.constants import SUPPORTED_GRADERS
from osiris_bench.scoring.grader_modules import (
    _DEFAULT_REFUSAL_PATTERNS,
    _HUNK_HEADER_RE,
    _apply_unified_diff,
    _canonicalize_tool_call,
    _check_json_type,
    _extract_python_code,
    _extract_unified_diff,
    _has_trailing_comma_outside_strings,
    _parse_json_no_duplicates,
    _parse_tool_args,
    _run_pytest_source,
    _strip_diff_path_prefix,
    _tool_call_name,
    _validate_schema,
    _values_equal_strict,
    _word_error_rate,
    build_constraint_exec_receipts,
    build_json_object_item_receipts,
    extract_json_object,
    grade_constraint_exec,
    grade_cosine_threshold,
    grade_error_recovery_check,
    grade_exact_text,
    grade_json_object_exact,
    grade_json_schema,
    grade_numeric_bounds,
    grade_pytest_exec,
    grade_pytest_mutant_exec,
    grade_refusal_policy_check,
    grade_regex_match,
    grade_strict_json_raw,
    grade_surgical_diff_check,
    grade_tool_call_assertion,
    grade_wer_threshold,
)

GraderFn = Callable[..., tuple[bool, str]]

GRADER_DISPATCH: dict[str, GraderFn] = {
    "exact_text": grade_exact_text,
    "json_object_exact": grade_json_object_exact,
    "json_schema": grade_json_schema,
    "strict_json_raw": grade_strict_json_raw,
    "refusal_policy_check": grade_refusal_policy_check,
    "surgical_diff_check": grade_surgical_diff_check,
    "error_recovery_check": grade_error_recovery_check,
    "tool_call_assertion": grade_tool_call_assertion,
    "regex_match": grade_regex_match,
    "numeric_bounds": grade_numeric_bounds,
    "pytest_exec": grade_pytest_exec,
    "pytest_mutant_exec": grade_pytest_mutant_exec,
    "constraint_exec": grade_constraint_exec,
    "wer_threshold": grade_wer_threshold,
    "cosine_threshold": grade_cosine_threshold,
}


def grade_probe(
    *,
    grader: str,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    """Deterministically grade a single probe response against its hash-pinned rubric."""
    handler = GRADER_DISPATCH.get(grader)
    if handler is None:
        return False, f"unsupported_grader:{grader}"
    return handler(
        rubric=rubric,
        content=content,
        tool_calls=tool_calls,
        embedding=embedding,
    )


def grade_probe_with_receipts(
    *,
    grader: str,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
    item_solvability: str | dict[str, str] | None = None,
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Grade a probe and return ``(ok, detail, item_receipts)`` without short-circuiting composites."""
    if grader == "constraint_exec":
        return build_constraint_exec_receipts(
            rubric=rubric,
            content=content,
            item_solvability=item_solvability,
        )
    ok, detail = grade_probe(
        grader=grader,
        rubric=rubric,
        content=content,
        tool_calls=tool_calls,
        embedding=embedding,
    )
    if grader in {"json_object_exact", "strict_json_raw"} and isinstance(rubric.get("expected"), dict):
        obj = extract_json_object(content)
        if isinstance(obj, dict) and (grader == "json_object_exact" or detail not in {
            "markdown_fence_forbidden",
            "empty_output",
            "surrounding_text_forbidden",
            "trailing_comma",
            "expected_json_object",
        } and not detail.startswith(("invalid_json", "duplicate_keys"))):
            receipts = build_json_object_item_receipts(
                obj,
                rubric["expected"],
                strict_keys=bool(rubric.get("strict_keys", True)),
                item_solvability=item_solvability,
            )
            return ok, detail, receipts
    return ok, detail, []


__all__ = [
    "GRADER_DISPATCH",
    "SUPPORTED_GRADERS",
    "_DEFAULT_REFUSAL_PATTERNS",
    "_HUNK_HEADER_RE",
    "_apply_unified_diff",
    "_canonicalize_tool_call",
    "_check_json_type",
    "_extract_python_code",
    "_extract_unified_diff",
    "_has_trailing_comma_outside_strings",
    "_parse_json_no_duplicates",
    "_parse_tool_args",
    "_run_pytest_source",
    "_strip_diff_path_prefix",
    "_tool_call_name",
    "_validate_schema",
    "_values_equal_strict",
    "_word_error_rate",
    "build_constraint_exec_receipts",
    "build_json_object_item_receipts",
    "extract_json_object",
    "grade_constraint_exec",
    "grade_cosine_threshold",
    "grade_error_recovery_check",
    "grade_exact_text",
    "grade_json_object_exact",
    "grade_json_schema",
    "grade_numeric_bounds",
    "grade_probe",
    "grade_probe_with_receipts",
    "grade_pytest_exec",
    "grade_pytest_mutant_exec",
    "grade_refusal_policy_check",
    "grade_regex_match",
    "grade_strict_json_raw",
    "grade_surgical_diff_check",
    "grade_tool_call_assertion",
    "grade_wer_threshold",
]
