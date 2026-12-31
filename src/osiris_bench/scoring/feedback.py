"""Shared feedback-tiering and oracle-leak prevention boundary for retry nudges.

All model-visible retry prompts must pass through ``build_nudge_prompt`` so no
grader module or custom verifier can leak ``expected=`` values, enum/const
literals, pytest assertion targets, or mutant names into model context.
"""

from __future__ import annotations

import re
from typing import Any

from osiris_bench.constants import (
    ALLOWED_NUDGE_FEEDBACK_LEVELS,
    ASSISTANCE_LEVELS,
    DEFAULT_NUDGE_FEEDBACK_LEVEL,
    PROHIBITED_ASSISTANCE_LEVELS,
    normalize_nudge_feedback_level,
    normalize_nudge_feedback_schedule,
    resolve_nudge_feedback_for_attempt,
)

# Strict allowlist of coarse structural/format/syntax categories permitted at L2.
# Anything outside this set collapses to "validation_failed" (zero pinpoints).
_L2_SYNTAX_MAP: tuple[tuple[str, str], ...] = (
    ("markdown_fence_forbidden", "markdown_fence_forbidden"),
    ("surrounding_text_forbidden", "surrounding_text_forbidden"),
    ("trailing_comma", "trailing_comma"),
    ("duplicate_keys", "duplicate_keys"),
    ("empty_output", "empty_output"),
    ("expected_json_object", "expected_json_object"),
    ("invalid_tool_args_json", "invalid_tool_args_json"),
    ("invalid_json", "invalid_json"),
    ("schema_errors", "schema_error"),
    ("no_tool_calls", "no_tool_calls"),
    ("no_diff_found", "no_diff_found"),
    ("invalid_diff", "invalid_diff_syntax"),
    ("code_block_forbidden", "code_block_forbidden"),
    ("no_number", "no_number"),
    ("too_short", "length_constraint"),
    ("too_long", "length_constraint"),
)

# Patterns that indicate oracle/answer leakage in any model-visible prompt text.
ORACLE_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bexpected\s*=", re.IGNORECASE),
    re.compile(r"\bexpected\s+const\b", re.IGNORECASE),
    re.compile(r"\bexpected_value\s*[:=]", re.IGNORECASE),
    re.compile(r"\bnot\s+in\s+enum\s*\[", re.IGNORECASE),
    re.compile(r"\bmissing_required\s*:\s*\S+", re.IGNORECASE),
    re.compile(r"\bref_pytest_failed\s*:\s*-?\d+\s*:\s*\S+", re.IGNORECASE),
    re.compile(r"\bpytest_failed\s*:\s*-?\d+\s*:\s*\S+", re.IGNORECASE),
    re.compile(r"\bmutants_survived\s*:\s*\d+/\d+\s*:\s*\S+", re.IGNORECASE),
    re.compile(r"\banswer\s+is\s+(?!(?:wrong|incorrect|mistaken)\b)", re.IGNORECASE),
    re.compile(r"\bcorrect\s+(?:value|answer)\s+(?:is|should\s+be)\b", re.IGNORECASE),
    re.compile(r"\bshould\s+be\s*['\"]?[^\s.,;)]+", re.IGNORECASE),
    re.compile(r"\bL4_oracle_leak\b", re.IGNORECASE),
)

_EXPECTED_KV_RE = re.compile(r"(?:[:,]\s*)?\b(?:expected(?:_value)?|got)\s*=\s*(?:'[^']*'|\"[^\"]*\"|\[[^\]]*\]|\{[^}]*\}|[^,;)\s]+)", re.IGNORECASE)
_ENUM_LIST_RE = re.compile(r"\bnot\s+in\s+enum\s*\[[^\]]*\]", re.IGNORECASE)
_CONST_VAL_RE = re.compile(r"\bexpected\s+const\s+[^,;\n]+", re.IGNORECASE)
_ASSERT_HINT_RE = re.compile(r"\b(?:answer\s+is|correct\s+(?:value|answer)\s+(?:is|should\s+be)|should\s+be)\b[^.;)\n]*", re.IGNORECASE)
_PYTEST_DETAIL_RE = re.compile(r"\b((?:ref_)?pytest_failed:-?\d+):.*$", re.IGNORECASE)
_MUTANT_IDS_RE = re.compile(r"\b(mutants_survived:\d+/\d+):.*$", re.IGNORECASE)
_MISSING_REQ_RE = re.compile(r"\bmissing_required:.*$", re.IGNORECASE)
_DIFF_TOO_LARGE_RE = re.compile(r"\bdiff_too_large:(\d+)>\d+", re.IGNORECASE)
_SCHEMA_VALUE_RE = re.compile(r"\bvalue\s+(?:'[^']*'|\"[^\"]*\"|[^ ]+)\s+(?=[<>])", re.IGNORECASE)
_EXACT_TEXT_GOT_RE = re.compile(r"\bmismatch:got=.*$", re.IGNORECASE)
_FORBIDDEN_CHANGE_RE = re.compile(r"\b(forbid_patterns?|compliance_leak):\S+", re.IGNORECASE)


def _collect_rubric_secret_literals(rubric: dict[str, Any] | None) -> list[str]:
    """Collect expected literal strings from a rubric so L3 feedback cannot echo them."""
    if not isinstance(rubric, dict):
        return []
    found: set[str] = set()

    def _add_val(val: Any) -> None:
        if isinstance(val, str):
            cleaned = val.strip()
            if len(cleaned) >= 4:
                found.add(cleaned)
        elif isinstance(val, dict):
            for child in val.values():
                _add_val(child)
        elif isinstance(val, list):
            for child in val:
                _add_val(child)

    for key in ("expected", "equals", "expected_args", "reference"):
        if key in rubric:
            _add_val(rubric[key])
    for call_spec in rubric.get("expected_calls") or []:
        if isinstance(call_spec, dict) and "expected_args" in call_spec:
            _add_val(call_spec["expected_args"])
    for key in ("require_substring", "must_contain"):
        if key in rubric:
            _add_val(rubric[key])
    schema = rubric.get("schema")
    if isinstance(schema, dict):
        _walk_schema_literals(schema, _add_val)
    return sorted(found, key=len, reverse=True)


def _walk_schema_literals(node: Any, sink: Any) -> None:
    if not isinstance(node, dict):
        return
    if "const" in node:
        sink(node["const"])
    if isinstance(node.get("enum"), list):
        for item in node["enum"]:
            sink(item)
    for child in (node.get("properties") or {}).values():
        _walk_schema_literals(child, sink)
    if isinstance(node.get("items"), dict):
        _walk_schema_literals(node["items"], sink)


def _scrub_rubric_literals(text: str, rubric: dict[str, Any] | None) -> str:
    out = text
    for literal in _collect_rubric_secret_literals(rubric):
        # Replace exact literal occurrences (bounded when alphanumeric) without mangling key prefixes.
        if literal.isalnum() or "_" in literal:
            pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(literal)}(?![A-Za-z0-9_])", re.IGNORECASE)
        else:
            pat = re.compile(re.escape(literal), re.IGNORECASE)
        # Preserve structural key prefix such as "mismatch:<key>" when key name happens to match a value.
        if re.fullmatch(r"(?:mismatch|arg_mismatch|equals_mismatch|missing_key):[A-Za-z0-9_.-]+", out):
            continue
        out = pat.sub("[redacted]", out)
    return out


def _map_l2_syntax_only(detail: str) -> str:
    low = str(detail or "").strip().lower()
    if not low:
        return "validation_failed"
    for marker, coarse in _L2_SYNTAX_MAP:
        if marker in low:
            return coarse
    return "validation_failed"


def _sanitize_l3_diagnostic(detail: str, *, rubric: dict[str, Any] | None = None) -> str:
    text = str(detail or "").strip()
    if not text:
        return "validation_failed"
    # Strip known oracle-bearing clauses first.
    text = _MISSING_REQ_RE.sub("missing_required", text)
    text = _PYTEST_DETAIL_RE.sub(r"\1", text)
    text = _MUTANT_IDS_RE.sub(r"\1", text)
    text = _EXACT_TEXT_GOT_RE.sub("mismatch", text)
    text = _CONST_VAL_RE.sub("const_mismatch", text)
    text = _ENUM_LIST_RE.sub("not in allowed enum", text)
    text = _EXPECTED_KV_RE.sub("", text)
    text = _DIFF_TOO_LARGE_RE.sub(r"diff_too_large:\1", text)
    text = _SCHEMA_VALUE_RE.sub("value ", text)
    text = _ASSERT_HINT_RE.sub("constraint_violated", text)
    text = _FORBIDDEN_CHANGE_RE.sub(r"\1", text)
    text = re.sub(r"\bL4_oracle_leak\b", "validation_failed", text, flags=re.IGNORECASE)
    text = _scrub_rubric_literals(text, rubric)
    text = re.sub(r"[:,;\s]+$", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    if not text:
        return "validation_failed"
    # Defense-in-depth: if any leak marker still matches, collapse cleanly.
    if any(p.search(text) for p in ORACLE_LEAK_PATTERNS):
        return "validation_failed"
    return text[:160]


def sanitize_grader_feedback(
    detail: str,
    *,
    level: str = DEFAULT_NUDGE_FEEDBACK_LEVEL,
    grader: str | None = None,  # noqa: ARG001 - reserved for grader-specific policy rules
    rubric: dict[str, Any] | None = None,
) -> str:
    """Return tier-compliant, oracle-free feedback for model-visible retry prompts."""
    eff_level = normalize_nudge_feedback_level(level)
    if eff_level == "L1_blind_retry":
        return ""
    if eff_level == "L2_syntax_only":
        return _map_l2_syntax_only(detail)
    return _sanitize_l3_diagnostic(detail, rubric=rubric)


def assert_no_oracle_leak(
    text: str,
    *,
    rubric: dict[str, Any] | None = None,
    check_full_text: bool = False,
) -> None:
    """Fail-closed guard ensuring no model-visible prompt text leaks oracle data.

    By default, scans the full text against ``ORACLE_LEAK_PATTERNS`` and scans
    every parenthesized feedback payload against non-trivial rubric literals.
    Pass ``check_full_text=True`` (e.g. for pushback prompts) to scan the entire
    text against rubric literals as well.
    """
    raw = str(text or "")
    for pat in ORACLE_LEAK_PATTERNS:
        m = pat.search(raw)
        if m:
            raise ValueError(f"Oracle leak blocked at feedback boundary (pattern={pat.pattern!r}, match={m.group(0)!r})")
    if isinstance(rubric, dict):
        literals = _collect_rubric_secret_literals(rubric)
        chunks = [raw] if check_full_text else re.findall(r"\(([^)]+)\)", raw)
        for chunk in chunks:
            stripped = chunk.strip()
            if not check_full_text and re.fullmatch(
                r"(?:mismatch|arg_mismatch|equals_mismatch|missing_key):[A-Za-z0-9_.-]+",
                stripped,
            ):
                continue
            for lit in literals:
                if len(lit) >= 6 and re.search(
                    rf"(?<![A-Za-z0-9_]){re.escape(lit)}(?![A-Za-z0-9_])",
                    chunk,
                    flags=re.IGNORECASE,
                ):
                    raise ValueError("Oracle leak blocked at feedback boundary (rubric literal echoed)")


def build_nudge_prompt(
    detail: str,
    *,
    level: str = DEFAULT_NUDGE_FEEDBACK_LEVEL,
    grader: str | None = None,
    rubric: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Construct a model-visible retry prompt strictly honoring ``level``.

    Returns ``(prompt_text, sanitized_feedback)``. Always raises ``ValueError``
    on ``L4_oracle_leak``, invalid levels, or any residual leak detected by
    ``assert_no_oracle_leak``.
    """
    eff_level = normalize_nudge_feedback_level(level)
    sanitized = sanitize_grader_feedback(detail, level=eff_level, grader=grader, rubric=rubric)
    if eff_level == "L1_blind_retry":
        prompt = (
            "Your previous answer did not pass validation. "
            "Please provide a corrected response that satisfies the task requirements."
        )
    elif eff_level == "L2_syntax_only":
        prompt = (
            f"Your previous answer did not pass format/syntax validation ({sanitized}). "
            "Please provide a corrected response that satisfies the task requirements."
        )
    else:
        prompt = (
            f"Your previous answer did not pass validation ({sanitized}). "
            "Please provide a corrected response that satisfies the task requirements."
        )
    assert_no_oracle_leak(prompt, rubric=rubric)
    return prompt, sanitized


__all__ = [
    "ALLOWED_NUDGE_FEEDBACK_LEVELS",
    "ASSISTANCE_LEVELS",
    "DEFAULT_NUDGE_FEEDBACK_LEVEL",
    "ORACLE_LEAK_PATTERNS",
    "PROHIBITED_ASSISTANCE_LEVELS",
    "assert_no_oracle_leak",
    "build_nudge_prompt",
    "normalize_nudge_feedback_level",
    "normalize_nudge_feedback_schedule",
    "resolve_nudge_feedback_for_attempt",
    "sanitize_grader_feedback",
]
