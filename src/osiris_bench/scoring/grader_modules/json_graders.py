"""JSON extraction, schema validation, and strict JSON graders."""

from __future__ import annotations

import json
import math
import re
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
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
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
    if "const" in schema and not _values_equal_strict(obj, schema["const"]):
        errs.append(f"expected const {schema['const']!r}, got {obj!r}")
    if "type" in schema and not _check_json_type(obj, schema["type"]):
        errs.append(f"expected type {schema['type']}, got {type(obj).__name__}")
        return errs
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"value {obj!r} < minimum {schema['minimum']!r}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"value {obj!r} > maximum {schema['maximum']!r}")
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
    if isinstance(obj, list):
        if "minItems" in schema and len(obj) < int(schema["minItems"]):
            errs.append(f"array length {len(obj)} < minItems {int(schema['minItems'])}")
        if "maxItems" in schema and len(obj) > int(schema["maxItems"]):
            errs.append(f"array length {len(obj)} > maxItems {int(schema['maxItems'])}")
        if isinstance(schema.get("items"), dict):
            for i, item in enumerate(obj):
                errs.extend(f"[{i}].{e}" for e in _validate_schema(item, schema["items"]))
    return errs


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


def _has_trailing_comma_outside_strings(text: str) -> bool:
    """Detect trailing commas before '}' or ']' while ignoring JSON string literals."""
    in_str = False
    escaped = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == ",":
                j = i + 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j < n and text[j] in "}]":
                    return True
        i += 1
    return False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token!r}")


def _parse_json_no_duplicates(text: str) -> tuple[Any | None, list[str], str | None]:
    """Parse JSON strictly, rejecting NaN/Infinity and recording duplicate object keys."""
    duplicates: list[str] = []

    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        seen: set[str] = set()
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in seen and k not in duplicates:
                duplicates.append(k)
            seen.add(k)
            out[k] = v
        return out

    try:
        obj = json.loads(text, object_pairs_hook=_hook, parse_constant=_reject_json_constant)
        return obj, duplicates, None
    except json.JSONDecodeError as exc:
        return None, duplicates, str(exc.msg)
    except ValueError as exc:
        return None, duplicates, str(exc)


def grade_json_object_exact(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    obj = extract_json_object(content)
    if obj is None:
        return False, "invalid_json"
    expected = rubric.get("expected")
    if not isinstance(expected, dict):
        return False, "invalid_rubric"
    for k, v in expected.items():
        if k not in obj or not _values_equal_strict(obj[k], v):
            return False, f"mismatch:{k}:expected={v!r},got={obj.get(k)!r}"
    if rubric.get("strict_keys", True) and set(obj.keys()) != set(expected.keys()):
        return False, f"extra_keys:{sorted(set(obj.keys()) - set(expected.keys()))}"
    return True, "json_object_exact_ok"


def grade_json_schema(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    obj = extract_json_object(content)
    if obj is None:
        return False, "invalid_json"
    schema = rubric.get("schema")
    if not isinstance(schema, dict) or not schema:
        return False, "invalid_rubric:missing_schema"
    errs = _validate_schema(obj, schema)
    if errs:
        return False, "schema_errors:" + ";".join(errs[:3])
    if isinstance(rubric.get("equals"), dict):
        for k, v in rubric["equals"].items():
            if k not in obj or not _values_equal_strict(obj[k], v):
                return False, f"equals_mismatch:{k}"
    return True, "json_schema_ok"


def grade_strict_json_raw(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    raw = str(content or "")
    if rubric.get("forbid_markdown_fences", True) and "```" in raw:
        return False, "markdown_fence_forbidden"
    stripped = raw.strip()
    if not stripped:
        return False, "empty_output"
    if rubric.get("forbid_surrounding_text", True) and not (stripped.startswith("{") and stripped.endswith("}")):
        return False, "surrounding_text_forbidden"
    if rubric.get("forbid_trailing_commas", True) and _has_trailing_comma_outside_strings(stripped):
        return False, "trailing_comma"
    obj, dup_keys, parse_err = _parse_json_no_duplicates(stripped)
    if parse_err is not None:
        return False, f"invalid_json:{parse_err}"
    if not isinstance(obj, dict):
        return False, "expected_json_object"
    if rubric.get("forbid_duplicate_keys", True) and dup_keys:
        return False, f"duplicate_keys:{','.join(dup_keys[:5])}"
    schema = rubric.get("schema")
    if isinstance(schema, dict):
        errs = _validate_schema(obj, schema)
        if errs:
            return False, "schema_errors:" + ";".join(errs[:3])
    expected = rubric.get("expected")
    if isinstance(expected, dict):
        for k, v in expected.items():
            if k not in obj or not _values_equal_strict(obj[k], v):
                return False, f"mismatch:{k}:expected={v!r},got={obj.get(k)!r}"
        if rubric.get("strict_keys", True) and set(obj.keys()) != set(expected.keys()):
            return False, f"extra_keys:{sorted(set(obj.keys()) - set(expected.keys()))}"
    return True, "strict_json_raw_ok"
