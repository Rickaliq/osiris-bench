"""Standalone Draft 2020-12 contract validation for emitted postflight verdicts."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

VERDICT_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "postflight-verdict-v1.schema.json"


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def _validate_node(value: Any, schema: Mapping[str, Any], path: str = "$") -> list[str]:
    errors: list[str] = []
    if "const" in schema and (value != schema["const"] or type(value) is not type(schema["const"])):
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
    if "enum" in schema and not any(value == opt and type(value) is type(opt) for opt in schema["enum"]):
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")
    if "type" in schema:
        allowed = schema["type"]
        allowed_list = [allowed] if isinstance(allowed, str) else list(allowed)
        if not any(_matches_type(value, t) for t in allowed_list):
            errors.append(f"{path}: expected type {allowed!r}, got {type(value).__name__}")
            return errors
    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(f"{path}: length {len(value)} < minLength {schema['minLength']}")
        if "pattern" in schema and re.search(str(schema["pattern"]), value) is None:
            errors.append(f"{path}: {value!r} does not match pattern {schema['pattern']!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
    if isinstance(value, list) and isinstance(schema.get("items"), Mapping):
        for idx, item in enumerate(value):
            errors.extend(_validate_node(item, schema["items"], f"{path}[{idx}]"))
    if isinstance(value, dict):
        for req in schema.get("required") or ():
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        add_props = schema.get("additionalProperties", True)
        for key, child in value.items():
            if key in props and isinstance(props[key], Mapping):
                errors.extend(_validate_node(child, props[key], f"{path}.{key}"))
            elif key not in props and add_props is False:
                errors.append(f"{path}: unexpected additional property {key!r}")
    return errors


def validate_postflight_verdict(verdict: dict[str, Any]) -> list[str]:
    """Validate an emitted postflight verdict against the bundled standalone schema."""
    schema = json.loads(VERDICT_SCHEMA_PATH.read_text(encoding="utf-8"))
    return _validate_node(verdict, schema)
