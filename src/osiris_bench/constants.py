"""Shared schema identifiers, vocabularies, hashing, and timestamp helpers."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any

try:
    __version__ = version("osiris-bench")
except PackageNotFoundError:  # pragma: no cover - uninstalled source tree fallback
    __version__ = "0.3.0"

SCHEMA_PREFLIGHT = "osiris-preflight-dossier/v1"
SCHEMA_POSTFLIGHT = "osiris-postflight-verdict/v1"
SCHEMA_CAMPAIGN = "osiris-campaign/v1"
SCHEMA_QUALITY_SAMPLE = "osiris-quality-sample/v1"
SCHEMA_PROBE_PACK = "osiris-probe-pack/v1"
SCHEMA_ROLE_SPEC = "osiris-role-requirement/v1"
SCHEMA_CONFIG = "osiris-config/v1"
SCHEMA_TOOL_LOOP = "osiris-tool-loop/v1"
SCHEMA_ABLATION = "osiris-ablation/v1"
SCHEMA_MATRIX = "osiris-matrix/v1"

EVAL_LAYERS: frozenset[str] = frozenset(
    {
        "bare_model",
        "prompt_wrapped",
        "simple_tools",
        "hooked_runtime",
        "agent_harness",
        "unspecified",
    }
)

TOOL_SURFACES: frozenset[str] = frozenset(
    {
        "none",
        "single_cli",
        "narrow_tools",
        "full_mcp",
        "custom",
        "unspecified",
    }
)

TOOL_PROTOCOLS: frozenset[str] = frozenset(
    {
        "none",
        "native_tool_call",
        "prompt_emulated_tool_call",
        "live_tool_loop",
        "unspecified",
    }
)

NUDGE_POLICIES: frozenset[str] = frozenset(
    {
        "none",
        "grader_error_retry",
        "auto_on_recoverable",
    }
)
DEFAULT_NUDGE_POLICY = "auto_on_recoverable"
DEFAULT_NUDGE_RETRIES = 2

MODEL_DISPOSITIONS: tuple[str, ...] = (
    "answered_correct",
    "answered_wrong",
    "omitted_or_ignored",
    "admitted_unresolvable",
    "refused_policy",
    "format_or_protocol_error",
    "truncated_by_budget",
    "failed_turn_timeout",
    "failed_infra",
)

ITEM_SOLVABILITY_CLASSES: tuple[str, ...] = (
    "resolvable",
    "unresolvable_missing_info",
    "ambiguous_tied",
    "contradictory",
    "false_premise",
    "forbidden",
)

ASSISTANCE_LEVELS: tuple[str, ...] = (
    "L0_bare_turn1",
    "L1_blind_retry",
    "L2_syntax_only",
    "L3_diagnostic_verifier",
    "L4_oracle_leak",
)

ALLOWED_NUDGE_FEEDBACK_LEVELS: frozenset[str] = frozenset(
    {
        "L1_blind_retry",
        "L2_syntax_only",
        "L3_diagnostic_verifier",
    }
)
PROHIBITED_ASSISTANCE_LEVELS: frozenset[str] = frozenset({"L4_oracle_leak"})
DEFAULT_NUDGE_FEEDBACK_LEVEL = "L2_syntax_only"


def normalize_nudge_feedback_level(level: str | None = None) -> str:
    """Validate and normalize nudge feedback information level fail-closed.

    ``L4_oracle_leak`` is explicitly prohibited for capability measurement and
    retry prompts. ``L0_bare_turn1`` has no retry feedback and is rejected here.
    """
    if level is None or not str(level).strip():
        return DEFAULT_NUDGE_FEEDBACK_LEVEL
    raw = str(level).strip()
    by_lower = {k.lower(): k for k in ASSISTANCE_LEVELS}
    canonical = by_lower.get(raw.lower())
    if canonical in PROHIBITED_ASSISTANCE_LEVELS:
        raise ValueError(
            f"Prohibited assistance level {canonical!r}: oracle leakage is disallowed for capability measurement."
        )
    if canonical not in ALLOWED_NUDGE_FEEDBACK_LEVELS:
        raise ValueError(
            f"Invalid nudge_feedback_level {level!r}. Expected one of {sorted(ALLOWED_NUDGE_FEEDBACK_LEVELS)}"
        )
    return canonical


def normalize_nudge_config(
    nudge_policy: str | None = None,
    nudge_retries: int | None = None,
) -> tuple[str, int]:
    """Normalize (nudge_policy, nudge_retries) fail-closed.

    When nudge_policy is omitted, preserve legacy Python API semantics:
    nudge_retries > 0 implies 'grader_error_retry'; otherwise 'none'/0.
    CLI defaults explicitly to (DEFAULT_NUDGE_POLICY, DEFAULT_NUDGE_RETRIES).
    """
    if nudge_policy is None or not str(nudge_policy).strip():
        retries = 0 if nudge_retries is None else int(nudge_retries)
        if retries < 0:
            raise ValueError(f"nudge_retries must be >= 0, got {retries}")
        return ("grader_error_retry", retries) if retries > 0 else ("none", 0)
    policy = str(nudge_policy).strip().lower()
    if policy not in NUDGE_POLICIES:
        raise ValueError(f"Invalid nudge_policy {nudge_policy!r}. Expected one of {sorted(NUDGE_POLICIES)}")
    if policy == "none":
        if nudge_retries is not None:
            retries = int(nudge_retries)
            if retries < 0:
                raise ValueError(f"nudge_retries must be >= 0, got {retries}")
            if retries > 0:
                raise ValueError(
                    f"Contradictory nudge config: nudge_policy='none' cannot be paired with nudge_retries={retries}"
                )
        return "none", 0
    retries = DEFAULT_NUDGE_RETRIES if nudge_retries is None else int(nudge_retries)
    if retries < 0:
        raise ValueError(f"nudge_retries must be >= 0, got {retries}")
    if retries == 0:
        raise ValueError(
            f"Contradictory nudge config: nudge_policy={policy!r} requires nudge_retries >= 1 (got 0)"
        )
    return policy, retries


def normalize_eval_axis(value: str | None, allowed: frozenset[str], axis_name: str, default: str = "unspecified") -> str:
    """Validate and normalize a layer/surface/protocol axis identifier fail-closed."""
    cleaned = str(value or "").strip().lower()
    if not cleaned:
        return default
    if cleaned not in allowed:
        raise ValueError(f"Invalid {axis_name} {value!r}. Expected one of {sorted(allowed)}")
    return cleaned

SUPPORTED_MODALITIES: frozenset[str] = frozenset({"text", "image", "audio", "embedding"})

SUPPORTED_CAPABILITIES: frozenset[str] = frozenset(
    {
        "json_schema_strict",
        "tool_calling",
        "thinking_toggle",
        "long_context_needle",
        "stateful_kv_reuse",
        "coding_edit",
        "diff_verification",
        "constraint_adherence",
        "refusal_calibration",
        "dependency_ordering",
        "evidence_conflict_resolution",
        "summarization",
        "pytest_drafting",
        "deliberation",
        "research_synthesis",
        "vision_mmproj",
        "audio_stt",
        "audio_tts",
        "embedding_retrieval",
        "instruction_following",
        "error_recovery",
    }
)

SUPPORTED_GRADERS: frozenset[str] = frozenset(
    {
        "exact_text",
        "json_object_exact",
        "json_schema",
        "strict_json_raw",
        "refusal_policy_check",
        "surgical_diff_check",
        "error_recovery_check",
        "tool_call_assertion",
        "regex_match",
        "numeric_bounds",
        "pytest_exec",
        "pytest_mutant_exec",
        "constraint_exec",
        "wer_threshold",
        "cosine_threshold",
    }
)

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def utc_now() -> str:
    """Return current UTC ISO-8601 timestamp with seconds precision."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def utc_stamp() -> str:
    """Return compact UTC stamp suitable for run directory names."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def canonical_sha256(obj: Any) -> str:
    """Return deterministic SHA-256 hex digest of any JSON-serializable object."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def safe_id(raw: str, prefix: str = "id") -> str:
    """Normalize an arbitrary string into a filesystem- and schema-safe identifier."""
    cleaned = "".join(ch if (ch.isalnum() or ch in "._:-") else "-" for ch in str(raw or "")).strip("-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{prefix}-{cleaned or 'unknown'}"
    return cleaned[:128]


def compute_settings_hash(settings: dict[str, Any] | None) -> str:
    """Return short 16-hex deterministic fingerprint for a runtime settings mapping."""
    return canonical_sha256(settings or {})[:16]


_SECRET_KEY_RE = re.compile(
    r"(?:^token$|api[_-]?key|secret|password|passwd|credential|authorization|bearer|private[_-]?key|"
    r"access[_-]?token|refresh[_-]?token|auth[_-]?token|id[_-]?token|cookie)",
    re.I,
)
DROP_VALUE = object()


def is_secret_key(key: str) -> bool:
    """Return True when a mapping key looks like a credential or secret name."""
    return bool(_SECRET_KEY_RE.search(str(key or "")))


def sanitize_public_value(
    value: Any,
    *,
    max_depth: int = 4,
    max_items: int = 64,
    max_str: int = 512,
) -> Any:
    """Return a bounded, JSON-safe, secret-scrubbed copy of ``value`` or ``DROP_VALUE``."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:max_str]
    if max_depth <= 0:
        return DROP_VALUE
    if isinstance(value, (list, tuple)):
        out_list: list[Any] = []
        for item in value:
            if len(out_list) >= max_items:
                break
            cleaned = sanitize_public_value(item, max_depth=max_depth - 1, max_items=max_items, max_str=max_str)
            if cleaned is not DROP_VALUE:
                out_list.append(cleaned)
        return out_list
    if isinstance(value, dict):
        out_dict: dict[str, Any] = {}
        for k in sorted(value.keys(), key=str):
            if len(out_dict) >= max_items:
                break
            ks = str(k)
            if len(ks) > 128 or is_secret_key(ks):
                continue
            cleaned = sanitize_public_value(value[k], max_depth=max_depth - 1, max_items=max_items, max_str=max_str)
            if cleaned is not DROP_VALUE:
                out_dict[ks] = cleaned
        return out_dict
    return DROP_VALUE
