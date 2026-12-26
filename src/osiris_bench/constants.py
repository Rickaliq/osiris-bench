"""Shared schema identifiers, vocabularies, hashing, and timestamp helpers."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

__version__ = "0.3.0"

SCHEMA_PREFLIGHT = "osiris-preflight-dossier/v1"
SCHEMA_POSTFLIGHT = "osiris-postflight-verdict/v1"
SCHEMA_CAMPAIGN = "osiris-campaign/v1"
SCHEMA_QUALITY_SAMPLE = "osiris-quality-sample/v1"
SCHEMA_PROBE_PACK = "osiris-probe-pack/v1"
SCHEMA_ROLE_SPEC = "osiris-role-requirement/v1"
SCHEMA_CONFIG = "osiris-config/v1"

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
