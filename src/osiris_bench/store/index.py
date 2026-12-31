"""Single rebuildable SQLite index over immutable Osiris Bench receipt bundles."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from osiris_bench.config.resolver import (
    QUANT_BITS_ESTIMATE,
    infer_model_family,
    load_architecture_priors,
    parse_params_b,
)
from osiris_bench.constants import utc_now
from osiris_bench.scoring.calibration import compute_pack_set_hash, wilson_ci_95

_EXTENDED_QUANT_BITS: dict[str, float] = {
    **QUANT_BITS_ESTIMATE,
    "q4_k_xl": 4.9,
    "q3_k_xl": 4.0,
    "q3_k_l": 4.1,
    "q2_k_xl": 3.3,
    "iq3_xxs": 3.06,
    "igsq3_xxs": 3.06,
    "iq3_xs": 3.3,
    "iq3_s": 3.44,
    "iq3_m": 3.66,
    "iq2_xxs": 2.06,
    "iq2_xs": 2.31,
    "iq2_s": 2.5,
    "iq2_m": 2.7,
    "iq1_s": 1.56,
    "iq1_m": 1.75,
    "fp8": 8.0,
    "fp4": 4.0,
    "int8": 8.0,
    "int4": 4.0,
    "awq": 4.0,
    "gptq": 4.0,
}

_QUANT_RECIPE_RE = re.compile(
    r"(?:^|[-_.\s])"
    r"((?:(?:reap\d+|qad|rco|ud)[-_]){0,3}"
    r"(?:igsq[1-8][-_](?:xxs|xs|s|m|l|xl)"
    r"|iq[1-4][-_](?:xxs|xs|s|m|nl)"
    r"|q[2-8][-_](?:k(?:[-_](?:xxs|xs|s|m|l|xl))?|0|1)"
    r"|fp(?:16|8|4)|bf16|f16|int[48]|awq|gptq))"
    r"(?:$|[-_.\s])",
    re.I,
)
_EXPLICIT_GB_RE = re.compile(r"(?:^|[-_.\s])(\d+)\s*gb(?:$|[-_.\s])", re.I)
_DECIMAL_PARAMS_RE = re.compile(r"(?:^|[-_.\s])(\d+)\.(\d+)\s*[bB](?:$|[-_.\s])")
_MULTIDIGIT_PARAMS_RE = re.compile(r"(?:^|[-_.\s])(\d{2,})\s*[bB](?:$|[-_.\s])")
_HYPHEN_PARAMS_RE = re.compile(r"(?:^|[-_.\s])(\d+)-(\d)\s*[bB](?:$|[-_.\s])")
_MOE_HINT_RE = re.compile(r"(?:^|[-_.\s])(?:moe|a\d+(?:\.\d+)?b)(?:$|[-_.\s])", re.I)
_TAMPER_KEYWORDS = (
    "anti_cheat",
    "anti-cheat",
    "verifier_tamper",
    "tamper_detected",
    "tampered",
    "tamper",
    "rubric_hash_mismatch",
    "rubric_mismatch",
    "hash_mismatch",
)
CANONICAL_MEMORY_SLICES: tuple[str, ...] = ("retrieval", "conflict_overwrite", "selective_forgetting")


def _estimate_quant_tier_bits(quant_recipe: str | None) -> float | None:
    if not quant_recipe:
        return None
    norm = re.sub(r"[^a-z0-9_]", "", quant_recipe.strip().lower())
    if norm in _EXTENDED_QUANT_BITS:
        return round(float(_EXTENDED_QUANT_BITS[norm]), 2)
    # Prefer longest known token match (e.g. q4_k_xl over q4_k, iq3_xxs over q3).
    for key in sorted(_EXTENDED_QUANT_BITS, key=len, reverse=True):
        if key in norm:
            return round(float(_EXTENDED_QUANT_BITS[key]), 2)
    m = re.search(r"(?:igs)?(?:i?q)(\d+)", norm)
    if m:
        return round(float(m.group(1)), 2)
    m_fp = re.search(r"(?:fp|int)(\d+)", norm)
    if m_fp:
        return round(float(m_fp.group(1)), 2)
    return None


def _parse_params_b_safe(model_id: str) -> float | None:
    text = model_id or ""
    m_dec = _DECIMAL_PARAMS_RE.search(text)
    if m_dec:
        return float(f"{m_dec.group(1)}.{m_dec.group(2)}")
    m_multi = _MULTIDIGIT_PARAMS_RE.search(text)
    if m_multi:
        return float(m_multi.group(1))
    m_hyph = _HYPHEN_PARAMS_RE.search(text)
    if m_hyph:
        return float(f"{m_hyph.group(1)}.{m_hyph.group(2)}")
    return parse_params_b(text)


def parse_model_quant_meta(
    model_id: str,
    settings: dict[str, Any] | None = None,
    *,
    runtime_id: str | None = None,
) -> dict[str, Any]:
    """Deterministically extract model family, arch class, quant recipe/bits, and fit regime hint.

    Never mutates ``model_id`` or ``settings``.
    """
    raw_id = str(model_id or "")
    cfg = settings if isinstance(settings, dict) else {}
    rt_clean = str(runtime_id or "").strip().lower()
    priors = load_architecture_priors()
    fam_id, fam_spec = infer_model_family(raw_id, priors)
    sparsity = str(fam_spec.get("sparsity_profile") or "dense").strip().lower()
    is_moe = sparsity != "dense" or bool(_MOE_HINT_RE.search(raw_id))
    arch_class = "moe" if is_moe else "dense"

    m_quant = _QUANT_RECIPE_RE.search(raw_id)
    quant_recipe = m_quant.group(1).upper().replace("-", "_") if m_quant else None
    quant_tier_bits = _estimate_quant_tier_bits(quant_recipe)

    n_gpu_layers = cfg.get("n_gpu_layers")
    ctx_size = cfg.get("ctx_size")
    params_b = _parse_params_b_safe(raw_id)
    m_gb = _EXPLICIT_GB_RE.search(raw_id)

    if rt_clean.endswith("_cli"):
        fit_regime_hint = "remote_or_unspecified"
    elif n_gpu_layers == 0:
        fit_regime_hint = "cpu_only"
    elif isinstance(n_gpu_layers, int) and not isinstance(n_gpu_layers, bool) and 0 < n_gpu_layers < 99:
        fit_regime_hint = "partial_offload"
    elif m_gb:
        fit_regime_hint = f"explicit_{m_gb.group(1)}gb"
    elif not cfg or (ctx_size is None and n_gpu_layers is None):
        fit_regime_hint = "remote_or_unspecified"
    elif params_b is not None and quant_tier_bits is not None:
        est_gb = params_b * quant_tier_bits / 8.0
        if est_gb <= 4.0:
            fit_regime_hint = "sub_8gb_fit"
        elif est_gb <= 10.0:
            fit_regime_hint = "8_12gb_fit"
        elif est_gb <= 15.0:
            fit_regime_hint = "16gb_fit"
        elif est_gb <= 22.0:
            fit_regime_hint = "24gb_fit"
        else:
            fit_regime_hint = "32gb_plus_fit"
    elif isinstance(ctx_size, int) and not isinstance(ctx_size, bool):
        fit_regime_hint = f"ctx_{ctx_size}_gpu"
    else:
        fit_regime_hint = "gpu_unknown_size"

    return {
        "model_family": fam_id,
        "arch_class": arch_class,
        "quant_recipe": quant_recipe,
        "quant_tier_bits": quant_tier_bits,
        "fit_regime_hint": fit_regime_hint,
    }


def _extract_integrity_flags(
    verdict: dict[str, Any],
    warm_samples: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Extract deterministic anti-cheat, verifier-tamper, and integrity gate flags."""
    flags: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(code: str, detail: str, kind: str = "deterministic") -> None:
        key = (code, detail[:120])
        if key not in seen:
            seen.add(key)
            flags.append({"code": code, "kind": kind, "detail": detail[:240]})

    checks = verdict.get("checks") if isinstance(verdict.get("checks"), dict) else {}
    layer_chk = checks.get("layer_isolation") if isinstance(checks.get("layer_isolation"), dict) else {}
    if layer_chk.get("status") == "FAILED":
        errs = "; ".join(str(e) for e in (layer_chk.get("errors") or [])) or "layer isolation failed"
        _add("layer_isolation_failed", errs)
    tel_chk = checks.get("telemetry_integrity") if isinstance(checks.get("telemetry_integrity"), dict) else {}
    if tel_chk.get("status") == "FAILED":
        errs = "; ".join(str(e) for e in (tel_chk.get("errors") or [])) or "telemetry integrity failed"
        _add("telemetry_integrity_failed", errs)

    # Scan verdict reasons and check errors for tamper / anti-cheat markers.
    text_sources: list[str] = [str(r) for r in (verdict.get("reasons") or [])]
    for chk_obj in checks.values():
        if isinstance(chk_obj, dict):
            text_sources.extend(str(e) for e in (chk_obj.get("errors") or []))
    for txt in text_sources:
        low = txt.lower()
        if any(kw in low for kw in _TAMPER_KEYWORDS):
            _add("verifier_tamper_flag", txt)

    # Scan explicit sample-level integrity / tamper metadata and scorer details.
    for s in warm_samples:
        md = s.get("metadata") if isinstance(s.get("metadata"), dict) else {}
        sr = s.get("scorer_receipt") if isinstance(s.get("scorer_receipt"), dict) else {}
        pid = str(s.get("probe_id") or "probe")
        for flag_key in ("anti_cheat_flag", "verifier_tampered", "tamper_detected", "rubric_mismatch"):
            if md.get(flag_key):
                _add(flag_key, f"{pid}: {md.get(flag_key)}")
        detail = str(sr.get("detail") or "")
        low_detail = detail.lower()
        if any(kw in low_detail for kw in _TAMPER_KEYWORDS):
            _add("verifier_tamper_flag", f"{pid}: {detail}")

    return flags


def _classify_memory_slices(text: str) -> set[str]:
    low = text.strip().lower()
    out: set[str] = set()
    if not low:
        return out
    if low == "retrieval" or "long_context" in low or "needle" in low or "retrieval" in low:
        out.add("retrieval")
    if (
        low == "conflict_overwrite"
        or "conflict_overwrite" in low
        or "conflict-overwrite" in low
        or "overwrite" in low
        or "conflict_" in low
        or "stale_state" in low
    ):
        out.add("conflict_overwrite")
    if (
        low == "selective_forgetting"
        or "selective_forgetting" in low
        or "selective-forgetting" in low
        or "forgetting" in low
        or "eviction" in low
    ):
        out.add("selective_forgetting")
    return out


def _extract_pathology_metrics(
    warm_samples: list[dict[str, Any]],
    campaign: dict[str, Any],
) -> dict[str, Any]:
    """Extract schema-additive timeout_rate, suspected_loop_count, failed_infra_count, max_tool_retries, and memory_slices."""
    timeouts = 0
    suspected_loops = 0
    failed_infra = 0
    retry_vals: list[int] = []
    slices: set[str] = set()

    for raw in (campaign.get("memory_slices") or []):
        slices.update(_classify_memory_slices(str(raw)))
    for pid in (campaign.get("probe_pack_ids") or []):
        slices.update(_classify_memory_slices(str(pid)))

    for s in warm_samples:
        md = s.get("metadata") if isinstance(s.get("metadata"), dict) else {}
        sr = s.get("scorer_receipt") if isinstance(s.get("scorer_receipt"), dict) else {}
        nr = s.get("normalized_result") if isinstance(s.get("normalized_result"), dict) else {}

        # Timeout detection (strictly deterministic signals).
        stop_reason = str(md.get("stop_reason") or "").strip().lower()
        outcome_class = str(md.get("outcome_class") or "").strip().lower()
        is_timeout = (
            md.get("timed_out") is True
            or outcome_class == "failed_turn_timeout"
            or stop_reason in {"turn_timeout", "stream_stall"}
            or str(md.get("status") or "").strip().lower() == "timeout"
            or str(sr.get("finish_reason") or "").strip().lower() in {"timeout", "turn_timeout", "stream_stall"}
            or "timeout" in str(nr.get("error") or "").lower()
            or "stream_stall" in str(nr.get("error") or "").lower()
        )
        if is_timeout:
            timeouts += 1
        if md.get("suspected_loop") is True:
            suspected_loops += 1
        if outcome_class == "failed_infra" or md.get("infra_error") is True:
            failed_infra += 1

        # Retry count extraction (explicit fields first, else tool_loop_turns - 1 when interventions recorded).
        interventions = md.get("interventions") if isinstance(md.get("interventions"), dict) else None
        retry_val: int | None = None
        for rkey in ("tool_retries", "retry_count", "max_tool_retries"):
            rv = md.get(rkey)
            if isinstance(rv, (int, float)) and not isinstance(rv, bool) and rv >= 0:
                retry_val = int(rv)
                break
        if retry_val is None and interventions is not None:
            for rkey in ("retries", "tool_retries"):
                rv = interventions.get(rkey)
                if isinstance(rv, (int, float)) and not isinstance(rv, bool) and rv >= 0:
                    retry_val = int(rv)
                    break
        if retry_val is None and interventions is not None:
            turns = md.get("tool_loop_turns")
            if isinstance(turns, int) and not isinstance(turns, bool) and turns >= 1:
                retry_val = max(0, turns - 1)
        if retry_val is not None:
            retry_vals.append(retry_val)

        # Memory-slice tag extraction.
        for key in ("memory_slice", "capability_axis"):
            if md.get(key):
                slices.update(_classify_memory_slices(str(md[key])))
        for key in ("memory_slices", "tags"):
            vals = md.get(key)
            if isinstance(vals, (list, tuple)):
                for v in vals:
                    slices.update(_classify_memory_slices(str(v)))
        for key in ("pack_id", "probe_id"):
            if s.get(key):
                slices.update(_classify_memory_slices(str(s[key])))

    timeout_rate = round(timeouts / len(warm_samples), 4) if warm_samples else None
    max_tool_retries = max(retry_vals) if retry_vals else None
    canonical = [sl for sl in CANONICAL_MEMORY_SLICES if sl in slices]
    return {
        "timeout_rate": timeout_rate,
        "suspected_loop_count": suspected_loops,
        "failed_infra_count": failed_infra,
        "max_tool_retries": max_tool_retries,
        "memory_slices": canonical,
    }


def default_index_db() -> Path:
    """Resolve default index DB path from OSIRIS_INDEX_DB or XDG user data dir (never CWD)."""
    env = os.environ.get("OSIRIS_INDEX_DB", "").strip()
    if env:
        return Path(env)
    return Path.home() / ".local" / "share" / "0-Osiris" / "osiris.sqlite3"


def default_runs_dir(*, cwd: Path | None = None) -> Path:
    """Resolve default runs directory from OSIRIS_RUNS_DIR, repo checkout, or XDG user data dir."""
    env = os.environ.get("OSIRIS_RUNS_DIR", "").strip()
    if env:
        return Path(env)
    here = Path(cwd) if cwd is not None else Path.cwd()
    if (here / "src" / "osiris_bench").is_dir() and (here / "runs").is_dir():
        return here / "runs"
    return Path.home() / ".local" / "share" / "0-Osiris" / "runs"


DEFAULT_INDEX_DB = default_index_db()
DEFAULT_RUNS_DIR = default_runs_dir()


class IndexStore:
    """Indexes receipt bundles for fast cache reuse, working configs, role matching, and reporting."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_index_db()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS indexed_runs (
                    run_id TEXT PRIMARY KEY,
                    run_dir TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    runtime_id TEXT NOT NULL,
                    hardware_signature TEXT NOT NULL,
                    role_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    settings_hash TEXT NOT NULL,
                    settings_json TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    promotion_eligible INTEGER NOT NULL DEFAULT 0,
                    first_pass_accuracy REAL,
                    recovered_accuracy REAL,
                    avg_decode_tps REAL,
                    tps_cv_pct REAL,
                    cross_probe_tps_cv_pct REAL,
                    tps_basis TEXT,
                    tps_sla_enforced INTEGER,
                    pack_ids_json TEXT NOT NULL DEFAULT '[]',
                    pack_set_hash TEXT,
                    probe_count INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL,
                    total_ms REAL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    thinking_tokens INTEGER,
                    reasoning_content_chars INTEGER,
                    thinking_tokens_basis TEXT,
                    thinking_tokens_estimated INTEGER,
                    schema_enforcement_mode TEXT,
                    used_output_schema_count INTEGER,
                    eval_layer TEXT NOT NULL DEFAULT 'unspecified',
                    tool_surface TEXT NOT NULL DEFAULT 'unspecified',
                    tool_protocol TEXT NOT NULL DEFAULT 'unspecified',
                    harness_id TEXT NOT NULL DEFAULT 'unspecified',
                    harness_version TEXT,
                    harness_config_sha256 TEXT,
                    isolation_mode TEXT,
                    layer_preset TEXT,
                    config_profile_id TEXT,
                    config_profile_sha256 TEXT,
                    harness_lift REAL,
                    resolved_accuracy REAL,
                    nudge_lift REAL,
                    tool_loop_recovered_count INTEGER,
                    tool_loop_lift REAL,
                    avg_turns_to_pass REAL,
                    mean_nudges REAL,
                    nudge_triggered_count INTEGER,
                    nudge_recovered_count INTEGER,
                    nudge_skipped_count INTEGER,
                    nudge_tokens_total INTEGER,
                    nudge_ms_total REAL,
                    nudge_cost_usd_total REAL,
                    resolved_sla_eligible INTEGER,
                    recovery_active INTEGER,
                    out_of_envelope INTEGER NOT NULL DEFAULT 0,
                    setting_skew_json TEXT NOT NULL DEFAULT '[]',
                    turn1_fingerprint TEXT,
                    failed_turn_timeout_count INTEGER,
                    ttc_ms_mean REAL,
                    ttc_ms_p50 REAL,
                    ttc_ms_p90 REAL,
                    tokens_per_solved_task REAL,
                    mean_tokens_all_tasks REAL,
                    nudge_tokens_per_recovered REAL,
                    nudge_policy TEXT,
                    nudge_retries_max INTEGER,
                    nudge_feedback_level TEXT,
                    nudge_feedback_schedule_json TEXT,
                    nudge_step_summary_json TEXT,
                    pass_at_l0_count INTEGER,
                    first_pass_accuracy_l0 REAL,
                    nudge_flip_regression_count INTEGER,
                    item_flip_regression_count INTEGER,
                    disposition_counts_json TEXT NOT NULL DEFAULT '{}',
                    calibration_counts_json TEXT NOT NULL DEFAULT '{}',
                    assistance_level_counts_json TEXT NOT NULL DEFAULT '{}',
                    assisted_pass_counts_json TEXT NOT NULL DEFAULT '{}',
                    item_disposition_counts_json TEXT NOT NULL DEFAULT '{}',
                    item_calibration_counts_json TEXT NOT NULL DEFAULT '{}',
                    model_family TEXT,
                    arch_class TEXT,
                    quant_recipe TEXT,
                    quant_tier_bits REAL,
                    fit_regime_hint TEXT,
                    timeout_rate REAL,
                    suspected_loop_count INTEGER,
                    failed_infra_count INTEGER,
                    max_tool_retries INTEGER,
                    memory_slices_json TEXT NOT NULL DEFAULT '[]',
                    integrity_flags_json TEXT NOT NULL DEFAULT '[]',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    dossier_sha256 TEXT NOT NULL,
                    samples_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS idx_runs_lookup
                    ON indexed_runs (model_id, runtime_id, hardware_signature, role_id, settings_hash);
                CREATE INDEX IF NOT EXISTS idx_runs_role_verdict
                    ON indexed_runs (role_id, verdict, promotion_eligible);
                """
            )
            existing = {r["name"] for r in con.execute("PRAGMA table_info(indexed_runs)").fetchall()}
            migrations = {
                "recovered_accuracy": "REAL",
                "cross_probe_tps_cv_pct": "REAL",
                "tps_basis": "TEXT",
                "tps_sla_enforced": "INTEGER",
                "pack_ids_json": "TEXT NOT NULL DEFAULT '[]'",
                "pack_set_hash": "TEXT",
                "probe_count": "INTEGER NOT NULL DEFAULT 0",
                "cost_usd": "REAL",
                "total_ms": "REAL",
                "prompt_tokens": "INTEGER",
                "completion_tokens": "INTEGER",
                "thinking_tokens": "INTEGER",
                "reasoning_content_chars": "INTEGER",
                "thinking_tokens_basis": "TEXT",
                "thinking_tokens_estimated": "INTEGER",
                "schema_enforcement_mode": "TEXT",
                "used_output_schema_count": "INTEGER",
                "eval_layer": "TEXT NOT NULL DEFAULT 'unspecified'",
                "tool_surface": "TEXT NOT NULL DEFAULT 'unspecified'",
                "tool_protocol": "TEXT NOT NULL DEFAULT 'unspecified'",
                "harness_id": "TEXT NOT NULL DEFAULT 'unspecified'",
                "harness_version": "TEXT",
                "harness_config_sha256": "TEXT",
                "isolation_mode": "TEXT",
                "layer_preset": "TEXT",
                "config_profile_id": "TEXT",
                "config_profile_sha256": "TEXT",
                "harness_lift": "REAL",
                "resolved_accuracy": "REAL",
                "nudge_lift": "REAL",
                "tool_loop_recovered_count": "INTEGER",
                "tool_loop_lift": "REAL",
                "avg_turns_to_pass": "REAL",
                "mean_nudges": "REAL",
                "nudge_triggered_count": "INTEGER",
                "nudge_recovered_count": "INTEGER",
                "nudge_skipped_count": "INTEGER",
                "nudge_tokens_total": "INTEGER",
                "nudge_ms_total": "REAL",
                "nudge_cost_usd_total": "REAL",
                "resolved_sla_eligible": "INTEGER",
                "recovery_active": "INTEGER",
                "out_of_envelope": "INTEGER NOT NULL DEFAULT 0",
                "setting_skew_json": "TEXT NOT NULL DEFAULT '[]'",
                "turn1_fingerprint": "TEXT",
                "failed_turn_timeout_count": "INTEGER",
                "ttc_ms_mean": "REAL",
                "ttc_ms_p50": "REAL",
                "ttc_ms_p90": "REAL",
                "tokens_per_solved_task": "REAL",
                "mean_tokens_all_tasks": "REAL",
                "nudge_tokens_per_recovered": "REAL",
                "nudge_policy": "TEXT",
                "nudge_retries_max": "INTEGER",
                "nudge_feedback_level": "TEXT",
                "nudge_feedback_schedule_json": "TEXT",
                "nudge_step_summary_json": "TEXT",
                "pass_at_l0_count": "INTEGER",
                "first_pass_accuracy_l0": "REAL",
                "nudge_flip_regression_count": "INTEGER",
                "item_flip_regression_count": "INTEGER",
                "disposition_counts_json": "TEXT NOT NULL DEFAULT '{}'",
                "calibration_counts_json": "TEXT NOT NULL DEFAULT '{}'",
                "assistance_level_counts_json": "TEXT NOT NULL DEFAULT '{}'",
                "assisted_pass_counts_json": "TEXT NOT NULL DEFAULT '{}'",
                "item_disposition_counts_json": "TEXT NOT NULL DEFAULT '{}'",
                "item_calibration_counts_json": "TEXT NOT NULL DEFAULT '{}'",
                "model_family": "TEXT",
                "arch_class": "TEXT",
                "quant_recipe": "TEXT",
                "quant_tier_bits": "REAL",
                "fit_regime_hint": "TEXT",
                "timeout_rate": "REAL",
                "suspected_loop_count": "INTEGER",
                "failed_infra_count": "INTEGER",
                "max_tool_retries": "INTEGER",
                "memory_slices_json": "TEXT NOT NULL DEFAULT '[]'",
                "integrity_flags_json": "TEXT NOT NULL DEFAULT '[]'",
                "warnings_json": "TEXT NOT NULL DEFAULT '[]'",
            }
            for col, col_type in migrations.items():
                if col not in existing:
                    con.execute(f"ALTER TABLE indexed_runs ADD COLUMN {col} {col_type}")

    def index_run_dir(self, run_dir: Path | str) -> dict[str, Any]:
        """Read a receipt bundle directory and upsert it into osiris.sqlite3."""
        rd = Path(run_dir)
        dossier = json.loads((rd / "preflight_dossier.json").read_text(encoding="utf-8"))
        campaign = json.loads((rd / "campaign.json").read_text(encoding="utf-8"))
        verdict = json.loads((rd / "postflight_verdict.json").read_text(encoding="utf-8"))

        target = dossier.get("target") or {}
        eval_ctx = (
            campaign.get("eval_context")
            if isinstance(campaign.get("eval_context"), dict) and campaign.get("eval_context")
            else (target.get("eval_context") if isinstance(target.get("eval_context"), dict) else {})
        )
        runtime_obs_sum = campaign.get("runtime_obs_summary") if isinstance(campaign.get("runtime_obs_summary"), dict) else {}
        harness_meta = runtime_obs_sum.get("harness_meta") if isinstance(runtime_obs_sum.get("harness_meta"), dict) else {}
        eval_layer = str(
            eval_ctx.get("eval_layer")
            or runtime_obs_sum.get("eval_layer")
            or harness_meta.get("eval_layer")
            or ("prompt_wrapped" if str(harness_meta.get("runtime_kind") or "") == "cli_harness" else "unspecified")
        ).strip().lower() or "unspecified"
        tool_surface = str(
            eval_ctx.get("tool_surface")
            or runtime_obs_sum.get("tool_surface")
            or harness_meta.get("tool_surface")
            or "unspecified"
        ).strip().lower() or "unspecified"
        tool_protocol = str(
            eval_ctx.get("tool_protocol")
            or runtime_obs_sum.get("tool_protocol")
            or harness_meta.get("tool_protocol")
            or "unspecified"
        ).strip().lower() or "unspecified"
        harness_id = str(
            eval_ctx.get("harness_id")
            or runtime_obs_sum.get("harness_id")
            or harness_meta.get("harness_id")
            or harness_meta.get("adapter_id")
            or ("none" if eval_layer == "bare_model" else "unspecified")
        ).strip().lower() or "unspecified"
        samples = campaign.get("samples") or []
        warm_samples = [s for s in samples if s.get("phase") != "warmup"]
        sample_harness_version = next(
            (
                str((s.get("metadata") or {}).get("harness_version")).strip()
                for s in warm_samples
                if (s.get("metadata") or {}).get("harness_version")
            ),
            None,
        )
        sample_harness_sha = next(
            (
                str((s.get("metadata") or {}).get("harness_config_sha256")).strip()
                for s in warm_samples
                if (s.get("metadata") or {}).get("harness_config_sha256")
            ),
            None,
        )
        harness_version = (
            eval_ctx.get("harness_version")
            or harness_meta.get("cli_version")
            or runtime_obs_sum.get("harness_version")
            or sample_harness_version
        )
        harness_config_sha256 = (
            eval_ctx.get("harness_config_sha256")
            or harness_meta.get("harness_config_sha256")
            or runtime_obs_sum.get("harness_config_sha256")
            or sample_harness_sha
        )
        isolation_mode = eval_ctx.get("isolation_mode") or harness_meta.get("isolation_mode")
        layer_preset = eval_ctx.get("layer_preset") or runtime_obs_sum.get("layer_preset")
        config_profile_id = eval_ctx.get("config_profile_id")
        config_profile_sha256 = eval_ctx.get("config_profile_sha256")
        fpa_val = verdict.get("first_pass_accuracy")
        rca_val = verdict.get("recovered_accuracy")
        harness_lift = verdict.get("harness_lift")
        if harness_lift is None and isinstance(fpa_val, (int, float)) and isinstance(rca_val, (int, float)):
            harness_lift = round(float(rca_val) - float(fpa_val), 4)
        stab = (verdict.get("checks") or {}).get("repetition_stability") or {}
        pack_ids = list(campaign.get("probe_pack_ids") or sorted({str(s.get("pack_id")) for s in warm_samples if s.get("pack_id")}))
        unique_probe_keys = sorted(
            {
                f"{s.get('pack_id') or ''}/{s.get('probe_id') or ''}"
                for s in warm_samples
                if s.get("probe_id")
            }
        )
        pack_set_hash = compute_pack_set_hash(unique_probe_keys) if unique_probe_keys else None

        think_vals: list[int] = []
        reasoning_chars_vals: list[int] = []
        think_est_vals: list[int] = []
        schema_modes: set[str] = set()
        used_schema_count = 0
        saw_schema_flag = False
        for s in warm_samples:
            md = s.get("metadata") or {}
            reported_tk: int | None = None
            for tk in ("thinking_tokens", "reasoning_output_tokens", "reasoning_tokens"):
                tv = md.get(tk)
                if isinstance(tv, (int, float)) and not isinstance(tv, bool) and tv >= 0:
                    reported_tk = int(tv)
                    think_vals.append(reported_tk)
                    break
            rc = md.get("reasoning_content_chars")
            if isinstance(rc, (int, float)) and not isinstance(rc, bool) and rc >= 0:
                rc_int = int(rc)
                reasoning_chars_vals.append(rc_int)
                if reported_tk is None and rc_int > 0:
                    est_raw = md.get("thinking_tokens_estimated")
                    if isinstance(est_raw, int) and not isinstance(est_raw, bool) and est_raw >= 0:
                        think_est_vals.append(est_raw)
                    else:
                        think_est_vals.append(int(math.ceil(rc_int / 4)))
            sm = md.get("schema_enforcement_mode")
            if sm:
                schema_modes.add(str(sm))
            if isinstance(md.get("used_output_schema"), bool):
                saw_schema_flag = True
                if md["used_output_schema"]:
                    used_schema_count += 1
        thinking_tokens = sum(think_vals) if think_vals else None
        reasoning_content_chars = sum(reasoning_chars_vals) if reasoning_chars_vals else None
        if think_vals:
            thinking_tokens_basis: str | None = "reported"
            thinking_tokens_estimated: int | None = None
        elif think_est_vals:
            thinking_tokens_basis = "estimated"
            thinking_tokens_estimated = sum(think_est_vals)
        else:
            thinking_tokens_basis = None
            thinking_tokens_estimated = None
        schema_enforcement_mode = ",".join(sorted(schema_modes)) if schema_modes else None
        used_output_schema_count = used_schema_count if saw_schema_flag else None

        def _sum_opt(key: str, *, as_int: bool = False) -> float | int | None:
            vals = [
                (s.get("normalized_result") or {}).get(key)
                for s in warm_samples
                if isinstance((s.get("normalized_result") or {}).get(key), (int, float))
            ]
            if not vals:
                return None
            total = sum(vals)
            return int(total) if as_int else round(float(total), 6)

        raw_basis = stab.get("tps_basis")
        if isinstance(raw_basis, list):
            tps_basis = ",".join(str(b) for b in raw_basis if b) or None
        elif raw_basis:
            tps_basis = str(raw_basis)
        else:
            meta_bases = sorted({str((s.get("metadata") or {}).get("tps_basis")) for s in warm_samples if (s.get("metadata") or {}).get("tps_basis")})
            tps_basis = ",".join(meta_bases) or None

        sla_enf = stab.get("tps_sla_enforced")
        tps_sla_enforced = int(bool(sla_enf)) if isinstance(sla_enf, bool) else None

        # Keep legacy pre-v0.2.4 cross-probe CV out of repeat CV column.
        probe_counts: dict[str, int] = {}
        for s in warm_samples:
            pid = str(s.get("probe_id") or "")
            if pid:
                probe_counts[pid] = probe_counts.get(pid, 0) + 1
        has_repeats = any(c >= 2 for c in probe_counts.values())
        if "cross_probe_tps_cv_pct" in stab:
            tps_cv_pct = stab.get("tps_cv_pct")
            cross_probe_cv = stab.get("cross_probe_tps_cv_pct")
        elif has_repeats:
            tps_cv_pct = stab.get("tps_cv_pct")
            cross_probe_cv = None
        else:
            tps_cv_pct = None
            cross_probe_cv = stab.get("tps_cv_pct")

        model_id_str = str(target.get("model_id") or "")
        runtime_id_str = str(target.get("runtime_id") or "")
        settings_obj = target.get("settings") if isinstance(target.get("settings"), dict) else {}
        mq_meta = parse_model_quant_meta(model_id_str, settings_obj, runtime_id=runtime_id_str)
        integrity_flags = _extract_integrity_flags(verdict, warm_samples)
        pathology = _extract_pathology_metrics(warm_samples, campaign)

        row = {
            "run_id": str(campaign.get("run_id") or rd.name),
            "run_dir": str(rd.resolve()),
            "recorded_at": str(verdict.get("generated_at") or utc_now()),
            "model_id": model_id_str,
            "runtime_id": str(target.get("runtime_id") or ""),
            "hardware_signature": str(target.get("hardware_signature") or ""),
            "role_id": str(campaign.get("role_id") or (dossier.get("role_spec") or {}).get("role_id") or ""),
            "mode": str(dossier.get("mode") or "remote"),
            "settings_hash": str(target.get("settings_hash") or ""),
            "settings_json": json.dumps(settings_obj, sort_keys=True),
            "verdict": str(verdict.get("verdict") or "UNKNOWN"),
            "promotion_eligible": 1 if verdict.get("promotion_eligible") else 0,
            "first_pass_accuracy": verdict.get("first_pass_accuracy"),
            "recovered_accuracy": verdict.get("recovered_accuracy"),
            "avg_decode_tps": stab.get("avg_decode_tps"),
            "tps_cv_pct": tps_cv_pct,
            "cross_probe_tps_cv_pct": cross_probe_cv,
            "tps_basis": tps_basis,
            "tps_sla_enforced": tps_sla_enforced,
            "pack_ids_json": json.dumps(pack_ids),
            "pack_set_hash": pack_set_hash,
            "probe_count": len(unique_probe_keys),
            "cost_usd": _sum_opt("cost_usd"),
            "total_ms": _sum_opt("total_ms"),
            "prompt_tokens": _sum_opt("prompt_tokens", as_int=True),
            "completion_tokens": _sum_opt("completion_tokens", as_int=True),
            "thinking_tokens": thinking_tokens,
            "reasoning_content_chars": reasoning_content_chars,
            "thinking_tokens_basis": thinking_tokens_basis,
            "thinking_tokens_estimated": thinking_tokens_estimated,
            "schema_enforcement_mode": schema_enforcement_mode,
            "used_output_schema_count": used_output_schema_count,
            "eval_layer": eval_layer,
            "tool_surface": tool_surface,
            "tool_protocol": tool_protocol,
            "harness_id": harness_id,
            "harness_version": str(harness_version) if harness_version is not None else None,
            "harness_config_sha256": str(harness_config_sha256) if harness_config_sha256 is not None else None,
            "isolation_mode": str(isolation_mode) if isolation_mode is not None else None,
            "layer_preset": str(layer_preset) if layer_preset is not None else None,
            "config_profile_id": str(config_profile_id) if config_profile_id is not None else None,
            "config_profile_sha256": str(config_profile_sha256) if config_profile_sha256 is not None else None,
            "harness_lift": float(harness_lift) if isinstance(harness_lift, (int, float)) else None,
            "resolved_accuracy": verdict.get("resolved_accuracy", rca_val),
            "nudge_lift": verdict.get("nudge_lift"),
            "tool_loop_recovered_count": verdict.get("tool_loop_recovered_count"),
            "tool_loop_lift": verdict.get("tool_loop_lift"),
            "avg_turns_to_pass": verdict.get("avg_turns_to_pass"),
            "mean_nudges": verdict.get("mean_nudges"),
            "nudge_triggered_count": verdict.get("nudge_triggered_count"),
            "nudge_recovered_count": verdict.get("nudge_recovered_count"),
            "nudge_skipped_count": verdict.get("nudge_skipped_count"),
            "nudge_tokens_total": verdict.get("nudge_tokens_total"),
            "nudge_ms_total": verdict.get("nudge_ms_total"),
            "nudge_cost_usd_total": verdict.get("nudge_cost_usd_total"),
            "resolved_sla_eligible": (
                None
                if verdict.get("resolved_sla_eligible") is None
                else int(bool(verdict.get("resolved_sla_eligible")))
            ),
            "recovery_active": (
                None
                if verdict.get("recovery_active") is None
                else int(bool(verdict.get("recovery_active")))
            ),
            "out_of_envelope": 1 if (verdict.get("out_of_envelope") or dossier.get("out_of_envelope")) else 0,
            "setting_skew_json": json.dumps(
                list(verdict.get("setting_skew") if verdict.get("setting_skew") is not None else (dossier.get("setting_skew") or []))
            ),
            "turn1_fingerprint": verdict.get("turn1_fingerprint") or eval_ctx.get("turn1_fingerprint"),
            "failed_turn_timeout_count": verdict.get("failed_turn_timeout_count"),
            "ttc_ms_mean": verdict.get("ttc_ms_mean"),
            "ttc_ms_p50": verdict.get("ttc_ms_p50"),
            "ttc_ms_p90": verdict.get("ttc_ms_p90"),
            "tokens_per_solved_task": verdict.get("tokens_per_solved_task"),
            "mean_tokens_all_tasks": verdict.get("mean_tokens_all_tasks"),
            "nudge_tokens_per_recovered": verdict.get("nudge_tokens_per_recovered"),
            "nudge_policy": verdict.get("nudge_policy") or eval_ctx.get("nudge_policy") or "none",
            "nudge_retries_max": (
                int(verdict.get("nudge_retries_max"))
                if isinstance(verdict.get("nudge_retries_max"), int)
                else int(eval_ctx.get("nudge_retries_max") or 0)
            ),
            "nudge_feedback_level": verdict.get("nudge_feedback_level") or eval_ctx.get("nudge_feedback_level"),
            "nudge_feedback_schedule_json": (
                json.dumps(list(verdict.get("nudge_feedback_schedule") or eval_ctx.get("nudge_feedback_schedule")))
                if (verdict.get("nudge_feedback_schedule") or eval_ctx.get("nudge_feedback_schedule"))
                else None
            ),
            "nudge_step_summary_json": (
                json.dumps(list(verdict.get("nudge_step_summary")))
                if verdict.get("nudge_step_summary")
                else None
            ),
            "pass_at_l0_count": verdict.get("pass_at_l0_count"),
            "first_pass_accuracy_l0": verdict.get("first_pass_accuracy_l0"),
            "nudge_flip_regression_count": verdict.get("nudge_flip_regression_count"),
            "item_flip_regression_count": verdict.get("item_flip_regression_count"),
            "disposition_counts_json": json.dumps(verdict.get("disposition_counts") or {}),
            "calibration_counts_json": json.dumps(verdict.get("calibration_counts") or {}),
            "assistance_level_counts_json": json.dumps(verdict.get("assistance_level_counts") or {}),
            "assisted_pass_counts_json": json.dumps(verdict.get("assisted_pass_counts") or {}),
            "item_disposition_counts_json": json.dumps(verdict.get("item_disposition_counts") or {}),
            "item_calibration_counts_json": json.dumps(verdict.get("item_calibration_counts") or {}),
            "model_family": mq_meta["model_family"],
            "arch_class": mq_meta["arch_class"],
            "quant_recipe": mq_meta["quant_recipe"],
            "quant_tier_bits": mq_meta["quant_tier_bits"],
            "fit_regime_hint": mq_meta["fit_regime_hint"],
            "timeout_rate": pathology["timeout_rate"],
            "suspected_loop_count": (
                verdict.get("suspected_loop_count")
                if verdict.get("suspected_loop_count") is not None
                else pathology["suspected_loop_count"]
            ),
            "failed_infra_count": (
                verdict.get("failed_infra_count")
                if verdict.get("failed_infra_count") is not None
                else pathology["failed_infra_count"]
            ),
            "max_tool_retries": pathology["max_tool_retries"],
            "memory_slices_json": json.dumps(pathology["memory_slices"]),
            "integrity_flags_json": json.dumps(integrity_flags),
            "warnings_json": json.dumps(list(stab.get("warnings") or [])),
            "dossier_sha256": str(dossier.get("dossier_sha256") or ""),
            "samples_json": json.dumps(samples),
        }
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO indexed_runs (
                    run_id, run_dir, recorded_at, model_id, runtime_id, hardware_signature,
                    role_id, mode, settings_hash, settings_json, verdict, promotion_eligible,
                    first_pass_accuracy, recovered_accuracy, avg_decode_tps, tps_cv_pct,
                    cross_probe_tps_cv_pct, tps_basis, tps_sla_enforced, pack_ids_json,
                    pack_set_hash, probe_count, cost_usd, total_ms, prompt_tokens,
                    completion_tokens, thinking_tokens, reasoning_content_chars,
                    thinking_tokens_basis, thinking_tokens_estimated, schema_enforcement_mode,
                    used_output_schema_count, eval_layer, tool_surface, tool_protocol,
                    harness_id, harness_version, harness_config_sha256, isolation_mode,
                    layer_preset, config_profile_id, config_profile_sha256, harness_lift, resolved_accuracy, nudge_lift, tool_loop_recovered_count, tool_loop_lift, avg_turns_to_pass,
                    mean_nudges, nudge_triggered_count, nudge_recovered_count, nudge_skipped_count,
                    nudge_tokens_total, nudge_ms_total, nudge_cost_usd_total, resolved_sla_eligible,
                    recovery_active, out_of_envelope, setting_skew_json, turn1_fingerprint, failed_turn_timeout_count,
                    ttc_ms_mean, ttc_ms_p50, ttc_ms_p90, tokens_per_solved_task, mean_tokens_all_tasks, nudge_tokens_per_recovered,
                    nudge_policy, nudge_retries_max,
                    nudge_feedback_level, nudge_feedback_schedule_json, nudge_step_summary_json,
                    pass_at_l0_count, first_pass_accuracy_l0,
                    nudge_flip_regression_count, item_flip_regression_count,
                    disposition_counts_json, calibration_counts_json,
                    assistance_level_counts_json, assisted_pass_counts_json,
                    item_disposition_counts_json, item_calibration_counts_json,
                    model_family, arch_class, quant_recipe, quant_tier_bits, fit_regime_hint,
                    timeout_rate, suspected_loop_count, failed_infra_count, max_tool_retries, memory_slices_json, integrity_flags_json,
                    warnings_json, dossier_sha256, samples_json
                ) VALUES (
                    :run_id, :run_dir, :recorded_at, :model_id, :runtime_id, :hardware_signature,
                    :role_id, :mode, :settings_hash, :settings_json, :verdict, :promotion_eligible,
                    :first_pass_accuracy, :recovered_accuracy, :avg_decode_tps, :tps_cv_pct,
                    :cross_probe_tps_cv_pct, :tps_basis, :tps_sla_enforced, :pack_ids_json,
                    :pack_set_hash, :probe_count, :cost_usd, :total_ms, :prompt_tokens,
                    :completion_tokens, :thinking_tokens, :reasoning_content_chars,
                    :thinking_tokens_basis, :thinking_tokens_estimated, :schema_enforcement_mode,
                    :used_output_schema_count, :eval_layer, :tool_surface, :tool_protocol,
                    :harness_id, :harness_version, :harness_config_sha256, :isolation_mode,
                    :layer_preset, :config_profile_id, :config_profile_sha256, :harness_lift, :resolved_accuracy, :nudge_lift, :tool_loop_recovered_count, :tool_loop_lift, :avg_turns_to_pass,
                    :mean_nudges, :nudge_triggered_count, :nudge_recovered_count, :nudge_skipped_count,
                    :nudge_tokens_total, :nudge_ms_total, :nudge_cost_usd_total, :resolved_sla_eligible,
                    :recovery_active, :out_of_envelope, :setting_skew_json, :turn1_fingerprint, :failed_turn_timeout_count,
                    :ttc_ms_mean, :ttc_ms_p50, :ttc_ms_p90, :tokens_per_solved_task, :mean_tokens_all_tasks, :nudge_tokens_per_recovered,
                    :nudge_policy, :nudge_retries_max,
                    :nudge_feedback_level, :nudge_feedback_schedule_json, :nudge_step_summary_json,
                    :pass_at_l0_count, :first_pass_accuracy_l0,
                    :nudge_flip_regression_count, :item_flip_regression_count,
                    :disposition_counts_json, :calibration_counts_json,
                    :assistance_level_counts_json, :assisted_pass_counts_json,
                    :item_disposition_counts_json, :item_calibration_counts_json,
                    :model_family, :arch_class, :quant_recipe, :quant_tier_bits, :fit_regime_hint,
                    :timeout_rate, :suspected_loop_count, :failed_infra_count, :max_tool_retries, :memory_slices_json, :integrity_flags_json,
                    :warnings_json, :dossier_sha256, :samples_json
                )
                ON CONFLICT(run_id) DO UPDATE SET
                    run_dir=excluded.run_dir,
                    recorded_at=excluded.recorded_at,
                    hardware_signature=excluded.hardware_signature,
                    mode=excluded.mode,
                    settings_hash=excluded.settings_hash,
                    settings_json=excluded.settings_json,
                    verdict=excluded.verdict,
                    promotion_eligible=excluded.promotion_eligible,
                    first_pass_accuracy=excluded.first_pass_accuracy,
                    recovered_accuracy=excluded.recovered_accuracy,
                    avg_decode_tps=excluded.avg_decode_tps,
                    tps_cv_pct=excluded.tps_cv_pct,
                    cross_probe_tps_cv_pct=excluded.cross_probe_tps_cv_pct,
                    tps_basis=excluded.tps_basis,
                    tps_sla_enforced=excluded.tps_sla_enforced,
                    pack_ids_json=excluded.pack_ids_json,
                    pack_set_hash=excluded.pack_set_hash,
                    probe_count=excluded.probe_count,
                    cost_usd=excluded.cost_usd,
                    total_ms=excluded.total_ms,
                    prompt_tokens=excluded.prompt_tokens,
                    completion_tokens=excluded.completion_tokens,
                    thinking_tokens=excluded.thinking_tokens,
                    reasoning_content_chars=excluded.reasoning_content_chars,
                    thinking_tokens_basis=excluded.thinking_tokens_basis,
                    thinking_tokens_estimated=excluded.thinking_tokens_estimated,
                    schema_enforcement_mode=excluded.schema_enforcement_mode,
                    used_output_schema_count=excluded.used_output_schema_count,
                    eval_layer=excluded.eval_layer,
                    tool_surface=excluded.tool_surface,
                    tool_protocol=excluded.tool_protocol,
                    harness_id=excluded.harness_id,
                    harness_version=excluded.harness_version,
                    harness_config_sha256=excluded.harness_config_sha256,
                    isolation_mode=excluded.isolation_mode,
                    layer_preset=excluded.layer_preset,
                    config_profile_id=excluded.config_profile_id,
                    config_profile_sha256=excluded.config_profile_sha256,
                    harness_lift=excluded.harness_lift,
                    resolved_accuracy=excluded.resolved_accuracy,
                    nudge_lift=excluded.nudge_lift,
                    tool_loop_recovered_count=excluded.tool_loop_recovered_count,
                    tool_loop_lift=excluded.tool_loop_lift,
                    avg_turns_to_pass=excluded.avg_turns_to_pass,
                    mean_nudges=excluded.mean_nudges,
                    nudge_triggered_count=excluded.nudge_triggered_count,
                    nudge_recovered_count=excluded.nudge_recovered_count,
                    nudge_skipped_count=excluded.nudge_skipped_count,
                    nudge_tokens_total=excluded.nudge_tokens_total,
                    nudge_ms_total=excluded.nudge_ms_total,
                    nudge_cost_usd_total=excluded.nudge_cost_usd_total,
                    resolved_sla_eligible=excluded.resolved_sla_eligible,
                    recovery_active=excluded.recovery_active,
                    out_of_envelope=excluded.out_of_envelope,
                    setting_skew_json=excluded.setting_skew_json,
                    turn1_fingerprint=excluded.turn1_fingerprint,
                    failed_turn_timeout_count=excluded.failed_turn_timeout_count,
                    ttc_ms_mean=excluded.ttc_ms_mean,
                    ttc_ms_p50=excluded.ttc_ms_p50,
                    ttc_ms_p90=excluded.ttc_ms_p90,
                    tokens_per_solved_task=excluded.tokens_per_solved_task,
                    mean_tokens_all_tasks=excluded.mean_tokens_all_tasks,
                    nudge_tokens_per_recovered=excluded.nudge_tokens_per_recovered,
                    nudge_policy=excluded.nudge_policy,
                    nudge_retries_max=excluded.nudge_retries_max,
                    nudge_feedback_level=excluded.nudge_feedback_level,
                    nudge_feedback_schedule_json=excluded.nudge_feedback_schedule_json,
                    nudge_step_summary_json=excluded.nudge_step_summary_json,
                    pass_at_l0_count=excluded.pass_at_l0_count,
                    first_pass_accuracy_l0=excluded.first_pass_accuracy_l0,
                    nudge_flip_regression_count=excluded.nudge_flip_regression_count,
                    item_flip_regression_count=excluded.item_flip_regression_count,
                    disposition_counts_json=excluded.disposition_counts_json,
                    calibration_counts_json=excluded.calibration_counts_json,
                    assistance_level_counts_json=excluded.assistance_level_counts_json,
                    assisted_pass_counts_json=excluded.assisted_pass_counts_json,
                    item_disposition_counts_json=excluded.item_disposition_counts_json,
                    item_calibration_counts_json=excluded.item_calibration_counts_json,
                    model_family=excluded.model_family,
                    arch_class=excluded.arch_class,
                    quant_recipe=excluded.quant_recipe,
                    quant_tier_bits=excluded.quant_tier_bits,
                    fit_regime_hint=excluded.fit_regime_hint,
                    timeout_rate=excluded.timeout_rate,
                    suspected_loop_count=excluded.suspected_loop_count,
                    failed_infra_count=excluded.failed_infra_count,
                    max_tool_retries=excluded.max_tool_retries,
                    memory_slices_json=excluded.memory_slices_json,
                    integrity_flags_json=excluded.integrity_flags_json,
                    warnings_json=excluded.warnings_json,
                    dossier_sha256=excluded.dossier_sha256,
                    samples_json=excluded.samples_json
                """,
                row,
            )
        return row

    def rebuild_from_runs_dir(self, runs_dir: Path | str) -> int:
        """Clear and rebuild the entire SQLite index from immutable receipt directories."""
        root = Path(runs_dir)
        with self._connect() as con:
            con.execute("DELETE FROM indexed_runs")
        if not root.is_dir():
            return 0
        count = 0
        for verdict_file in sorted(root.rglob("postflight_verdict.json")):
            rd = verdict_file.parent
            if (rd / "preflight_dossier.json").is_file() and (rd / "campaign.json").is_file():
                self.index_run_dir(rd)
                count += 1
        return count

    def find_cached_run(
        self,
        model_id: str,
        runtime_id: str,
        hardware_signature: str,
        role_id: str,
        settings_hash: str,
        *,
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        tool_protocol: str | None = None,
        harness_id: str | None = None,
        harness_version: str | None = None,
        layer_preset: str | None = None,
        nudge_policy: str | None = None,
        nudge_retries_max: int | None = None,
        nudge_feedback_level: str | None = None,
        nudge_feedback_schedule: str | list[str] | tuple[str, ...] | None = None,
        pack_set_hash: str | None = None,
        config_profile_sha256: str | None = None,
    ) -> dict[str, Any] | None:
        clauses = [
            "model_id=?",
            "runtime_id=?",
            "hardware_signature=?",
            "role_id=?",
            "settings_hash=?",
            "verdict='VERIFIED'",
        ]
        params: list[Any] = [model_id, runtime_id, hardware_signature, role_id, settings_hash]
        for col, val in (
            ("eval_layer", eval_layer),
            ("tool_surface", tool_surface),
            ("tool_protocol", tool_protocol),
            ("harness_id", harness_id),
            ("harness_version", harness_version),
            ("layer_preset", layer_preset),
            ("nudge_policy", nudge_policy),
            ("nudge_feedback_level", nudge_feedback_level),
            ("pack_set_hash", pack_set_hash),
            ("config_profile_sha256", config_profile_sha256),
        ):
            if val is not None:
                clauses.append(f"{col}=?")
                params.append(str(val))
        if nudge_retries_max is not None:
            clauses.append("nudge_retries_max=?")
            params.append(int(nudge_retries_max))
        if nudge_feedback_schedule is not None:
            from osiris_bench.constants import normalize_nudge_feedback_schedule

            norm_sched = normalize_nudge_feedback_schedule(nudge_feedback_schedule)
            if norm_sched:
                clauses.append("nudge_feedback_schedule_json=?")
                params.append(json.dumps(norm_sched))
        with self._connect() as con:
            r = con.execute(
                f"""
                SELECT run_id, run_dir, recorded_at, verdict, first_pass_accuracy, avg_decode_tps
                FROM indexed_runs
                WHERE {' AND '.join(clauses)}
                ORDER BY recorded_at DESC
                LIMIT 1
                """,
                params,
            ).fetchone()
        return dict(r) if r else None

    def get_verified_working_config(
        self,
        model_id: str,
        runtime_id: str,
        hardware_signature: str,
    ) -> dict[str, Any] | None:
        with self._connect() as con:
            r = con.execute(
                """
                SELECT run_id, settings_json
                FROM indexed_runs
                WHERE model_id=? AND runtime_id=? AND hardware_signature=? AND verdict='VERIFIED'
                ORDER BY recorded_at DESC
                LIMIT 1
                """,
                (model_id, runtime_id, hardware_signature),
            ).fetchone()
        if not r:
            return None
        return {"run_id": r["run_id"], "settings": json.loads(r["settings_json"])}

    def list_runs(self, *, role_id: str | None = None, verdict: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if role_id:
            clauses.append("role_id = ?")
            params.append(role_id)
        if verdict:
            clauses.append("verdict = ?")
            params.append(verdict)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as con:
            rows = con.execute(
                f"SELECT * FROM indexed_runs {where} ORDER BY recorded_at DESC",
                params,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["settings"] = json.loads(item.pop("settings_json") or "{}")
            item["samples"] = json.loads(item.pop("samples_json") or "[]")
            item["pack_ids"] = json.loads(item.pop("pack_ids_json", "[]") or "[]")
            item["memory_slices"] = json.loads(item.pop("memory_slices_json", "[]") or "[]")
            item["integrity_flags"] = json.loads(item.pop("integrity_flags_json", "[]") or "[]")
            item["warnings"] = json.loads(item.pop("warnings_json", "[]") or "[]")
            item["setting_skew"] = json.loads(item.pop("setting_skew_json", "[]") or "[]")
            item["disposition_counts"] = json.loads(item.pop("disposition_counts_json", "{}") or "{}")
            item["calibration_counts"] = json.loads(item.pop("calibration_counts_json", "{}") or "{}")
            item["assistance_level_counts"] = json.loads(item.pop("assistance_level_counts_json", "{}") or "{}")
            item["assisted_pass_counts"] = json.loads(item.pop("assisted_pass_counts_json", "{}") or "{}")
            item["item_disposition_counts"] = json.loads(item.pop("item_disposition_counts_json", "{}") or "{}")
            item["item_calibration_counts"] = json.loads(item.pop("item_calibration_counts_json", "{}") or "{}")
            raw_sched = item.pop("nudge_feedback_schedule_json", None)
            item["nudge_feedback_schedule"] = json.loads(raw_sched) if raw_sched else None
            raw_steps = item.pop("nudge_step_summary_json", None)
            item["nudge_step_summary"] = json.loads(raw_steps) if raw_steps else None
            item["out_of_envelope"] = bool(item.get("out_of_envelope"))
            item["promotion_eligible"] = bool(item["promotion_eligible"])
            if item.get("recovery_active") is not None:
                item["recovery_active"] = bool(item["recovery_active"])
            if item.get("resolved_sla_eligible") is not None:
                item["resolved_sla_eligible"] = bool(item["resolved_sla_eligible"])
            if item.get("tps_sla_enforced") is not None:
                item["tps_sla_enforced"] = bool(item["tps_sla_enforced"])
            out.append(item)
        return out

    def match_role(
        self,
        role_id: str,
        *,
        hardware_signature: str | None = None,
        include_observed: bool = False,
        eval_layer: str | None = "bare_model",
        allow_legacy_unspecified: bool = False,
    ) -> dict[str, Any]:
        """Return highest-ranked matching run for a role with fail-closed layer isolation.

        By default, restricts strictly to VERIFIED promotion-eligible bare_model runs.
        Pass eval_layer='hooked_runtime' / 'agent_harness' / 'simple_tools' to query
        non-bare qualifications explicitly, or allow_legacy_unspecified=True for pre-v0.4 bundles.
        When include_observed=True, also includes OBSERVED_UNVERIFIED_RUNTIME
        (remote/CLI) runs for exploration without marking them promotion-eligible.
        """
        clauses = ["role_id = ?"]
        params: list[Any] = [role_id]
        if include_observed:
            clauses.extend(
                [
                    "verdict IN ('VERIFIED', 'OBSERVED_UNVERIFIED_RUNTIME')",
                    "COALESCE(out_of_envelope, 0) = 0",
                    "COALESCE(setting_skew_json, '[]') = '[]'",
                    "COALESCE(failed_infra_count, 0) = 0",
                    "COALESCE(integrity_flags_json, '[]') = '[]'",
                    "COALESCE(nudge_retries_max, 0) = 0",
                ]
            )
        else:
            clauses.extend(["verdict = 'VERIFIED'", "promotion_eligible = 1"])
        if eval_layer and eval_layer != "any":
            layer_clean = str(eval_layer).strip().lower()
            if allow_legacy_unspecified and layer_clean == "bare_model":
                clauses.append("eval_layer IN ('bare_model', 'unspecified')")
            else:
                clauses.append("eval_layer = ?")
                params.append(layer_clean)
        if hardware_signature:
            clauses.append("hardware_signature = ?")
            params.append(hardware_signature)
        with self._connect() as con:
            rows = con.execute(
                f"""
                SELECT * FROM indexed_runs
                WHERE {' AND '.join(clauses)}
                ORDER BY
                    COALESCE(first_pass_accuracy, 0) DESC,
                    COALESCE(probe_count, 0) DESC,
                    COALESCE(avg_decode_tps, 0) DESC
                """,
                params,
            ).fetchall()
        matches = []
        for r in rows:
            d = dict(r)
            d["settings"] = json.loads(d.pop("settings_json") or "{}")
            d["pack_ids"] = json.loads(d.pop("pack_ids_json", "[]") or "[]")
            d["memory_slices"] = json.loads(d.pop("memory_slices_json", "[]") or "[]")
            d["integrity_flags"] = json.loads(d.pop("integrity_flags_json", "[]") or "[]")
            d["warnings"] = json.loads(d.pop("warnings_json", "[]") or "[]")
            d["setting_skew"] = json.loads(d.pop("setting_skew_json", "[]") or "[]")
            d["out_of_envelope"] = bool(d.get("out_of_envelope"))
            d.pop("samples_json", None)
            d["promotion_eligible"] = bool(d["promotion_eligible"])
            if d.get("recovery_active") is not None:
                d["recovery_active"] = bool(d["recovery_active"])
            if d.get("tps_sla_enforced") is not None:
                d["tps_sla_enforced"] = bool(d["tps_sla_enforced"])
            matches.append(d)
        if not matches:
            status = "NO_VERIFIED_MATCH"
        elif matches[0]["verdict"] == "VERIFIED":
            status = "MATCHED"
        else:
            status = "MATCHED_OBSERVED"
        result: dict[str, Any] = {
            "status": status,
            "role_id": role_id,
            "eval_layer": eval_layer or "any",
            "include_observed": include_observed,
            "best": matches[0] if matches else None,
            "matches": matches,
        }
        if include_observed:
            result["note"] = (
                "Includes OBSERVED_UNVERIFIED_RUNTIME runs; TPS values across different "
                "tps_basis values (reported vs duration_api_ms vs wall_clock_ms) are not apples-to-apples."
            )
        return result

    def compare_runs(
        self,
        *,
        pack_set_hash: str | None = None,
        include_failed: bool = True,
        allow_mixed_layers: bool = False,
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        nudge_policy: str | None = None,
        config_profile_id: str | None = None,
    ) -> dict[str, Any]:
        """Group indexed runs by (pack_set_hash, eval_layer, tool_surface, tool_protocol, harness_id, harness_version, nudge_policy, nudge_retries_max, config_profile_id) with 95% Wilson CIs."""
        runs = self.list_runs()
        groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        layer_filter = str(eval_layer).strip().lower() if eval_layer else None
        surface_filter = str(tool_surface).strip().lower() if tool_surface else None
        nudge_filter = str(nudge_policy).strip().lower() if nudge_policy else None
        profile_filter = str(config_profile_id).strip().lower() if config_profile_id else None
        for r in runs:
            if not include_failed and r["verdict"] == "FAILED":
                continue
            psh = r.get("pack_set_hash") or "unknown"
            if pack_set_hash and psh != pack_set_hash:
                continue
            el = str(r.get("eval_layer") or "unspecified").lower()
            ts = str(r.get("tool_surface") or "unspecified").lower()
            tp = str(r.get("tool_protocol") or "unspecified").lower()
            np_str = str(r.get("nudge_policy") or "none").lower()
            nr_max = int(r.get("nudge_retries_max") or 0)
            nf_lvl = str(r.get("nudge_feedback_level") or "none").lower()
            nf_sched = list(r.get("nudge_feedback_schedule") or [])
            nf_sched_key = ",".join(nf_sched).lower() if nf_sched else "none"
            cp_str = str(r.get("config_profile_id") or "unprofiled").lower()
            if layer_filter and el != layer_filter:
                continue
            if surface_filter and ts != surface_filter:
                continue
            if nudge_filter and np_str != nudge_filter:
                continue
            if profile_filter and cp_str != profile_filter:
                continue
            from osiris_bench.gates.postflight import is_excluded_outcome

            warm = [s for s in r.get("samples") or [] if s.get("phase") != "warmup"]
            eligible = [s for s in warm if not is_excluded_outcome(s)]
            passed = sum(1 for s in eligible if (s.get("scorer_receipt") or {}).get("first_pass_ok") is True)
            recovered = sum(
                1
                for s in eligible
                if (s.get("scorer_receipt") or {}).get("recovered_ok") is True
                or (s.get("scorer_receipt") or {}).get("first_pass_ok") is True
            )
            total = len(eligible)
            probe_count = int(r.get("probe_count") or 0)
            est_reps = round(total / probe_count, 2) if probe_count > 0 else 0.0
            ci = wilson_ci_95(passed, total)
            hid = str(r.get("harness_id") or "unspecified").lower()
            hver = str(r.get("harness_version") or "unversioned")
            entry = {
                "run_id": r["run_id"],
                "model_id": r["model_id"],
                "runtime_id": r["runtime_id"],
                "hardware_signature": r["hardware_signature"],
                "eval_layer": el,
                "tool_surface": ts,
                "tool_protocol": tp,
                "harness_id": hid,
                "harness_version": r.get("harness_version"),
                "harness_config_sha256": r.get("harness_config_sha256"),
                "layer_preset": r.get("layer_preset"),
                "config_profile_id": r.get("config_profile_id"),
                "config_profile_sha256": r.get("config_profile_sha256"),
                "verdict": r["verdict"],
                "pack_ids": r.get("pack_ids") or [],
                "passed": passed,
                "recovered": recovered,
                "measured": total,
                "probe_count": probe_count,
                "est_repetitions": est_reps,
                "pass_rate": round(passed / total, 4) if total else None,
                "recovered_rate": round(recovered / total, 4) if total else None,
                "resolved_accuracy": r.get("resolved_accuracy"),
                "nudge_lift": (
                    r.get("nudge_lift")
                    if r.get("nudge_lift") is not None
                    else (
                        round((r.get("nudge_recovered_count") or 0) / total, 4)
                        if (total and (np_str == "none" or r.get("nudge_recovered_count") is not None))
                        else (round((recovered - passed) / total, 4) if total else None)
                    )
                ),
                "tool_loop_recovered_count": r.get("tool_loop_recovered_count"),
                "tool_loop_lift": r.get("tool_loop_lift"),
                "avg_turns_to_pass": r.get("avg_turns_to_pass"),
                "mean_nudges": r.get("mean_nudges"),
                "nudge_triggered_count": r.get("nudge_triggered_count"),
                "nudge_recovered_count": r.get("nudge_recovered_count"),
                "nudge_skipped_count": r.get("nudge_skipped_count"),
                "nudge_tokens_total": r.get("nudge_tokens_total"),
                "nudge_ms_total": r.get("nudge_ms_total"),
                "nudge_cost_usd_total": r.get("nudge_cost_usd_total"),
                "resolved_sla_eligible": r.get("resolved_sla_eligible"),
                "ttc_ms_mean": r.get("ttc_ms_mean"),
                "ttc_ms_p50": r.get("ttc_ms_p50"),
                "ttc_ms_p90": r.get("ttc_ms_p90"),
                "tokens_per_solved_task": r.get("tokens_per_solved_task"),
                "mean_tokens_all_tasks": r.get("mean_tokens_all_tasks"),
                "nudge_tokens_per_recovered": r.get("nudge_tokens_per_recovered"),
                "nudge_policy": np_str,
                "nudge_retries_max": nr_max,
                "nudge_feedback_level": r.get("nudge_feedback_level"),
                "nudge_feedback_schedule": nf_sched or None,
                "nudge_step_summary": r.get("nudge_step_summary"),
                "harness_lift": round((recovered - passed) / total, 4) if total else None,
                "wilson_ci_95": list(ci) if ci else None,
                "total_ms": r.get("total_ms"),
                "avg_decode_tps": r.get("avg_decode_tps"),
                "tps_basis": r.get("tps_basis"),
                "thinking_tokens": r.get("thinking_tokens"),
                "reasoning_content_chars": r.get("reasoning_content_chars"),
                "thinking_tokens_basis": r.get("thinking_tokens_basis"),
                "thinking_tokens_estimated": r.get("thinking_tokens_estimated"),
                "completion_tokens": r.get("completion_tokens"),
                "cost_usd": r.get("cost_usd"),
                "schema_enforcement_mode": r.get("schema_enforcement_mode"),
                "used_output_schema_count": r.get("used_output_schema_count"),
            }
            group_key = (
                (psh,)
                if allow_mixed_layers
                else (psh, el, ts, tp, hid, hver, np_str, str(nr_max), nf_lvl, nf_sched_key, cp_str)
            )
            groups.setdefault(group_key, []).append(entry)

        out_groups: list[dict[str, Any]] = []
        for gkey, entries in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            entries.sort(
                key=lambda e: (
                    -(e["pass_rate"] if e["pass_rate"] is not None else -1.0),
                    (e["total_ms"] if e["total_ms"] is not None else float("inf")),
                )
            )
            distinct_strata = sorted(
                {
                    (
                        e["eval_layer"],
                        e["tool_surface"],
                        e["tool_protocol"],
                        e["harness_id"],
                        str(e.get("harness_version") or "unversioned"),
                        str(e.get("nudge_policy") or "none"),
                        str(e.get("nudge_retries_max") or 0),
                        str(e.get("nudge_feedback_level") or "none").lower(),
                        ",".join(e.get("nudge_feedback_schedule") or []).lower() or "none",
                    )
                    for e in entries
                }
            )
            distinct_nudge = sorted({(str(e.get("nudge_policy") or "none"), int(e.get("nudge_retries_max") or 0)) for e in entries})
            advisories: list[str] = []
            if allow_mixed_layers and len(distinct_strata) > 1:
                advisories.append(
                    f"confounded_layers_warning: mixing {len(distinct_strata)} distinct (eval_layer, tool_surface, tool_protocol, harness_version, nudge_policy, nudge_retries_max) strata"
                )
            if allow_mixed_layers and len(distinct_nudge) > 1:
                advisories.append(
                    f"confounded_nudge_policy_warning: mixing {len(distinct_nudge)} nudge policies ({distinct_nudge})"
                )
            # Flag overlapping 95% Wilson CIs when repetitions < 3.
            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    a, b = entries[i], entries[j]
                    ci_a, ci_b = a.get("wilson_ci_95"), b.get("wilson_ci_95")
                    if ci_a and ci_b and max(ci_a[0], ci_b[0]) <= min(ci_a[1], ci_b[1]):
                        if (a["est_repetitions"] < 3) or (b["est_repetitions"] < 3):
                            advisories.append(
                                f"low_repeat_power: {a['run_id']} vs {b['run_id']} have overlapping 95% Wilson CIs with <3 repetitions"
                            )
                            break
                if any(ad.startswith("low_repeat_power") for ad in advisories):
                    break
            group_obj: dict[str, Any] = {
                "pack_set_hash": gkey[0],
                "eval_layer": gkey[1] if len(gkey) > 1 else "mixed",
                "tool_surface": gkey[2] if len(gkey) > 2 else "mixed",
                "tool_protocol": gkey[3] if len(gkey) > 3 else "mixed",
                "harness_id": gkey[4] if len(gkey) > 4 else "mixed",
                "harness_version": gkey[5] if len(gkey) > 5 else "mixed",
                "nudge_policy": gkey[6] if len(gkey) > 6 else "mixed",
                "nudge_retries_max": int(gkey[7]) if len(gkey) > 7 else None,
                "nudge_feedback_level": gkey[8] if len(gkey) > 8 else "mixed",
                "nudge_feedback_schedule": gkey[9] if len(gkey) > 9 else "mixed",
                "config_profile_id": gkey[10] if len(gkey) > 10 else "mixed",
                "pack_ids": entries[0]["pack_ids"] if entries else [],
                "probe_count": entries[0]["probe_count"] if entries else 0,
                "runs": entries,
            }
            if advisories:
                group_obj["advisories"] = advisories
            if allow_mixed_layers and len(distinct_strata) > 1:
                group_obj["confounded_layers_warning"] = True
            out_groups.append(group_obj)
        return {
            "group_count": len(out_groups),
            "allow_mixed_layers": bool(allow_mixed_layers),
            "groups": out_groups,
        }
