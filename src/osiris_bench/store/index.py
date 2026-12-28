"""Single rebuildable SQLite index over immutable Osiris Bench receipt bundles."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from osiris_bench.constants import utc_now
from osiris_bench.scoring.calibration import compute_pack_set_hash, wilson_ci_95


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
                    schema_enforcement_mode TEXT,
                    used_output_schema_count INTEGER,
                    eval_layer TEXT NOT NULL DEFAULT 'unspecified',
                    tool_surface TEXT NOT NULL DEFAULT 'unspecified',
                    tool_protocol TEXT NOT NULL DEFAULT 'unspecified',
                    harness_id TEXT NOT NULL DEFAULT 'unspecified',
                    harness_version TEXT,
                    isolation_mode TEXT,
                    layer_preset TEXT,
                    harness_lift REAL,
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
                "schema_enforcement_mode": "TEXT",
                "used_output_schema_count": "INTEGER",
                "eval_layer": "TEXT NOT NULL DEFAULT 'unspecified'",
                "tool_surface": "TEXT NOT NULL DEFAULT 'unspecified'",
                "tool_protocol": "TEXT NOT NULL DEFAULT 'unspecified'",
                "harness_id": "TEXT NOT NULL DEFAULT 'unspecified'",
                "harness_version": "TEXT",
                "isolation_mode": "TEXT",
                "layer_preset": "TEXT",
                "harness_lift": "REAL",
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
            target.get("eval_context")
            if isinstance(target.get("eval_context"), dict)
            else (campaign.get("eval_context") if isinstance(campaign.get("eval_context"), dict) else {})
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
        harness_version = eval_ctx.get("harness_version") or harness_meta.get("cli_version")
        isolation_mode = eval_ctx.get("isolation_mode") or harness_meta.get("isolation_mode")
        layer_preset = eval_ctx.get("layer_preset") or runtime_obs_sum.get("layer_preset")
        fpa_val = verdict.get("first_pass_accuracy")
        rca_val = verdict.get("recovered_accuracy")
        harness_lift = verdict.get("harness_lift")
        if harness_lift is None and isinstance(fpa_val, (int, float)) and isinstance(rca_val, (int, float)):
            harness_lift = round(float(rca_val) - float(fpa_val), 4)
        stab = (verdict.get("checks") or {}).get("repetition_stability") or {}
        samples = campaign.get("samples") or []
        warm_samples = [s for s in samples if s.get("phase") != "warmup"]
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
        schema_modes: set[str] = set()
        used_schema_count = 0
        saw_schema_flag = False
        for s in warm_samples:
            md = s.get("metadata") or {}
            for tk in ("thinking_tokens", "reasoning_output_tokens", "reasoning_tokens"):
                tv = md.get(tk)
                if isinstance(tv, (int, float)):
                    think_vals.append(int(tv))
                    break
            sm = md.get("schema_enforcement_mode")
            if sm:
                schema_modes.add(str(sm))
            if isinstance(md.get("used_output_schema"), bool):
                saw_schema_flag = True
                if md["used_output_schema"]:
                    used_schema_count += 1
        thinking_tokens = sum(think_vals) if think_vals else None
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

        row = {
            "run_id": str(campaign.get("run_id") or rd.name),
            "run_dir": str(rd.resolve()),
            "recorded_at": str(verdict.get("generated_at") or utc_now()),
            "model_id": str(target.get("model_id") or ""),
            "runtime_id": str(target.get("runtime_id") or ""),
            "hardware_signature": str(target.get("hardware_signature") or ""),
            "role_id": str(campaign.get("role_id") or (dossier.get("role_spec") or {}).get("role_id") or ""),
            "mode": str(dossier.get("mode") or "remote"),
            "settings_hash": str(target.get("settings_hash") or ""),
            "settings_json": json.dumps(target.get("settings") or {}, sort_keys=True),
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
            "schema_enforcement_mode": schema_enforcement_mode,
            "used_output_schema_count": used_output_schema_count,
            "eval_layer": eval_layer,
            "tool_surface": tool_surface,
            "tool_protocol": tool_protocol,
            "harness_id": harness_id,
            "harness_version": str(harness_version) if harness_version is not None else None,
            "isolation_mode": str(isolation_mode) if isolation_mode is not None else None,
            "layer_preset": str(layer_preset) if layer_preset is not None else None,
            "harness_lift": float(harness_lift) if isinstance(harness_lift, (int, float)) else None,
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
                    completion_tokens, thinking_tokens, schema_enforcement_mode,
                    used_output_schema_count, eval_layer, tool_surface, tool_protocol,
                    harness_id, harness_version, isolation_mode, layer_preset, harness_lift,
                    warnings_json, dossier_sha256, samples_json
                ) VALUES (
                    :run_id, :run_dir, :recorded_at, :model_id, :runtime_id, :hardware_signature,
                    :role_id, :mode, :settings_hash, :settings_json, :verdict, :promotion_eligible,
                    :first_pass_accuracy, :recovered_accuracy, :avg_decode_tps, :tps_cv_pct,
                    :cross_probe_tps_cv_pct, :tps_basis, :tps_sla_enforced, :pack_ids_json,
                    :pack_set_hash, :probe_count, :cost_usd, :total_ms, :prompt_tokens,
                    :completion_tokens, :thinking_tokens, :schema_enforcement_mode,
                    :used_output_schema_count, :eval_layer, :tool_surface, :tool_protocol,
                    :harness_id, :harness_version, :isolation_mode, :layer_preset, :harness_lift,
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
                    schema_enforcement_mode=excluded.schema_enforcement_mode,
                    used_output_schema_count=excluded.used_output_schema_count,
                    eval_layer=excluded.eval_layer,
                    tool_surface=excluded.tool_surface,
                    tool_protocol=excluded.tool_protocol,
                    harness_id=excluded.harness_id,
                    harness_version=excluded.harness_version,
                    isolation_mode=excluded.isolation_mode,
                    layer_preset=excluded.layer_preset,
                    harness_lift=excluded.harness_lift,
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
    ) -> dict[str, Any] | None:
        with self._connect() as con:
            r = con.execute(
                """
                SELECT run_id, run_dir, recorded_at, verdict, first_pass_accuracy, avg_decode_tps
                FROM indexed_runs
                WHERE model_id=? AND runtime_id=? AND hardware_signature=?
                  AND role_id=? AND settings_hash=? AND verdict='VERIFIED'
                ORDER BY recorded_at DESC
                LIMIT 1
                """,
                (model_id, runtime_id, hardware_signature, role_id, settings_hash),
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
            item["warnings"] = json.loads(item.pop("warnings_json", "[]") or "[]")
            item["promotion_eligible"] = bool(item["promotion_eligible"])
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
            clauses.append("verdict IN ('VERIFIED', 'OBSERVED_UNVERIFIED_RUNTIME')")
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
            d["warnings"] = json.loads(d.pop("warnings_json", "[]") or "[]")
            d.pop("samples_json", None)
            d["promotion_eligible"] = bool(d["promotion_eligible"])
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
    ) -> dict[str, Any]:
        """Group indexed runs by (pack_set_hash, eval_layer, tool_surface, tool_protocol) with 95% Wilson CIs."""
        runs = self.list_runs()
        groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        layer_filter = str(eval_layer).strip().lower() if eval_layer else None
        surface_filter = str(tool_surface).strip().lower() if tool_surface else None
        for r in runs:
            if not include_failed and r["verdict"] == "FAILED":
                continue
            psh = r.get("pack_set_hash") or "unknown"
            if pack_set_hash and psh != pack_set_hash:
                continue
            el = str(r.get("eval_layer") or "unspecified").lower()
            ts = str(r.get("tool_surface") or "unspecified").lower()
            tp = str(r.get("tool_protocol") or "unspecified").lower()
            if layer_filter and el != layer_filter:
                continue
            if surface_filter and ts != surface_filter:
                continue
            warm = [s for s in r.get("samples") or [] if s.get("phase") != "warmup"]
            passed = sum(1 for s in warm if (s.get("scorer_receipt") or {}).get("first_pass_ok") is True)
            recovered = sum(
                1
                for s in warm
                if (s.get("scorer_receipt") or {}).get("recovered_ok") is True
                or (s.get("scorer_receipt") or {}).get("first_pass_ok") is True
            )
            total = len(warm)
            probe_count = int(r.get("probe_count") or 0)
            est_reps = round(total / probe_count, 2) if probe_count > 0 else 0.0
            ci = wilson_ci_95(passed, total)
            entry = {
                "run_id": r["run_id"],
                "model_id": r["model_id"],
                "runtime_id": r["runtime_id"],
                "hardware_signature": r["hardware_signature"],
                "eval_layer": el,
                "tool_surface": ts,
                "tool_protocol": tp,
                "harness_id": str(r.get("harness_id") or "unspecified").lower(),
                "layer_preset": r.get("layer_preset"),
                "verdict": r["verdict"],
                "pack_ids": r.get("pack_ids") or [],
                "passed": passed,
                "recovered": recovered,
                "measured": total,
                "probe_count": probe_count,
                "est_repetitions": est_reps,
                "pass_rate": round(passed / total, 4) if total else None,
                "recovered_rate": round(recovered / total, 4) if total else None,
                "harness_lift": round((recovered - passed) / total, 4) if total else None,
                "wilson_ci_95": list(ci) if ci else None,
                "total_ms": r.get("total_ms"),
                "avg_decode_tps": r.get("avg_decode_tps"),
                "tps_basis": r.get("tps_basis"),
                "thinking_tokens": r.get("thinking_tokens"),
                "completion_tokens": r.get("completion_tokens"),
                "cost_usd": r.get("cost_usd"),
                "schema_enforcement_mode": r.get("schema_enforcement_mode"),
                "used_output_schema_count": r.get("used_output_schema_count"),
            }
            group_key = (psh,) if allow_mixed_layers else (psh, el, ts, tp)
            groups.setdefault(group_key, []).append(entry)

        out_groups: list[dict[str, Any]] = []
        for gkey, entries in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            entries.sort(
                key=lambda e: (
                    -(e["pass_rate"] if e["pass_rate"] is not None else -1.0),
                    (e["total_ms"] if e["total_ms"] is not None else float("inf")),
                )
            )
            distinct_strata = sorted({(e["eval_layer"], e["tool_surface"], e["tool_protocol"]) for e in entries})
            advisories: list[str] = []
            if allow_mixed_layers and len(distinct_strata) > 1:
                advisories.append(
                    f"confounded_layers_warning: mixing {len(distinct_strata)} distinct (eval_layer, tool_surface, tool_protocol) strata"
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
