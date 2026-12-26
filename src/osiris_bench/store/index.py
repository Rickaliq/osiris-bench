"""Single rebuildable SQLite index over immutable Osiris Bench receipt bundles."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from osiris_bench.constants import utc_now

DEFAULT_INDEX_DB = Path("osiris.sqlite3")


class IndexStore:
    """Indexes receipt bundles for fast cache reuse, working configs, role matching, and reporting."""

    def __init__(self, db_path: Path | str = DEFAULT_INDEX_DB) -> None:
        self.db_path = Path(db_path)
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
                    avg_decode_tps REAL,
                    tps_cv_pct REAL,
                    dossier_sha256 TEXT NOT NULL,
                    samples_json TEXT NOT NULL DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS idx_runs_lookup
                    ON indexed_runs (model_id, runtime_id, hardware_signature, role_id, settings_hash);
                CREATE INDEX IF NOT EXISTS idx_runs_role_verdict
                    ON indexed_runs (role_id, verdict, promotion_eligible);
                """
            )

    def index_run_dir(self, run_dir: Path | str) -> dict[str, Any]:
        """Read a receipt bundle directory and upsert it into osiris.sqlite3."""
        rd = Path(run_dir)
        dossier = json.loads((rd / "preflight_dossier.json").read_text(encoding="utf-8"))
        campaign = json.loads((rd / "campaign.json").read_text(encoding="utf-8"))
        verdict = json.loads((rd / "postflight_verdict.json").read_text(encoding="utf-8"))

        target = dossier.get("target") or {}
        stab = (verdict.get("checks") or {}).get("repetition_stability") or {}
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
            "avg_decode_tps": stab.get("avg_decode_tps"),
            "tps_cv_pct": stab.get("tps_cv_pct"),
            "dossier_sha256": str(dossier.get("dossier_sha256") or ""),
            "samples_json": json.dumps(campaign.get("samples") or []),
        }
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO indexed_runs (
                    run_id, run_dir, recorded_at, model_id, runtime_id, hardware_signature,
                    role_id, mode, settings_hash, settings_json, verdict, promotion_eligible,
                    first_pass_accuracy, avg_decode_tps, tps_cv_pct, dossier_sha256, samples_json
                ) VALUES (
                    :run_id, :run_dir, :recorded_at, :model_id, :runtime_id, :hardware_signature,
                    :role_id, :mode, :settings_hash, :settings_json, :verdict, :promotion_eligible,
                    :first_pass_accuracy, :avg_decode_tps, :tps_cv_pct, :dossier_sha256, :samples_json
                )
                ON CONFLICT(run_id) DO UPDATE SET
                    run_dir=excluded.run_dir,
                    recorded_at=excluded.recorded_at,
                    verdict=excluded.verdict,
                    promotion_eligible=excluded.promotion_eligible,
                    first_pass_accuracy=excluded.first_pass_accuracy,
                    avg_decode_tps=excluded.avg_decode_tps,
                    tps_cv_pct=excluded.tps_cv_pct,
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
            item["promotion_eligible"] = bool(item["promotion_eligible"])
            out.append(item)
        return out

    def match_role(self, role_id: str, *, hardware_signature: str | None = None) -> dict[str, Any]:
        """Return highest-ranked VERIFIED promotion-eligible run for a role."""
        clauses = ["role_id = ?", "verdict = 'VERIFIED'", "promotion_eligible = 1"]
        params: list[Any] = [role_id]
        if hardware_signature:
            clauses.append("hardware_signature = ?")
            params.append(hardware_signature)
        with self._connect() as con:
            rows = con.execute(
                f"""
                SELECT * FROM indexed_runs
                WHERE {' AND '.join(clauses)}
                ORDER BY COALESCE(first_pass_accuracy, 0) DESC, COALESCE(avg_decode_tps, 0) DESC
                """,
                params,
            ).fetchall()
        matches = []
        for r in rows:
            d = dict(r)
            d["settings"] = json.loads(d.pop("settings_json") or "{}")
            d.pop("samples_json", None)
            d["promotion_eligible"] = bool(d["promotion_eligible"])
            matches.append(d)
        return {
            "status": "MATCHED" if matches else "NO_VERIFIED_MATCH",
            "role_id": role_id,
            "best": matches[0] if matches else None,
            "matches": matches,
        }
