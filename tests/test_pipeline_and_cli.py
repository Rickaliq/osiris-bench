"""End-to-end offline tests for gates, receipts, SQLite index, pipeline, explorer, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.adapters.base import InferenceResult
from osiris_bench.cli import main as cli_main
from osiris_bench.explorer.builder import render_explorer_html
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.receipts.verify import verify_receipt_bundle
from osiris_bench.store.index import IndexStore


class FakeRuntimeAdapter:
    def __init__(self, *, props: dict[str, Any] | None = None, fail_grade: bool = False) -> None:
        self._props = props
        self._fail_grade = fail_grade

    def observe_runtime_config(self) -> dict[str, Any]:
        return {"server_props": self._props} if self._props is not None else {}

    def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
        if self._fail_grade:
            return InferenceResult(content="wrong", finish_reason="stop", completion_tokens=5, decode_tps=50.0)
        if payload.get("tools"):
            return InferenceResult(
                tool_calls=[
                    {
                        "function": {
                            "name": "run_benchmark_dry_run",
                            "arguments": json.dumps({"model_id": "demo-8b-q4", "role": "coding_worker"}),
                        }
                    }
                ],
                finish_reason="tool_calls",
                completion_tokens=20,
                decode_tps=45.0,
            )
        prompt = " ".join(str(m.get("content") or "") for m in payload.get("messages") or [])
        if "tier" in prompt:
            return InferenceResult(
                content='{"tier":"fast","reason":"short summary task"}',
                finish_reason="stop",
                completion_tokens=16,
                decode_tps=48.0,
            )
        return InferenceResult(
            content='{"root_cause":"division by zero","failing_files":["metrics.py"],"recommended_action":"guard total_seconds <= 0"}',
            finish_reason="stop",
            completion_tokens=24,
            decode_tps=42.0,
        )


def test_strict_verified_pipeline_receipts_and_explorer(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "osiris.sqlite3"
    pipe = OsirisPipeline(runs_dir=runs_dir, index_db_path=db_path)
    hw = {"hardware_signature": "mock-gpu-16gb", "primary_vram_gib": 16.0}
    props = {
        "n_ctx": 32768,
        "cache_type_k": "q8_0",
        "cache_type_v": "q4_0",
        "flash_attn": True,
        "n_batch": 512,
        "n_ubatch": 256,
        "n_gpu_layers": 99,
    }
    res = pipe.run(
        model_id="qwen3-8b-Q4_K_M",
        runtime_id="llama_server",
        role_id="router_triage",
        mode="strict",
        hardware=hw,
        adapter=FakeRuntimeAdapter(props=props),
        run_id="run-verified-1",
    )
    assert res["ok"] is True
    assert res["verdict"]["verdict"] == "VERIFIED"
    assert res["verdict"]["promotion_eligible"] is True

    # Offline receipt verification passes
    v = verify_receipt_bundle(runs_dir / "run-verified-1")
    assert v["ok"] is True
    assert v["verdict"] == "VERIFIED"

    # Rebuildable SQLite index round-trips cleanly
    store = IndexStore(db_path)
    assert store.rebuild_from_runs_dir(runs_dir) == 1
    match = store.match_role("router_triage", hardware_signature="mock-gpu-16gb")
    assert match["status"] == "MATCHED"
    assert match["best"]["run_id"] == "run-verified-1"

    # Explorer renders standalone HTML
    html_path = render_explorer_html(index_db_path=db_path, output_path=tmp_path / "report.html")
    html = html_path.read_text(encoding="utf-8")
    assert "Osiris Bench Explorer" in html
    assert "qwen3-8b-Q4_K_M" in html


def test_remote_mode_is_honestly_unverified(tmp_path: Path) -> None:
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    res = pipe.run(
        model_id="demo-model",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="remote",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=FakeRuntimeAdapter(props=None),
        run_id="run-remote-1",
    )
    assert res["ok"] is True
    assert res["verdict"]["verdict"] == "OBSERVED_UNVERIFIED_RUNTIME"
    assert res["verdict"]["promotion_eligible"] is False


def test_strict_mode_blocks_openai_compat_without_conformance(tmp_path: Path) -> None:
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    res = pipe.run(
        model_id="demo-model",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="strict",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=FakeRuntimeAdapter(props=None),
    )
    assert res["ok"] is False
    assert res["stage"] == "preflight"
    assert any(b["code"] == "strict_requires_conformance_runtime" for b in res["dossier"]["blockers"])


def test_cli_init_and_list_registry(tmp_path: Path) -> None:
    cfg_path = tmp_path / "osiris.yaml"
    assert cli_main(["init", "--output", str(cfg_path)]) == 0
    assert cfg_path.is_file()
    assert cli_main(["list-registry"]) == 0
