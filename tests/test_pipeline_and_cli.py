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


def test_cli_init_and_list_registry(tmp_path: Path, capsys: Any) -> None:
    cfg_path = tmp_path / "osiris.yaml"
    assert cli_main(["init", "--output", str(cfg_path)]) == 0
    assert cfg_path.is_file()
    capsys.readouterr()
    assert cli_main(["list-registry"]) == 0
    reg = json.loads(capsys.readouterr().out)
    assert "router_triage" in reg["role_details"]
    assert reg["role_details"]["router_triage"]["label"]
    core = next(p for p in reg["probe_packs"] if p["pack_id"] == "core_json_v1")
    assert core["graders"] == ["json_schema"]
    assert len(core["probes"]) == 2
    assert core["probes"][0]["description"]


def test_repeat_cv_vs_cross_probe_cv_and_observed_match_role(tmp_path: Path) -> None:
    from osiris_bench.gates.postflight import _check_repetition_stability

    role_spec = {"slas": {"min_decode_tps": 10.0, "max_tps_cv_pct": 25.0}}
    single_rep = [
        {"phase": "warm", "probe_id": "p1", "decode_tps": 10.0, "metadata": {}},
        {"phase": "warm", "probe_id": "p2", "decode_tps": 50.0, "metadata": {}},
    ]
    chk1 = _check_repetition_stability(role_spec, single_rep)
    assert chk1["tps_cv_pct"] is None
    assert chk1["cross_probe_tps_cv_pct"] is not None and chk1["cross_probe_tps_cv_pct"] > 50.0

    multi_rep = [
        {"phase": "warm", "probe_id": "p1", "decode_tps": 20.0, "metadata": {}},
        {"phase": "warm", "probe_id": "p1", "decode_tps": 20.0, "metadata": {}},
        {"phase": "warm", "probe_id": "p2", "decode_tps": 60.0, "metadata": {}},
        {"phase": "warm", "probe_id": "p2", "decode_tps": 60.0, "metadata": {}},
    ]
    chk2 = _check_repetition_stability(role_spec, multi_rep)
    assert chk2["tps_cv_pct"] == 0.0
    assert chk2["cross_probe_tps_cv_pct"] is not None and chk2["cross_probe_tps_cv_pct"] > 40.0

    runs_dir = tmp_path / "runs"
    db_path = tmp_path / "osiris.sqlite3"
    pipe = OsirisPipeline(runs_dir=runs_dir, index_db_path=db_path)
    pipe.run(
        model_id="remote-small",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=["core_json_v1"],
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=FakeRuntimeAdapter(props=None),
        run_id="run-obs-2probes",
    )
    pipe.run(
        model_id="remote-full",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="remote",
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=FakeRuntimeAdapter(props=None),
        run_id="run-obs-3probes",
    )
    store = IndexStore(db_path)
    strict = store.match_role("router_triage")
    assert strict["status"] == "NO_VERIFIED_MATCH"
    obs = store.match_role("router_triage", include_observed=True)
    assert obs["status"] == "MATCHED_OBSERVED"
    assert obs["best"]["run_id"] == "run-obs-3probes"
    assert obs["best"]["probe_count"] == 3
    assert obs["best"]["promotion_eligible"] is False
    assert obs["best"]["tps_cv_pct"] is None

    html = render_explorer_html(index_db_path=db_path, output_path=tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Verdict Semantics" in html
    assert "Roles &amp; Built-in Probe Packs Reference" in html
    assert "remote-full" in html


def test_preflight_dossier_persists_sanitized_resolved_config_and_verifies(tmp_path: Path) -> None:
    from osiris_bench.gates.preflight import PreflightRequest, run_preflight, sanitize_resolved_config
    from osiris_bench.receipts.bundle import write_receipt_bundle

    # Secret keys and transient objects must be stripped from persisted resolved_config.
    sanitized = sanitize_resolved_config(
        {
            "family_id": "demo_family",
            "is_moe": False,
            "params_b": 8.0,
            "settings": {"ctx_size": 8192, "api_key": "should-not-appear"},
            "provenance": {
                "ctx_size": {"value": 8192, "tier": 2, "source": "family_prior", "reason": "default"},
                "api_key": {"value": "sk-secret", "tier": 5, "source": "user_override", "reason": "override"},
                "access_token": {"value": "tok-secret", "tier": 5, "source": "user_override", "reason": "override"},
                "transient_obj": object(),
            },
            "advisories": [{"level": "warning", "code": "test_adv", "message": "ok", "password": "pw"}],
            "vram_fit": {"fits": True, "required_gib": 6.0},
        }
    )
    assert sanitized is not None
    assert "settings" not in sanitized
    assert "api_key" not in sanitized["provenance"]
    assert "access_token" not in sanitized["provenance"]
    assert "transient_obj" not in sanitized["provenance"]
    assert "password" not in sanitized["advisories"][0]
    assert sanitized["provenance"]["ctx_size"]["source"] == "family_prior"

    # End-to-end pipeline persists resolved_config inside hash-pinned preflight_dossier.json.
    runs_dir = tmp_path / "runs"
    pipe = OsirisPipeline(runs_dir=runs_dir, index_db_path=tmp_path / "osiris.sqlite3")
    res = pipe.run(
        model_id="demo-8b-Q4_K_M",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="remote",
        overrides={"api_key": "sk-never-persist"},
        hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        adapter=FakeRuntimeAdapter(props=None),
        run_id="run-provenance-1",
    )
    assert res["ok"] is True
    dossier_disk = json.loads((runs_dir / "run-provenance-1" / "preflight_dossier.json").read_text(encoding="utf-8"))
    assert "resolved_config" in dossier_disk
    assert "provenance" in dossier_disk["resolved_config"]
    assert "advisories" in dossier_disk["resolved_config"]
    assert "api_key" not in dossier_disk["resolved_config"]["provenance"]
    assert "sk-never-persist" not in json.dumps(dossier_disk["resolved_config"])
    assert verify_receipt_bundle(runs_dir / "run-provenance-1")["ok"] is True

    # Legacy dossier without resolved_config still verifies identically.
    legacy_dir = runs_dir / "run-legacy-no-resolved"
    legacy_dossier = run_preflight(
        PreflightRequest(
            model_id="legacy-model",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            hardware={"hardware_signature": "cpu-test", "primary_vram_gib": 0.0},
        )
    )
    assert "resolved_config" not in legacy_dossier
    write_receipt_bundle(
        run_dir=legacy_dir,
        run_id="run-legacy-no-resolved",
        dossier=legacy_dossier,
        probe_results=[],
        postflight_verdict={
            "schema_version": "osiris-postflight-verdict/v1",
            "generated_at": "2026-12-29T17:00:00Z",
            "dossier_sha256": legacy_dossier["dossier_sha256"],
            "target_key": legacy_dossier["target"]["target_key"],
            "mode": "remote",
            "verdict": "OBSERVED_UNVERIFIED_RUNTIME",
            "promotion_eligible": False,
            "repetitions": 0,
            "low_repeat_power": True,
            "checks": {
                "telemetry_integrity": {"status": "VERIFIED"},
                "applied_config_conformance": {"status": "APPLIED_UNVERIFIED"},
                "first_pass_grading": {"status": "VERIFIED"},
                "repetition_stability": {
                    "status": "VERIFIED",
                    "min_probe_repetitions": 0,
                    "max_probe_repetitions": 0,
                    "low_repeat_power": True,
                },
                "teardown_settle": {"status": "NOT_REPORTED"},
                "layer_isolation": {"status": "VERIFIED"},
            },
            "reasons": [],
        },
        runtime_obs={
            "source": "http_probe",
            "config_sha256": "abc123def456",
            "revision": "rev-1",
            "device": "cpu",
            "raw_logs": "x" * 10000,
            "server_props": {"huge": "blob"},
            "api_key": "sk-top-secret",
            "harness_meta": {
                "runtime_kind": "api",
                "adapter_id": "openai_compat",
                "authorization": "Bearer secret",
                "max_budget_usd": None,
            },
        },
    )
    assert verify_receipt_bundle(legacy_dir)["ok"] is True
    campaign = json.loads((legacy_dir / "campaign.json").read_text(encoding="utf-8"))
    ro = campaign["runtime_obs_summary"]
    assert ro["source"] == "http_probe"
    assert ro["config_sha256"] == "abc123def456"
    assert ro["revision"] == "rev-1"
    assert ro["device"] == "cpu"
    assert ro["harness_meta"]["runtime_kind"] == "api"
    assert ro["harness_meta"]["max_budget_usd"] is None
    assert "authorization" not in ro["harness_meta"]
    assert "raw_logs" not in ro
    assert "server_props" not in ro
    assert "api_key" not in ro
    assert "raw_logs" in ro["keys"]


def test_verify_receipt_bundle_backward_compat_on_existing_runs() -> None:
    runs_root = Path(__file__).resolve().parents[1] / "runs"
    if not runs_root.is_dir():
        return
    checked = 0
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir() or not (child / "preflight_dossier.json").is_file():
            continue
        res = verify_receipt_bundle(child)
        assert res["ok"] is True, f"Legacy run failed verification: {child.name}: {res.get('errors')}"
        checked += 1
    assert checked >= 1


def test_detect_live_managed_fit_preflight_rule() -> None:
    from osiris_bench.gates.preflight import PreflightRequest, detect_live_managed_fit, run_preflight

    assert detect_live_managed_fit({"source": "live", "server_props": {"source": "live"}, "argv": ["srv", "--fit", "on"]}) is True
    assert detect_live_managed_fit({"source": "live", "server_props": {"source": "live"}, "cli_args": "--fit=auto"}) is True
    assert detect_live_managed_fit({"source": "synthetic", "server_props": {"source": "synthetic"}, "argv": ["srv", "--fit", "on"]}) is False
    assert detect_live_managed_fit({"source": "live", "server_props": {"source": "live"}, "argv": ["srv", "--fit", "off"]}) is False
    assert detect_live_managed_fit({"server_props": {}, "argv": ["srv", "--fit", "on"]}) is False

    base_kwargs = dict(
        model_id="demo-35b-Q4_K_XL",
        runtime_id="llama_server",
        role_id="coding_worker",
        mode="strict",
        settings={
            "ctx_size": 32768,
            "batch_size": 512,
            "ubatch_size": 512,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": True,
            "parallel": 1,
        },
        vram_fit={"fits": False, "required_gib": 24.0, "usable_vram_gib": 15.0},
        hardware={"hardware_signature": "gpu-test", "primary_vram_gib": 16.0},
    )
    blocked = run_preflight(PreflightRequest(**base_kwargs, runtime_managed_fit=False))
    assert blocked["status"] == "BLOCK"
    assert any(b["code"] == "insufficient_vram" for b in blocked["blockers"])

    allowed = run_preflight(PreflightRequest(**base_kwargs, runtime_managed_fit=True))
    assert allowed["status"] == "PASS"
    assert allowed["axes"]["hardware_fit"]["runtime_managed_fit"] is True
    assert any(w["code"] == "heuristic_vram_bypassed_live_managed_fit" for w in allowed["warnings"])


def test_lazy_load_runtime_adopts_runtime_declared_without_clobbering_overrides(tmp_path: Path) -> None:
    class LazyRuntimeAdapter(FakeRuntimeAdapter):
        supports_applied_config_probe = True

        def __init__(self, post_obs: dict[str, Any]) -> None:
            super().__init__(props=None)
            self._loaded = False
            self._post_obs = post_obs

        def observe_runtime_config(self) -> dict[str, Any]:
            if not self._loaded:
                return {"state": "stopped", "props": None, "slots": None, "argv": None}
            return dict(self._post_obs)

        def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
            self._loaded = True
            return super().execute_request(payload, timeout_s=timeout_s)

    post_obs = {
        "source": "live",
        "config_sha256": "deadbeefcafe",
        "argv": [
            "llama-server",
            "--ctx-size", "32768",
            "--batch-size", "512",
            "--ubatch-size", "512",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--flash-attn", "on",
            "--parallel", "1",
        ],
        "server_props": {
            "source": "live",
            "n_ctx": 32768,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": True,
            "n_batch": 512,
            "n_ubatch": 512,
            "n_gpu_layers": 99,
        },
        "server_slots": [{"id": 0, "n_ctx": 32768}],
    }
    hw = {"hardware_signature": "mock-gpu-16gb", "primary_vram_gib": 16.0}

    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    res_auto = pipe.run(
        model_id="qwen3-8b-Q4_K_M",
        runtime_id="llama_server",
        role_id="router_triage",
        mode="remote",
        hardware=hw,
        adapter=LazyRuntimeAdapter(post_obs),
        run_id="run-lazy-auto",
    )
    assert res_auto["ok"] is True
    assert res_auto["verdict"]["verdict"] == "VERIFIED"
    assert res_auto["verdict"]["checks"]["applied_config_conformance"]["status"] == "VERIFIED"
    assert res_auto["resolved_config"]["settings"]["cache_type_v"] == "q8_0"
    assert res_auto["resolved_config"]["settings"]["ubatch_size"] == 512
    assert res_auto["resolved_config"]["provenance"]["cache_type_v"]["source"] == "runtime_declared"
    assert verify_receipt_bundle(tmp_path / "runs" / "run-lazy-auto")["ok"] is True

    # Explicit user overrides must still fail closed when the runtime applies something else.
    res_override = pipe.run(
        model_id="qwen3-8b-Q4_K_M",
        runtime_id="llama_server",
        role_id="router_triage",
        mode="remote",
        hardware=hw,
        overrides={"cache_type_v": "q4_0"},
        adapter=LazyRuntimeAdapter(post_obs),
        run_id="run-lazy-override-fail",
    )
    assert res_override["ok"] is False
    conf = res_override["verdict"]["checks"]["applied_config_conformance"]
    assert conf["status"] == "FAILED"
    assert any("cache_type_v" in m for m in conf["mismatches"])


def test_lazy_load_reconciles_rocm_hardware_signature_and_q8_defaults(tmp_path: Path) -> None:
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    dual_hw = {
        "hardware_signature": "nvidia-gtx-1070-8gb-cuda+amd-0x73bf-16gb",
        "primary_vram_gib": 16.0,
        "gpus": [
            {"id": "nvidia-gtx-1070-8gb-cuda", "vendor": "nvidia", "vram_total_gib": 8.0},
            {"id": "amd-0x73bf-16gb", "vendor": "amd", "vram_total_gib": 16.0},
        ],
    }

    class RocmLazyAdapter(FakeRuntimeAdapter):
        supports_applied_config_probe = True

        def __init__(self) -> None:
            super().__init__(props=None)
            self._loaded = False

        def observe_runtime_config(self) -> dict[str, Any]:
            if not self._loaded:
                return {"state": "stopped", "props": None, "slots": None, "argv": None}
            return {
                "source": "live",
                "device": "ROCm0",
                "server_props": {
                    "n_ctx": 32768,
                    "n_batch": 512,
                    "n_ubatch": 512,
                    "cache_type_k": "q8_0",
                    "cache_type_v": "q8_0",
                    "flash_attn": True,
                },
            }

        def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
            self._loaded = True
            return super().execute_request(payload, timeout_s=timeout_s)

    res = pipe.run(
        model_id="qwen4-35b-a3b-Q4_K_M",
        runtime_id="llama_server",
        role_id="router_triage",
        mode="remote",
        hardware=dual_hw,
        adapter=RocmLazyAdapter(),
        run_id="run-rocm-sig-reconcile",
    )
    assert res["ok"] is True
    dossier = json.loads((tmp_path / "runs" / "run-rocm-sig-reconcile" / "preflight_dossier.json").read_text(encoding="utf-8"))
    assert dossier["axes"]["identity"]["hardware_signature"] == "amd-0x73bf-16gb-rocm"
    assert dossier["target"]["hardware_signature"] == "amd-0x73bf-16gb-rocm"
    assert res["resolved_config"]["settings"]["cache_type_v"] == "q8_0"
    assert res["resolved_config"]["settings"]["ubatch_size"] == 512


def test_lazy_load_narrows_cuda_vram_on_dual_gpu(tmp_path: Path) -> None:
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    dual_hw = {
        "hardware_signature": "nvidia-gtx-1070-8gb-cuda+amd-0x73bf-16gb",
        "primary_vram_gib": 16.0,
        "gpus": [
            {"id": "nvidia-gtx-1070-8gb-cuda", "vendor": "nvidia", "vram_total_gib": 8.0},
            {"id": "amd-0x73bf-16gb", "vendor": "amd", "vram_total_gib": 16.0},
        ],
    }

    class CudaLazyAdapter(FakeRuntimeAdapter):
        supports_applied_config_probe = True

        def __init__(self) -> None:
            super().__init__(props=None)
            self._loaded = False

        def observe_runtime_config(self) -> dict[str, Any]:
            if not self._loaded:
                return {"state": "stopped", "props": None, "slots": None, "argv": None}
            return {
                "source": "live",
                "device": "CUDA0",
                "server_props": {
                    "n_ctx": 16384,
                    "n_batch": 512,
                    "n_ubatch": 512,
                    "cache_type_k": "q8_0",
                    "cache_type_v": "q8_0",
                    "flash_attn": True,
                },
            }

        def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
            self._loaded = True
            return super().execute_request(payload, timeout_s=timeout_s)

    res = pipe.run(
        model_id="qwen3-4b-Q4_K_M",
        runtime_id="llama_server",
        role_id="router_triage",
        mode="remote",
        hardware=dual_hw,
        adapter=CudaLazyAdapter(),
        run_id="run-cuda-vram-narrow",
    )
    assert res["ok"] is True
    assert res["resolved_config"]["hardware_signature"] == "nvidia-gtx-1070-8gb-cuda"
    vram_fit = res["resolved_config"]["vram_fit"]
    assert vram_fit["usable_vram_gib"] == 7.25


def test_lazy_load_refreshes_ctx_per_slot_after_warmup(tmp_path: Path) -> None:
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")

    class Lazy64kAdapter(FakeRuntimeAdapter):
        supports_applied_config_probe = True

        def __init__(self) -> None:
            super().__init__(props=None)
            self._loaded = False
            self.calls = 0

        def observe_runtime_config(self) -> dict[str, Any]:
            if not self._loaded:
                return {"state": "stopped", "props": None, "slots": None, "argv": None}
            return {
                "source": "live",
                "server_props": {
                    "n_ctx": 65536,
                    "n_batch": 512,
                    "n_ubatch": 512,
                    "cache_type_k": "q8_0",
                    "cache_type_v": "q8_0",
                    "flash_attn": True,
                },
            }

        def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
            self._loaded = True
            self.calls += 1
            return InferenceResult(
                content="ok",
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=2,
                ttft_ms=5.0,
                total_ms=10.0,
                prefill_tps=100.0,
                decode_tps=50.0,
            )

    adapter = Lazy64kAdapter()
    res = pipe.run(
        model_id="generic-dense-30b-IQ3_XXS",
        runtime_id="llama_server",
        role_id="router_triage",
        probe_pack_ids=["long_context_8k_v2", "long_context_32k_v2", "tool_calling_v1"],
        warmups=1,
        repetitions=1,
        mode="remote",
        adapter=adapter,
        run_id="run-lazy-64k-ctx",
    )
    assert res["verdict"]["failed_infra_count"] == 0
    # Warmup loads 64K live ctx_size; needle_2hop_authority_32k must run rather than failing at 16K.
    sample_dir = tmp_path / "runs" / "run-lazy-64k-ctx" / "quality-samples"
    samples_32k = [json.loads(p.read_text(encoding="utf-8")) for p in sample_dir.glob("needle_2hop_authority_32k-*.json")]
    assert len(samples_32k) == 1
    assert samples_32k[0]["error"] is None
    assert samples_32k[0]["metadata"]["ctx_per_slot"] == 65536
