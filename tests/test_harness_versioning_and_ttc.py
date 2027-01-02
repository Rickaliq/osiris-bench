"""Tests for harness versioning stratification, nudge/TTC metrics, thinking honesty, and preflight fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from osiris_bench.adapters.base import BaseRuntimeAdapter, InferenceResult
from osiris_bench.config.resolver import parse_params_b
from osiris_bench.constants import SCHEMA_CAMPAIGN, SCHEMA_POSTFLIGHT, SCHEMA_PREFLIGHT, canonical_sha256
from osiris_bench.gates.preflight import PreflightRequest, detect_live_managed_fit, run_preflight
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.store.index import IndexStore


class _SequenceAdapter(BaseRuntimeAdapter):
    adapter_id = "mock_seq"
    runtime_kind = "runtime"
    supports_applied_config_probe = False

    def __init__(self, responses: list[InferenceResult], *, obs: dict[str, Any] | None = None) -> None:
        super().__init__(base_url="http://localhost:9999/v1", model="mock-model")
        self._responses = list(responses)
        self._idx = 0
        self._obs = obs or {}

    def observe_runtime_config(self) -> dict[str, Any]:
        return dict(self._obs)

    def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
        if self._idx < len(self._responses):
            res = self._responses[self._idx]
            self._idx += 1
            return res
        return InferenceResult(content="fallback", total_ms=10.0, prompt_tokens=5, completion_tokens=2, finish_reason="stop")


def _write_minimal_bundle(
    run_dir: Path,
    *,
    run_id: str,
    model_id: str = "demo-model",
    eval_layer: str = "hooked_runtime",
    harness_id: str = "hook_bridge",
    harness_version: str | None = "gw-aaaa1111-bbbb2222",
    harness_config_sha256: str | None = "b" * 64,
    passed: bool = True,
    metadata: dict[str, Any] | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_ctx: dict[str, Any] = {
        "eval_layer": eval_layer,
        "tool_surface": "none",
        "tool_protocol": "none",
        "harness_id": harness_id,
    }
    if harness_version is not None:
        eval_ctx["harness_version"] = harness_version
    if harness_config_sha256 is not None:
        eval_ctx["harness_config_sha256"] = harness_config_sha256
    dossier_core = {
        "schema_version": SCHEMA_PREFLIGHT,
        "generated_at": "2026-12-28T00:00:00Z",
        "status": "PASS",
        "mode": "remote",
        "selection": {"model_id": model_id, "runtime_id": "mock", "role_id": "router_triage"},
        "target": {
            "target_key": f"{model_id}|mock|hw|router_triage|h1",
            "model_id": model_id,
            "runtime_id": "mock",
            "hardware_signature": "hw",
            "settings": {},
            "settings_hash": "h1",
            "eval_context": eval_ctx,
        },
        "role_spec": {"role_id": "router_triage", "slas": {}},
        "probe_pack_ids": ["smoke_v1"],
        "probe_pack_hashes": {},
        "axes": {},
        "blockers": [],
        "warnings": [],
    }
    sha = canonical_sha256(dossier_core)
    dossier = {**dossier_core, "dossier_sha256": sha}
    campaign = {
        "schema_version": SCHEMA_CAMPAIGN,
        "generated_at": "2026-12-28T00:00:00Z",
        "run_id": run_id,
        "dossier_sha256": sha,
        "target": dossier["target"],
        "eval_context": eval_ctx,
        "mode": "remote",
        "role_id": "router_triage",
        "probe_pack_ids": ["smoke_v1"],
        "runtime_obs_summary": {},
        "samples": [
            {
                "phase": "warm",
                "pack_id": "smoke_v1",
                "probe_id": "p1",
                "repeat_index": 1,
                "scorer_receipt": {"first_pass_ok": passed, "recovered_ok": passed, "finish_reason": "stop"},
                "normalized_result": {"prompt_tokens": 10, "completion_tokens": 20, "total_ms": 100.0},
                "metadata": dict(metadata or {}),
            }
        ],
    }
    verdict = {
        "schema_version": SCHEMA_POSTFLIGHT,
        "generated_at": "2026-12-28T00:00:00Z",
        "dossier_sha256": sha,
        "verdict": "VERIFIED" if passed else "FAILED",
        "promotion_eligible": False,
        "first_pass_accuracy": 1.0 if passed else 0.0,
        "recovered_accuracy": 1.0 if passed else 0.0,
        "resolved_accuracy": 1.0 if passed else 0.0,
        "checks": {"repetition_stability": {"avg_decode_tps": 50.0}},
        "reasons": [],
    }
    (run_dir / "preflight_dossier.json").write_text(json.dumps(dossier), encoding="utf-8")
    (run_dir / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")
    (run_dir / "postflight_verdict.json").write_text(json.dumps(verdict), encoding="utf-8")
    return run_dir


def test_compare_runs_stratifies_by_harness_version(tmp_path: Path) -> None:
    db = tmp_path / "osiris.sqlite3"
    store = IndexStore(db)
    store.index_run_dir(_write_minimal_bundle(tmp_path / "r1", run_id="r1", harness_version="gw-11111111-aaaa1111"))
    store.index_run_dir(_write_minimal_bundle(tmp_path / "r2", run_id="r2", harness_version="gw-22222222-bbbb2222"))
    store.index_run_dir(_write_minimal_bundle(tmp_path / "r3", run_id="r3", harness_version=None, harness_config_sha256=None))

    cmp_out = store.compare_runs()
    assert cmp_out["group_count"] == 3
    versions = {g["harness_version"] for g in cmp_out["groups"]}
    assert versions == {"gw-11111111-aaaa1111", "gw-22222222-bbbb2222", "unversioned"}

    # Mixed layers pools them back together
    cmp_mix = store.compare_runs(allow_mixed_layers=True)
    assert cmp_mix["group_count"] == 1
    assert cmp_mix["groups"][0].get("confounded_layers_warning") is True


def test_thinking_tokens_reported_vs_estimated_never_mixed(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "osiris.sqlite3")
    store.index_run_dir(
        _write_minimal_bundle(
            tmp_path / "reported",
            run_id="reported",
            metadata={"thinking_tokens": 42, "reasoning_content_chars": 160},
        )
    )
    store.index_run_dir(
        _write_minimal_bundle(
            tmp_path / "estimated",
            run_id="estimated",
            metadata={"reasoning_content_chars": 81},
        )
    )
    store.index_run_dir(
        _write_minimal_bundle(
            tmp_path / "absent",
            run_id="absent",
            metadata={},
        )
    )
    rows = {r["run_id"]: r for r in store.list_runs()}
    assert rows["reported"]["thinking_tokens"] == 42
    assert rows["reported"]["thinking_tokens_basis"] == "reported"
    assert rows["reported"]["thinking_tokens_estimated"] is None
    assert rows["reported"]["reasoning_content_chars"] == 160

    assert rows["estimated"]["thinking_tokens"] is None
    assert rows["estimated"]["thinking_tokens_basis"] == "estimated"
    assert rows["estimated"]["thinking_tokens_estimated"] == 21
    assert rows["estimated"]["reasoning_content_chars"] == 81

    assert rows["absent"]["thinking_tokens"] is None
    assert rows["absent"]["thinking_tokens_basis"] is None
    assert rows["absent"]["thinking_tokens_estimated"] is None


def test_nudge_retries_ttc_metrics_and_bare_model_separation(tmp_path: Path) -> None:
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")

    # Nudging is orthogonal to eval_layer: bare_model allows nudging without coercing eval_layer
    allowed = pipe.preflight(
        model_id="demo-model",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="remote",
        eval_layer="bare_model",
        nudge_policy="auto_on_recoverable",
        nudge_retries=2,
    )
    assert allowed["status"] == "PASS"
    assert allowed["target"]["eval_context"]["eval_layer"] == "bare_model"
    assert allowed["target"]["eval_context"]["nudge_policy"] == "auto_on_recoverable"
    assert allowed["target"]["eval_context"]["nudge_retries_max"] == 2

    # Invalid nudge policy fails closed
    bad_pol = pipe.preflight(
        model_id="demo-model",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="remote",
        nudge_policy="bogus_policy",
        nudge_retries=1,
    )
    assert bad_pol["status"] == "BLOCK"
    assert any(b["code"] == "invalid_nudge_policy" for b in bad_pol["blockers"])

    # Use a tiny custom 1-probe pack covering router_triage's required capabilities
    import osiris_bench.gates.preflight as pf_mod
    import osiris_bench.pipeline as pl_mod
    from osiris_bench.packs.registry import resolve_role_spec

    req_caps = list(resolve_role_spec("router_triage").get("required_capabilities") or [])
    bad_resp = InferenceResult(content="WRONG_ANSWER", total_ms=40.0, prompt_tokens=10, completion_tokens=4, finish_reason="stop", decode_tps=35.0)
    mini_pack = {
        "pack_id": "mini_nudge_test",
        "covers_capabilities": req_caps,
        "probes": [
            {
                "probe_id": "p_nudge",
                "grader": "exact_text",
                "rubric": {"expected": "YES"},
                "rubric_sha256": "a" * 64,
                "input": {"messages": [{"role": "user", "content": "Reply YES"}]},
            }
        ],
    }
    orig_pl_load = pl_mod.load_probe_pack
    orig_pf_load = pf_mod.load_probe_pack
    pl_mod.load_probe_pack = lambda pid: mini_pack if pid == "mini_nudge_test" else orig_pl_load(pid)
    pf_mod.load_probe_pack = lambda pid: mini_pack if pid == "mini_nudge_test" else orig_pf_load(pid)
    try:
        # Case 1: pass after 1 nudge
        adapter_recover = _SequenceAdapter(
            [
                bad_resp,
                InferenceResult(content="YES", total_ms=60.0, prompt_tokens=20, completion_tokens=5, finish_reason="stop", decode_tps=45.0),
            ]
        )
        res_rec = pipe.run(
            model_id="demo-model",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            probe_pack_ids=["mini_nudge_test"],
            warmups=0,
            repetitions=1,
            adapter=adapter_recover,
            nudge_retries=2,
            run_id="nudge-recover",
        )
        v = res_rec["verdict"]
        assert v["first_pass_accuracy"] == 0.0
        assert v["resolved_accuracy"] == 1.0
        assert v["avg_turns_to_pass"] == 2.0
        assert v["ttc_ms_mean"] == 100.0
        assert v["ttc_ms_p50"] == 100.0
        assert v["ttc_ms_p90"] == 100.0
        assert v["tokens_per_solved_task"] == 39.0
        assert v["nudge_policy"] == "grader_error_retry"
        assert v["nudge_retries_max"] == 2
        assert v["nudge_lift"] == 1.0
        assert v["mean_nudges"] == 1.0
        assert v["nudge_triggered_count"] == 1
        assert v["nudge_recovered_count"] == 1
        assert v["nudge_skipped_count"] == 0
        assert v["nudge_tokens_total"] == 25
        assert v["nudge_ms_total"] == 60.0
        assert v["promotion_eligible"] is False
        rec_sample = json.loads((Path(res_rec["receipt_paths"]["run_dir"]) / "campaign.json").read_text(encoding="utf-8"))["samples"][0]
        assert rec_sample["outcome"] == "pass_nudge_1"
        assert rec_sample["metadata"]["turn1_ms"] == 40.0
        assert rec_sample["metadata"]["nudge_ms"] == 60.0
        assert rec_sample["metadata"]["turn1_completion_tokens"] == 4
        assert rec_sample["metadata"]["nudge_completion_tokens"] == 5

        from osiris_bench.receipts.verify import verify_receipt_bundle
        assert verify_receipt_bundle(res_rec["receipt_paths"]["run_dir"])["ok"] is True

        # Case 1b: auto_on_recoverable skips length truncation cleanly
        trunc_resp = InferenceResult(content="TRUNC", total_ms=55.0, prompt_tokens=10, completion_tokens=100, finish_reason="length", decode_tps=35.0)
        adapter_trunc = _SequenceAdapter([trunc_resp])
        res_trunc = pipe.run(
            model_id="demo-model",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            eval_layer="bare_model",
            probe_pack_ids=["mini_nudge_test"],
            warmups=0,
            repetitions=1,
            adapter=adapter_trunc,
            nudge_policy="auto_on_recoverable",
            nudge_retries=2,
            run_id="nudge-skip-trunc",
        )
        vt = res_trunc["verdict"]
        assert vt["nudge_policy"] == "auto_on_recoverable"
        assert vt["nudge_triggered_count"] == 0
        assert vt["nudge_skipped_count"] == 1
        assert vt["nudge_tokens_total"] == 0
        assert adapter_trunc._idx == 1  # never called a retry
        assert res_trunc["eval_context"]["eval_layer"] == "bare_model"
        trunc_sample = json.loads((Path(res_trunc["receipt_paths"]["run_dir"]) / "campaign.json").read_text(encoding="utf-8"))["samples"][0]
        assert trunc_sample["outcome"] == "skipped_unrecoverable"
        assert trunc_sample["metadata"]["nudge_skip_reason"] == "length_truncation"

        # Verify compare_runs stratifies by (nudge_policy, nudge_retries_max)
        cmp_res = pipe.index_store.compare_runs()
        strata = {(g["eval_layer"], g["nudge_policy"], g["nudge_retries_max"]) for g in cmp_res["groups"]}
        assert ("bare_model", "grader_error_retry", 2) in strata
        assert ("bare_model", "auto_on_recoverable", 2) in strata

        # Verify markdown compare formatter renders cleanly
        from osiris_bench.cli import _render_compare_markdown
        md = _render_compare_markdown(cmp_res)
        assert "# Osiris Stratified Run Comparison" in md
        assert "| Cost (USD) |" in md
        assert "auto_on_recoverable:2" in md
        assert "grader_error_retry:2" in md

        # Case 4: refreshed dossier after runtime_declared obs preserves nudge_policy
        class _RefreshAdapter(_SequenceAdapter):
            supports_applied_config_probe = True

            def __init__(self, responses: list[InferenceResult]) -> None:
                super().__init__(responses, obs={})
                self._calls = 0

            def observe_runtime_config(self) -> dict[str, Any]:
                self._calls += 1
                if self._calls == 1:
                    return {}
                return {"source": "live", "ctx_size": 8192, "cache_type_k": "q8_0", "cache_type_v": "q8_0", "flash_attn": True, "batch_size": 512, "ubatch_size": 512}

        adapter_ref = _RefreshAdapter([trunc_resp])
        res_ref = pipe.run(
            model_id="demo-model",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            eval_layer="bare_model",
            probe_pack_ids=["mini_nudge_test"],
            warmups=0,
            repetitions=1,
            adapter=adapter_ref,
            nudge_policy="auto_on_recoverable",
            nudge_retries=2,
            run_id="nudge-refresh-preserves-policy",
        )
        assert res_ref["verdict"]["nudge_policy"] == "auto_on_recoverable"
        assert res_ref["verdict"]["nudge_skipped_count"] == 1
        assert res_ref["verdict"]["nudge_triggered_count"] == 0
        assert adapter_ref._idx == 1

        # Case 2: pass on 1st turn
        adapter_first = _SequenceAdapter(
            [InferenceResult(content="YES", total_ms=30.0, prompt_tokens=10, completion_tokens=3, finish_reason="stop", decode_tps=40.0)]
        )
        res_first = pipe.run(
            model_id="demo-model",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            probe_pack_ids=["mini_nudge_test"],
            warmups=0,
            repetitions=1,
            adapter=adapter_first,
            nudge_retries=2,
            run_id="nudge-first",
        )
        vf = res_first["verdict"]
        assert vf["first_pass_accuracy"] == 1.0
        assert vf["resolved_accuracy"] == 1.0
        assert vf["avg_turns_to_pass"] == 1.0
        assert vf["ttc_ms_mean"] == 30.0

        # Case 3: exhausted retries
        adapter_fail = _SequenceAdapter([bad_resp, bad_resp, bad_resp])
        res_fail = pipe.run(
            model_id="demo-model",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            probe_pack_ids=["mini_nudge_test"],
            warmups=0,
            repetitions=1,
            adapter=adapter_fail,
            nudge_retries=2,
            run_id="nudge-exhausted",
        )
        vx = res_fail["verdict"]
        assert vx["first_pass_accuracy"] == 0.0
        assert vx["resolved_accuracy"] == 0.0
        assert vx["avg_turns_to_pass"] is None
        assert vx["tokens_per_solved_task"] is None
        assert vx["ttc_ms_mean"] == 120.0
    finally:
        pl_mod.load_probe_pack = orig_pl_load
        pf_mod.load_probe_pack = orig_pf_load


def test_preflight_fixes_cold_fit_preset_and_params_b() -> None:
    # Cold-start fit detection with explicit live source or declared_fit
    assert detect_live_managed_fit({"source": "live", "server_props": {}, "argv": ["srv", "--fit", "on"]}) is True
    assert detect_live_managed_fit({"source": "runtime_config", "ready": False, "declared_fit": True}) is True
    assert detect_live_managed_fit({"ready": False, "declared_fit": True}) is True
    assert detect_live_managed_fit({"source": "synthetic", "declared_fit": True}) is False
    assert detect_live_managed_fit({"server_props": {}, "argv": ["srv", "--fit", "on"]}) is False

    # Fail-closed invalid layer_preset validation
    dossier = run_preflight(
        PreflightRequest(
            model_id="demo-model",
            runtime_id="mock",
            role_id="router_triage",
            mode="remote",
            layer_preset="nonexistent_preset",
            available_presets=["default", "benchmark_raw", "benchmark_filtered", "benchmark_hooked"],
        )
    )
    assert dossier["status"] == "BLOCK"
    assert any(b["code"] == "invalid_layer_preset" for b in dossier["blockers"])

    # Hyphenated decimal params_b parser fix
    assert parse_params_b("example-lfm3-1-7b-gguf-q8-0") == 1.7
    assert parse_params_b("example-lfm2-5-1-2b-q6-k") == 1.2
    assert parse_params_b("demo-7.5b-q4_k_m") == 7.5
    assert parse_params_b("example-27b-q3") == 27.0


def test_render_compare_markdown_cost_column() -> None:
    from osiris_bench.cli import _render_compare_markdown

    cmp_res = {
        "group_count": 1,
        "allow_mixed_layers": False,
        "groups": [
            {
                "pack_ids": ["demo-pack"],
                "eval_layer": "bare_model",
                "harness_id": "none",
                "harness_version": "v1",
                "nudge_policy": "none",
                "nudge_retries_max": 0,
                "config_profile_id": "unprofiled",
                "runs": [
                    {
                        "run_id": "r-priced",
                        "model_id": "m-priced",
                        "pass_rate": 0.75,
                        "resolved_accuracy": 0.75,
                        "nudge_lift": 0.0,
                        "mean_nudges": 0.0,
                        "nudge_tokens_total": 0,
                        "ttc_ms_mean": 123.4,
                        "avg_decode_tps": 42.5,
                        "cost_usd": 0.0125,
                        "verdict": "VERIFIED",
                    },
                    {
                        "run_id": "r-zero",
                        "model_id": "m-zero",
                        "cost_usd": 0.0,
                        "verdict": "VERIFIED",
                    },
                    {
                        "run_id": "r-none",
                        "model_id": "m-none",
                        "cost_usd": None,
                        "verdict": "VERIFIED",
                    },
                    {
                        "run_id": "r-bool",
                        "model_id": "m-bool",
                        "cost_usd": True,
                        "verdict": "VERIFIED",
                    },
                ],
            }
        ],
    }

    md = _render_compare_markdown(cmp_res)
    assert "| Run ID | Model | Acc (1st) | Resolved | Lift | Nudges (mean) | Nudge tok | Mean TTC | TPS | Cost (USD) | Verdict |" in md
    assert "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|" in md
    assert "| $0.0125 | `VERIFIED` |" in md
    assert "| $0.0000 | `VERIFIED` |" in md
    assert "| `r-none` | `m-none` | — | — | — | — | — | — ms | — | — | `VERIFIED` |" in md
    assert "| `r-bool` | `m-bool` | — | — | — | — | — | — ms | — | — | `VERIFIED` |" in md
    assert parse_params_b("example-35b-a3b-q4") == 35.0
