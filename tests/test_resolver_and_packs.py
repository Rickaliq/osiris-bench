"""Tests for EffectiveConfigResolver, graders, and all built-in probe packs."""

from __future__ import annotations

from osiris_bench.config.resolver import EffectiveConfigResolver
from osiris_bench.packs.registry import list_probe_packs, load_probe_pack, validate_probe_pack
from osiris_bench.scoring.graders import grade_probe


def test_all_builtin_probe_packs_validate() -> None:
    packs = list_probe_packs()
    assert len(packs) >= 6
    for meta in packs:
        pack = load_probe_pack(meta["pack_id"])
        assert validate_probe_pack(pack) == []


def test_resolver_5_tier_provenance_and_advisory() -> None:
    resolver = EffectiveConfigResolver()
    hw = {"hardware_signature": "test-gpu-16gb", "primary_vram_gib": 16.0}
    cfg = resolver.resolve(
        model_id="qwen3-4b-Q4_K_M",
        runtime_id="llama_server",
        role_id="router_triage",
        hardware=hw,
        overrides={"cache_type_k": "q4_0", "cache_type_v": "q4_0"},
    )
    assert cfg.family_id == "qwen3_dense"
    assert cfg.settings["cache_type_k"] == "q4_0"
    assert cfg.provenance["cache_type_k"]["tier"] == 5
    codes = {a["code"] for a in cfg.advisories}
    assert "below_quant_floor" in codes
    assert "kv_q4_on_reasoning" in codes


def test_deterministic_graders() -> None:
    ok, _ = grade_probe(grader="exact_text", rubric={"expected": "ok"}, content="  OK ")
    assert ok
    ok, _ = grade_probe(
        grader="json_object_exact",
        rubric={"expected": {"a": 1}},
        content='```json\n{"a": 1}\n```',
    )
    assert ok
    ok, _ = grade_probe(
        grader="tool_call_assertion",
        rubric={"tool_name": "ping", "required_args": ["host"]},
        tool_calls=[{"function": {"name": "ping", "arguments": '{"host":"localhost"}'}}],
    )
    assert ok
    ok, _ = grade_probe(grader="numeric_bounds", rubric={"min": 10, "max": 20}, content="Answer: 15.5")
    assert ok
    ok, _ = grade_probe(grader="wer_threshold", rubric={"reference": "hello world", "max_wer": 0.0}, content="hello world")
    assert ok
    ok, _ = grade_probe(grader="cosine_threshold", rubric={"target_vector": [1.0, 0.0], "min_cosine": 0.9}, embedding=[0.99, 0.05])
    assert ok


def test_pipeline_runs_external_pack_by_file_path(tmp_path) -> None:
    import json

    from osiris_bench.adapters.base import BaseRuntimeAdapter, InferenceResult
    from osiris_bench.constants import canonical_sha256
    from osiris_bench.pipeline import OsirisPipeline
    from osiris_bench.receipts.verify import verify_receipt_bundle

    rubric = {"expected": "pong"}
    pack_path = tmp_path / "external_sample_v1.json"
    pack_path.write_text(
        json.dumps(
            {
                "schema_version": "osiris-probe-pack/v1",
                "pack_id": "external_sample_v1",
                "version": "1.0.0",
                "modality": "text",
                "covers_capabilities": ["json_schema_strict", "tool_calling"],
                "probes": [
                    {
                        "probe_id": "ext_ping",
                        "input": {"messages": [{"role": "user", "content": "Say pong"}], "max_tokens": 16},
                        "grader": "exact_text",
                        "rubric": rubric,
                        "rubric_sha256": canonical_sha256(rubric),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class StubAdapter(BaseRuntimeAdapter):
        adapter_id = "stub"
        runtime_kind = "openai_compat"

        def probe_health(self):
            return {"ok": True}

        def execute_request(self, payload, *, timeout_s=None):
            return InferenceResult(
                content="pong",
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=1,
                ttft_ms=1.0,
                total_ms=2.0,
                prefill_tps=100.0,
                decode_tps=50.0,
            )

    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "osiris.sqlite3")
    res = pipe.run(
        model_id="stub-model",
        runtime_id="openai_compat",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=[str(pack_path)],
        warmups=0,
        repetitions=1,
        adapter=StubAdapter(base_url="http://127.0.0.1:8080/v1", model="stub-model"),
    )
    assert res["ok"] is True
    run_dir = next(iter(res["receipt_paths"].values()))
    bundle_dir = tmp_path / "runs" / res["run_id"]
    assert verify_receipt_bundle(bundle_dir)["ok"] is True
    assert run_dir
