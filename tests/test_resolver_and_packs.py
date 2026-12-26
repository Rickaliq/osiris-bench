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
