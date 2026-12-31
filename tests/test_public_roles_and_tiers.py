"""Tests for extended public roles and explicit T0 smoke suite metadata."""

from __future__ import annotations

from osiris_bench.packs.registry import load_roles, load_suites, resolve_role_spec, resolve_suite_packs


def test_public_roles_include_multimodal_and_large_oracle() -> None:
    roles = load_roles()
    for role_id in ("vision_worker", "large_oracle", "omni_realtime"):
        assert role_id in roles
        spec = resolve_role_spec(role_id)
        assert spec["role_id"] == role_id
        assert spec["required_capabilities"]

    assert resolve_role_spec("vision_worker")["modality"] == "image"
    assert resolve_role_spec("omni_realtime")["modality"] == "image"
    oracle = resolve_role_spec("large_oracle")
    assert oracle["modality"] == "text"
    assert oracle["slas"]["max_tps_cv_pct"] <= 10.0
    assert "reasoning_constraints_v2" in oracle["probe_packs"]


def test_smoke_suite_explicitly_marked_t0_smoke_only() -> None:
    suites = load_suites()["suites"]
    smoke = suites["smoke"]
    assert smoke["target_tier"] == "T0"
    assert smoke["smoke_only"] is True
    assert set(resolve_suite_packs(suite_id="smoke")) == {
        "core_json_v1",
        "tool_calling_v1",
        "long_context_v1",
        "abstention_v1",
        "capability_cliff_v1",
        "code_exec_v1",
    }
