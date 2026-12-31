"""Tests for extended public roles, multimodal pack support, and T0 smoke metadata."""

from __future__ import annotations

from osiris_bench.packs.registry import (
    load_probe_pack,
    load_roles,
    load_suites,
    resolve_role_spec,
    resolve_suite_packs,
    verify_probe_pack,
)
from osiris_bench.pipeline import _estimate_prompt_tokens


def test_public_roles_include_multimodal_and_large_oracle() -> None:
    roles = load_roles()
    for role_id in ("vision_worker", "large_oracle", "omni_realtime"):
        assert role_id in roles
        spec = resolve_role_spec(role_id)
        assert spec["role_id"] == role_id
        assert spec["required_capabilities"]

    vision = resolve_role_spec("vision_worker")
    omni = resolve_role_spec("omni_realtime")
    assert vision["modality"] == "image"
    assert omni["modality"] == "image"
    assert "vision_smoke_v1" in vision["probe_packs"]
    assert "vision_smoke_v1" in omni["probe_packs"]
    oracle = resolve_role_spec("large_oracle")
    assert oracle["modality"] == "text"
    # Out-of-core large models exhibit higher decode throughput variance.
    assert oracle["slas"]["max_tps_cv_pct"] <= 60.0
    assert "reasoning_constraints_v2" in oracle["probe_packs"]


def test_vision_smoke_pack_validates_and_verifies() -> None:
    pack = load_probe_pack("vision_smoke_v1")
    assert pack["modality"] == "image"
    assert pack["target_tier"] == "T1"
    assert "vision_mmproj" in pack["covers_capabilities"]
    res = verify_probe_pack(pack, require_self_test=True, strict_max_tokens=True)
    assert res["ok"] is True, res
    assert resolve_suite_packs(suite_id="vision") == ["vision_smoke_v1"]


def test_estimate_prompt_tokens_bounds_image_url_base64() -> None:
    huge_b64 = "A" * 120_000
    payload_default = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Name the dominant color."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{huge_b64}"}},
                ],
            }
        ]
    }
    payload_high = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Name the dominant color."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{huge_b64}", "detail": "high"},
                    },
                ],
            }
        ]
    }
    est_default = _estimate_prompt_tokens(payload_default)
    est_high = _estimate_prompt_tokens(payload_high)
    assert 256 <= est_default < 1000
    assert est_high > est_default
    assert est_high < 2000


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
