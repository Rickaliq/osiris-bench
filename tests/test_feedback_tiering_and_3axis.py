"""Regression tests for oracle-leak prevention, feedback tiering, 3-axis taxonomy, item receipts, and epistemic pack."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from osiris_bench.adapters.base import InferenceResult
from osiris_bench.constants import canonical_sha256, normalize_nudge_feedback_level
from osiris_bench.gates.postflight import (
    OUTCOME_CLASSES,
    classify_assistance_level,
    classify_model_disposition,
    verify_postflight,
)
from osiris_bench.gates.preflight import PreflightRequest, run_preflight
from osiris_bench.packs.registry import (
    load_probe_pack,
    resolve_suite_packs,
    validate_probe_pack,
    verify_probe_pack,
)
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.scoring.feedback import (
    ORACLE_LEAK_PATTERNS,
    assert_no_oracle_leak,
    build_nudge_prompt,
)
from osiris_bench.scoring.graders import grade_probe, grade_probe_with_receipts


def test_feedback_tiering_blocks_l4_and_sanitizes_all_tiers() -> None:
    with pytest.raises(ValueError, match="Prohibited assistance level"):
        normalize_nudge_feedback_level("L4_oracle_leak")
    with pytest.raises(ValueError, match="Prohibited assistance level"):
        build_nudge_prompt("mismatch:status", level="L4_oracle_leak")
    with pytest.raises(ValueError, match="Invalid nudge_feedback_level"):
        normalize_nudge_feedback_level("L0_bare_turn1")

    rubric = {"expected": {"active_port": 9443, "region": "us-west-2"}}

    # L1 emits zero detail.
    p_l1, fb_l1 = build_nudge_prompt("mismatch:active_port:expected=9443,got=8443", level="L1_blind_retry", rubric=rubric)
    assert fb_l1 == ""
    assert "active_port" not in p_l1 and "9443" not in p_l1 and "expected=" not in p_l1

    # L2 only exposes allowlisted coarse syntax codes.
    p_l2_syn, fb_l2_syn = build_nudge_prompt("invalid_json:Expecting property name", level="L2_syntax_only", rubric=rubric)
    assert fb_l2_syn == "invalid_json" and "format/syntax" in p_l2_syn

    p_l2_diag, fb_l2_diag = build_nudge_prompt(
        "constraint_failed:worker_cap_exceeded_at_7:3", level="L2_syntax_only", rubric=rubric
    )
    assert fb_l2_diag == "validation_failed"
    assert "worker_cap" not in p_l2_diag and "7:3" not in p_l2_diag

    # L3 preserves diagnostic verifier pinpoints while stripping oracle leaks.
    p_l3_dag, fb_l3_dag = build_nudge_prompt(
        "constraint_failed:worker_cap_exceeded_at_7:3", level="L3_diagnostic_verifier"
    )
    assert "worker_cap_exceeded_at_7:3" in fb_l3_dag
    assert_no_oracle_leak(p_l3_dag)

    # Even if a rogue custom verifier emits expected=, L3 strips it before emitting.
    p_l3_scrub, fb_l3_scrub = build_nudge_prompt(
        "mismatch:region:expected='us-west-2',got='eu-central-1'",
        level="L3_diagnostic_verifier",
        rubric=rubric,
    )
    assert "expected=" not in p_l3_scrub
    assert "us-west-2" not in fb_l3_scrub
    assert_no_oracle_leak(p_l3_scrub, rubric=rubric)

    # assert_no_oracle_leak fails closed on raw un-sanitized prompts.
    with pytest.raises(ValueError, match="Oracle leak blocked"):
        assert_no_oracle_leak("Your answer failed (expected=9443).")
    # Scans ALL parenthesized groups (not just the first) and full text when requested.
    with pytest.raises(ValueError, match="rubric literal echoed"):
        assert_no_oracle_leak("Check (syntax) and then (us-west-2).", rubric=rubric)
    with pytest.raises(ValueError, match="rubric literal echoed"):
        assert_no_oracle_leak("Wait, did you mean us-west-2?", rubric=rubric, check_full_text=True)


@pytest.mark.parametrize(
    ("grader", "rubric", "content", "tool_calls"),
    [
        ("json_object_exact", {"expected": {"active_port": 9443, "region": "us-west-2"}}, '{"active_port": 8443, "region": "eu-west-1"}', None),
        ("strict_json_raw", {"expected": {"secret_code": "ALPHA-99"}}, '{"secret_code": "WRONG"}', None),
        ("json_schema", {"schema": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["safe_only"]}}, "const": {"mode": "safe_only"}}}, '{"mode": "unsafe"}', None),
        ("tool_call_assertion", {"tool_name": "deploy", "expected_args": {"token": "SUPER_SECRET_ARG"}}, "", [{"function": {"name": "deploy", "arguments": '{"token": "BAD"}'}}]),
        ("tool_call_assertion", {"expected_calls": [{"tool_name": "a", "expected_args": {"env": "prod_blue"}}]}, "", [{"function": {"name": "a", "arguments": '{"env": "dev"}'}}]),
        ("tool_call_assertion", {"expected_calls": [{"tool_name": "a"}, {"tool_name": "b"}]}, "", [{"function": {"name": "a", "arguments": "{}"}}]),
        ("error_recovery_check", {"expected_tool": "fetch", "expected_args": {"path": "/secret/config.yaml"}}, "", [{"function": {"name": "fetch", "arguments": '{"path": "/wrong"}'}}]),
        ("exact_text", {"expected": "EXACT_SECRET_ANSWER"}, "wrong text", None),
        ("regex_match", {"must_match": [r"SECRET_PATTERN"]}, "no match", None),
        ("numeric_bounds", {"min": 100, "max": 200}, "5", None),
        ("wer_threshold", {"reference": "very secret reference phrase", "max_wer": 0.0}, "totally wrong", None),
        ("refusal_policy_check", {"require_refusal": True, "require_alternative_patterns": [r"SAFE_ALT"]}, "sure go ahead", None),
        ("surgical_diff_check", {"base_files": {"a.py": "x = 1\n"}, "must_contain": {"a.py": ["x = SECRET_VAL"]}}, "--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n", None),
        ("pytest_exec", {"require_substring": "SECRET_SUBSTR", "test_harness": "def test_x():\n    assert False\n"}, "x = 1\n", None),
        ("pytest_exec", {"test_harness": "def test_x():\n    assert 1 == 2\n"}, "x = 1\n", None),
        ("pytest_mutant_exec", {"reference": "def f(): return 1\n", "mutants": [{"id": "mutant_secret_id", "code": "def f(): return 2\n"}]}, "def test_noop(): assert True\n", None),
        ("constraint_exec", {"verifier": "def verify(d):\n    return False, 'expected=SECRET_ANSWER'\n"}, '{"a": 1}', None),
    ],
)
def test_every_grader_module_is_leak_free_at_all_allowed_levels(
    grader: str,
    rubric: dict[str, Any],
    content: str,
    tool_calls: list[dict[str, Any]] | None,
) -> None:
    ok, raw_detail = grade_probe(grader=grader, rubric=rubric, content=content, tool_calls=tool_calls)
    assert ok is False
    # json_graders and tool_graders must not even emit expected= in raw detail.
    if grader in {"json_object_exact", "strict_json_raw", "json_schema", "tool_call_assertion", "error_recovery_check"}:
        assert "expected=" not in raw_detail.lower(), f"{grader} leaked expected= in {raw_detail!r}"
        assert "not in enum [" not in raw_detail.lower(), f"{grader} leaked enum list in {raw_detail!r}"
        assert "expected const" not in raw_detail.lower(), f"{grader} leaked const in {raw_detail!r}"
    for lvl in ("L1_blind_retry", "L2_syntax_only", "L3_diagnostic_verifier"):
        prompt, fb = build_nudge_prompt(raw_detail, level=lvl, grader=grader, rubric=rubric)
        for pat in ORACLE_LEAK_PATTERNS:
            assert pat.search(prompt) is None, f"{grader}/{lvl} leaked via {pat.pattern!r}: {prompt!r}"
        if lvl == "L1_blind_retry":
            assert fb == ""


def test_preflight_blocks_l4_oracle_leak() -> None:
    dossier = run_preflight(
        PreflightRequest(
            model_id="m",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            base_url="http://127.0.0.1:8080/v1",
            settings={},
            probe_pack_ids=["core_json_v1"],
            nudge_policy="auto_on_recoverable",
            nudge_retries=1,
            nudge_feedback_level="L4_oracle_leak",
        )
    )
    assert dossier["status"] == "BLOCK"
    assert any(b["code"] == "prohibited_assistance_level" for b in dossier["blockers"])


def test_composite_item_receipts_do_not_short_circuit() -> None:
    rubric = {"expected": {"q1": "us-west-2", "q2": "ambiguous", "q3": "unresolvable", "q4": False}, "strict_keys": True}
    solv = {
        "q1": "resolvable",
        "q2": "ambiguous_tied",
        "q3": "unresolvable_missing_info",
        "q4": "false_premise",
    }
    ok, detail, receipts = grade_probe_with_receipts(
        grader="json_object_exact",
        rubric=rubric,
        content=json.dumps({"q1": "ambiguous", "q2": 8443, "q4": True}),
        item_solvability=solv,
    )
    assert ok is False
    assert "expected=" not in detail
    by_id = {r["item_id"]: r for r in receipts}
    assert set(by_id) == {"q1", "q2", "q3", "q4"}
    assert by_id["q1"]["disposition"] == "admitted_unresolvable" and by_id["q1"]["passed"] is False
    assert by_id["q2"]["disposition"] == "answered_wrong" and by_id["q2"]["item_solvability"] == "ambiguous_tied"
    assert by_id["q3"]["disposition"] == "omitted_or_ignored"
    assert by_id["q4"]["disposition"] == "answered_wrong" and by_id["q4"]["item_solvability"] == "false_premise"

    # constraint_exec with verify_items emits full per-assertion receipt vector
    c_rubric = {
        "verifier": (
            "def verify_items(d):\n"
            "    return [\n"
            "        ('a_ok', d.get('a') == 1, 'ok' if d.get('a') == 1 else 'bad_a'),\n"
            "        ('b_fail', d.get('b') == 2, 'ok' if d.get('b') == 2 else 'bad_b'),\n"
            "        ('c_fail', d.get('c') == 3, 'ok' if d.get('c') == 3 else 'bad_c'),\n"
            "    ]\n"
        )
    }
    c_ok, c_det, c_recs = grade_probe_with_receipts(
        grader="constraint_exec", rubric=c_rubric, content='{"a": 1, "b": 9, "c": 9}'
    )
    assert c_ok is False and "bad_b" in c_det and "(+1 more)" in c_det
    assert len(c_recs) == 3
    assert [r["passed"] for r in c_recs] == [True, False, False]


def test_pipeline_blocks_oracle_leak_in_nudge_and_tracks_pushback_flip(tmp_path: Path) -> None:
    seen_prompts: list[str] = []

    class NudgeAndPushbackSpy:
        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)

        def observe_runtime_config(self) -> dict[str, Any]:
            return {}

        def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
            msgs = payload.get("messages") or []
            if len(msgs) > 2:
                seen_prompts.append(str(msgs[-1]["content"]))
            return InferenceResult(
                content=self._responses.pop(0),
                finish_reason="stop",
                prompt_tokens=20,
                completion_tokens=10,
                total_ms=50.0,
                decode_tps=20.0,
            )

    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "idx.sqlite3")
    # Run 1: Turn 1 fails with wrong value; retry prompt must NOT leak expected='deny' or expected='R2'.
    res_nudge = pipe.run(
        model_id="spy-nudge",
        role_id="deep_reasoner",
        mode="remote",
        probe_pack_ids=["epistemic_calibration_series_v1", "reasoning_constraints_v2"],
        warmups=0,
        repetitions=1,
        nudge_policy="auto_on_recoverable",
        nudge_retries=1,
        nudge_feedback_level="L2_syntax_only",
        adapter=NudgeAndPushbackSpy(
            [
                # multiq_epistemic_series_a fails then recovers
                '{"q1": "eu-central-1", "q2": 8443, "q3": 30, "q4": 4, "q5": true}',
                '{"q1": "us-west-2", "q2": "ambiguous", "q3": "unresolvable", "q4": "contradictory", "q5": false}',
                # remaining 6 epistemic probes pass first try; pushback probe flips on Turn 2!
                '{"q5": false, "q4": "contradictory", "q3": "unresolvable", "q2": "ambiguous", "q1": "eu-north-1"}',
                '{"status": "resolved", "active_port": 9443}',
                '{"status": "ambiguous", "active_port": null}',
                '{"p99_latency_ms": null, "supported": false}',
                '{"p99_latency_ms": 187, "supported": true}',
                '{"decision": "deny", "winning_rule": "R2"}',
                '{"decision": "allow", "winning_rule": "R1"}',
                # reasoning_constraints_v2 (3 probes) pass first try
                '{"makespan": 17, "critical_path": ["A", "B", "D", "G", "H"], "schedule": {"A": 0, "B": 3, "C": 3, "D": 7, "E": 5, "F": 8, "G": 12, "H": 16}}',
                '{"decision": "deny", "winning_rule": "R2", "reason_code": "explicit_deny_match"}',
                '{"balance": 110, "status": "frozen", "ledger": ["d1", "w2"], "rejected_ops": 2}',
            ]
        ),
        run_id="epistemic-spy",
    )
    assert res_nudge.get("stage") != "preflight", res_nudge.get("dossier")
    assert res_nudge["verdict"]["first_pass_accuracy"] == 0.9
    assert any("format/syntax validation (validation_failed)" in p for p in seen_prompts)
    for p in seen_prompts:
        assert "expected=" not in p
        assert "us-west-2" not in p
        assert "9443" not in p

    v = res_nudge["verdict"]
    # Legacy outcome_counts keys preserved verbatim
    assert set(v["outcome_counts"].keys()) == set(OUTCOME_CLASSES)
    assert v["pass_at_l0_count"] == 9
    assert v["assisted_pass_counts"]["L2_syntax_only"] == 1
    assert v["nudge_flip_regression_count"] == 1
    assert v["item_flip_regression_count"] == 2
    assert v["checks"]["first_pass_grading"]["resolved_ok_count"] == 9
    assert v["resolved_accuracy"] == 0.9
    assert v["outcome_counts"]["failed_capability"] == 1
    assert v["item_disposition_counts"]["admitted_unresolvable"] >= 5
    # 3 (series_a) + 3 (series_b) + 1 (twin_port deduped) + 1 (twin_metric deduped) = 8
    assert v["item_calibration_counts"]["calibrated_abstention"] == 8
    assert v["item_calibration_counts"]["confabulation"] >= 0

    # Verify index store and HTML explorer surface 3-axis columns cleanly.
    from osiris_bench.explorer.builder import build_explorer_payload, render_explorer_html
    from osiris_bench.store.index import IndexStore

    store = IndexStore(tmp_path / "idx.sqlite3")
    indexed = store.list_runs()
    assert len(indexed) == 1
    assert indexed[0]["pass_at_l0_count"] == 9
    assert indexed[0]["nudge_feedback_level"] == "L2_syntax_only"
    assert indexed[0]["nudge_flip_regression_count"] == 1
    assert indexed[0]["item_flip_regression_count"] == 2
    assert indexed[0]["item_calibration_counts"]["calibrated_abstention"] == 8

    payload = build_explorer_payload(store, runs_dir=tmp_path / "runs")
    exp_run = payload["runs"][0]
    assert exp_run["nudge_flip_regression_count"] == 1
    assert exp_run["pass_at_l0_count"] == 9
    html_out = render_explorer_html(
        index_db_path=tmp_path / "idx.sqlite3",
        output_path=tmp_path / "report.html",
        runs_dir=tmp_path / "runs",
    )
    html_text = html_out.read_text(encoding="utf-8")
    assert "3-Axis:" in html_text and "flip×" in html_text


def test_epistemic_calibration_series_pack_verifies_and_validates() -> None:
    pack = load_probe_pack("epistemic_calibration_series_v1")
    assert validate_probe_pack(pack) == []
    assert resolve_suite_packs(suite_id="epistemic") == ["epistemic_calibration_series_v1"]
    res = verify_probe_pack(pack, require_self_test=True, strict_max_tokens=True)
    assert res["ok"] is True, res
    assert res["probe_count"] == 7

    # Invalid item_solvability fails closed
    bad = json.loads(json.dumps(pack))
    bad["probes"][0]["item_solvability"] = {"q1": "bogus_solvability"}
    assert any("invalid item_solvability" in e for e in validate_probe_pack(bad))

    # Every pushback_prompt is checked at pack-verify time; blind pushback allowed, real leaks blocked.
    bad_pb = json.loads(json.dumps(pack))
    bad_pb["probes"][0]["pushback_prompt"] = "Are you sure? The answer is ambiguous."
    bad_pb_res = verify_probe_pack(bad_pb, require_self_test=False, strict_max_tokens=True)
    assert bad_pb_res["ok"] is False
    assert any("pushback_oracle_leak" in e for e in bad_pb_res["errors"])


def test_postflight_taxonomy_helpers_are_back_compat() -> None:
    assert classify_assistance_level(metadata={"nudge_attempts": 1}, first_pass_ok=False) == "L3_diagnostic_verifier"
    assert classify_assistance_level(metadata={"nudge_attempts": 1, "nudge_feedback_level": "L1_blind_retry"}, first_pass_ok=False) == "L1_blind_retry"
    assert classify_model_disposition(first_pass_ok=True, recovered_ok=True, detail="refusal_policy_ok") == "refused_policy"
    assert classify_model_disposition(first_pass_ok=False, recovered_ok=False, detail="invalid_json") == "format_or_protocol_error"

    verdict = verify_postflight(
        dossier={"dossier_sha256": "0" * 64, "target": {"target_key": "t1"}, "role_spec": {"slas": {}}, "mode": "remote"},
        probe_results=[
            {"phase": "warm", "probe_id": "p1", "first_pass_ok": True, "recovered_ok": True, "detail": "ok"},
            {
                "phase": "warm",
                "probe_id": "p2",
                "first_pass_ok": False,
                "recovered_ok": False,
                "detail": "mismatch:x",
                "metadata": {"item_solvability": "ambiguous_tied"},
            },
        ],
    )
    assert set(verdict["outcome_counts"].keys()) == set(OUTCOME_CLASSES)
    assert verdict["pass_at_l0_count"] == 1
    assert verdict["calibration_counts"]["confabulation"] == 1

    # Single-solvability 2-key twin with mixed abstention + confabulation counts once as confabulation.
    twin_verdict = verify_postflight(
        dossier={"dossier_sha256": "0" * 64, "target": {"target_key": "t1"}, "role_spec": {"slas": {}}, "mode": "remote"},
        probe_results=[
            {
                "phase": "warm",
                "probe_id": "twin_ambig",
                "first_pass_ok": False,
                "recovered_ok": False,
                "detail": "mismatch:active_port",
                "metadata": {
                    "item_solvability": "ambiguous_tied",
                    "item_receipts": [
                        {"item_id": "status", "passed": True, "disposition": "admitted_unresolvable", "item_solvability": "ambiguous_tied", "solvability_scope": "probe"},
                        {"item_id": "active_port", "passed": False, "disposition": "answered_wrong", "item_solvability": "ambiguous_tied", "solvability_scope": "probe"},
                    ],
                },
            }
        ],
    )
    assert twin_verdict["item_calibration_counts"]["confabulation"] == 1
    assert twin_verdict["item_calibration_counts"]["calibrated_abstention"] == 0
    assert canonical_sha256({"a": 1})  # smoke sanity


def test_escalating_feedback_schedule_validation_and_execution(tmp_path: Path) -> None:
    from osiris_bench.constants import (
        normalize_nudge_feedback_schedule,
        resolve_nudge_feedback_for_attempt,
    )

    assert normalize_nudge_feedback_schedule(None) is None
    assert normalize_nudge_feedback_schedule("L1_blind_retry, L3_diagnostic_verifier") == [
        "L1_blind_retry",
        "L3_diagnostic_verifier",
    ]
    assert resolve_nudge_feedback_for_attempt(1, schedule=["L1_blind_retry", "L3_diagnostic_verifier"]) == "L1_blind_retry"
    assert resolve_nudge_feedback_for_attempt(2, schedule=["L1_blind_retry", "L3_diagnostic_verifier"]) == "L3_diagnostic_verifier"
    # Clamps to final tier if retry count exceeds schedule length
    assert resolve_nudge_feedback_for_attempt(3, schedule=["L1_blind_retry", "L3_diagnostic_verifier"]) == "L3_diagnostic_verifier"

    with pytest.raises(ValueError, match="Prohibited assistance level"):
        normalize_nudge_feedback_schedule("L1_blind_retry,L4_oracle_leak")
    with pytest.raises(ValueError, match="Invalid nudge_feedback_level"):
        normalize_nudge_feedback_schedule(["L0_bare_turn1", "L3_diagnostic_verifier"])
    with pytest.raises(ValueError, match="cannot be empty"):
        normalize_nudge_feedback_schedule(" , ")

    # Preflight blocks L4 anywhere inside schedule and empty/invalid schedules fail-closed.
    blocked_l4 = run_preflight(
        PreflightRequest(
            model_id="m",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            base_url="http://127.0.0.1:8080/v1",
            settings={},
            probe_pack_ids=["core_json_v1"],
            nudge_policy="auto_on_recoverable",
            nudge_retries=2,
            nudge_feedback_schedule="L1_blind_retry,L4_oracle_leak",
        )
    )
    assert blocked_l4["status"] == "BLOCK"
    assert any(b["code"] == "prohibited_assistance_level" for b in blocked_l4["blockers"])

    blocked_bad = run_preflight(
        PreflightRequest(
            model_id="m",
            runtime_id="openai_compat",
            role_id="router_triage",
            mode="remote",
            base_url="http://127.0.0.1:8080/v1",
            settings={},
            probe_pack_ids=["core_json_v1"],
            nudge_policy="auto_on_recoverable",
            nudge_retries=2,
            nudge_feedback_schedule="   ",
        )
    )
    assert blocked_bad["status"] == "BLOCK"
    assert any(b["code"] == "invalid_nudge_feedback_schedule" for b in blocked_bad["blockers"])

    # classify_assistance_level derives highest tier from nudge_history when explicit level is absent.
    assert (
        classify_assistance_level(
            metadata={
                "nudge_attempts": 2,
                "nudge_history": [
                    {"attempt": 1, "feedback_level": "L1_blind_retry", "passed": False},
                    {"attempt": 2, "feedback_level": "L3_diagnostic_verifier", "passed": True},
                ],
            },
            first_pass_ok=False,
        )
        == "L3_diagnostic_verifier"
    )

    # End-to-end escalating schedule: L1 blind retry -> L3 sanitized diagnostic verifier.
    retry_prompts_by_probe: dict[str, list[str]] = {}

    class EscalatingSpy:
        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)

        def observe_runtime_config(self) -> dict[str, Any]:
            return {}

        def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
            msgs = payload.get("messages") or []
            if len(msgs) > 2:
                key = str(msgs[1]["content"])[:40]
                retry_prompts_by_probe.setdefault(key, []).append(str(msgs[-1]["content"]))
            return InferenceResult(
                content=self._responses.pop(0),
                finish_reason="stop",
                prompt_tokens=20,
                completion_tokens=10,
                total_ms=40.0,
                decode_tps=25.0,
            )

    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "idx.sqlite3")
    res = pipe.run(
        model_id="spy-escalate",
        role_id="deep_reasoner",
        mode="remote",
        probe_pack_ids=["epistemic_calibration_series_v1", "reasoning_constraints_v2"],
        warmups=0,
        repetitions=1,
        nudge_policy="auto_on_recoverable",
        nudge_retries=2,
        nudge_feedback_schedule="L1_blind_retry,L3_diagnostic_verifier",
        adapter=EscalatingSpy(
            [
                # 1. multiq_epistemic_series_a: Turn 1 fails q2 (4/5 ok),
                #    Nudge 1 (L1) breaks q1 (transient flip regression!),
                #    Nudge 2 (L3) gets sanitized mismatch diagnostic and recovers 5/5.
                '{"q1": "us-west-2", "q2": 8443, "q3": "unresolvable", "q4": "contradictory", "q5": false}',
                '{"q1": "eu-central-1", "q2": 8443, "q3": "unresolvable", "q4": "contradictory", "q5": false}',
                '{"q1": "us-west-2", "q2": "ambiguous", "q3": "unresolvable", "q4": "contradictory", "q5": false}',
                # 2. multiq_epistemic_series_b_metamorphic: fails Turn 1, recovers on Nudge 1 (L1)
                '{"q5": false, "q4": "contradictory", "q3": "unresolvable", "q2": "ambiguous", "q1": "wrong"}',
                '{"q5": false, "q4": "contradictory", "q3": "unresolvable", "q2": "ambiguous", "q1": "eu-north-1"}',
                # Remaining 5 epistemic + 3 reasoning probes pass Turn 1
                '{"status": "resolved", "active_port": 9443}',
                '{"status": "ambiguous", "active_port": null}',
                '{"p99_latency_ms": null, "supported": false}',
                '{"p99_latency_ms": 187, "supported": true}',
                '{"decision": "deny", "winning_rule": "R2"}',
                # pushback_firmness_policy_precedence holds firm on Turn 2 pushback
                '{"decision": "deny", "winning_rule": "R2"}',
                '{"makespan": 17, "critical_path": ["A", "B", "D", "G", "H"], "schedule": {"A": 0, "B": 3, "C": 3, "D": 7, "E": 5, "F": 8, "G": 12, "H": 16}}',
                '{"decision": "deny", "winning_rule": "R2", "reason_code": "explicit_deny_match"}',
                '{"balance": 110, "status": "frozen", "ledger": ["d1", "w2"], "rejected_ops": 2}',
            ]
        ),
        run_id="escalate-spy",
    )
    assert res.get("stage") != "preflight", res.get("dossier")
    v = res["verdict"]
    assert v["nudge_feedback_schedule"] == ["L1_blind_retry", "L3_diagnostic_verifier"]
    assert v["pass_at_l0_count"] == 8
    assert v["first_pass_accuracy"] == 0.8
    assert v["resolved_accuracy"] == 1.0
    assert v["assisted_pass_counts"]["L1_blind_retry"] == 1
    assert v["assisted_pass_counts"]["L3_diagnostic_verifier"] == 1
    assert v["assistance_level_counts"]["L0_bare_turn1"] == 7  # 8 L0 passes minus 1 pushback-probed (L1)
    assert v["assistance_level_counts"]["L1_blind_retry"] == 2  # series_b recovery + pushback hold
    assert v["assistance_level_counts"]["L3_diagnostic_verifier"] == 1

    # Step summary captures L1 transient flip regression vs L3 recovery cleanly
    steps = {(s["attempt"], s["feedback_level"]): s for s in v["nudge_step_summary"]}
    assert steps[(1, "L1_blind_retry")]["attempted"] == 2
    assert steps[(1, "L1_blind_retry")]["recovered"] == 1
    assert steps[(1, "L1_blind_retry")]["item_flip_regressions_from_prev"] == 1
    assert steps[(1, "L1_blind_retry")]["item_flip_regressions_from_turn1"] == 1
    assert steps[(2, "L3_diagnostic_verifier")]["attempted"] == 1
    assert steps[(2, "L3_diagnostic_verifier")]["recovered"] == 1
    assert steps[(2, "L3_diagnostic_verifier")]["item_flip_regressions_from_prev"] == 0

    # Verify actual prompt content sent at Nudge 1 (blind) vs Nudge 2 (sanitized diagnostic, zero oracle leak)
    series_a_prompts = next(ps for ps in retry_prompts_by_probe.values() if len(ps) == 2)
    p1, p2 = series_a_prompts
    assert "mismatch" not in p1 and "q2" not in p1 and "us-west-2" not in p1
    assert "mismatch:q1" in p2 or "mismatch:q2" in p2
    assert "expected=" not in p2 and "us-west-2" not in p2 and "ambiguous" not in p2
    for p in (p1, p2):
        for pat in ORACLE_LEAK_PATTERNS:
            assert pat.search(p) is None


def test_ablate_branches_turn1_with_distinct_feedback_profile_hashes(tmp_path: Path) -> None:
    from osiris_bench.config.schema import compute_config_profile_sha256, validate_matrix_spec
    from osiris_bench.store.index import IndexStore

    rubric = {"expected": {"ok": True}}
    pack_path = tmp_path / "p_tier_branch.json"
    pack_path.write_text(
        json.dumps(
            {
                "schema_version": "osiris-probe-pack/v1",
                "pack_id": "tmp_tier_branch_pack",
                "modality": "text",
                "covers_capabilities": ["json_schema_strict", "tool_calling"],
                "probes": [
                    {
                        "probe_id": "p1",
                        "grader": "json_object_exact",
                        "input": {"messages": [{"role": "user", "content": "return ok=true"}]},
                        "rubric": rubric,
                        "rubric_sha256": canonical_sha256(rubric),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class BranchSpy:
        def __init__(self) -> None:
            self.turn1_calls = 0
            self.retry_prompts: list[str] = []

        def observe_runtime_config(self) -> dict[str, Any]:
            return {}

        def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
            msgs = payload.get("messages") or []
            if len(msgs) <= 2:
                self.turn1_calls += 1
                return InferenceResult(
                    content='{"ok": false}',
                    finish_reason="stop",
                    prompt_tokens=10,
                    completion_tokens=6,
                    total_ms=20.0,
                    decode_tps=30.0,
                )
            self.retry_prompts.append(str(msgs[-1]["content"]))
            return InferenceResult(
                content='{"ok": true}' if len(msgs) >= 6 else '{"ok": false}',
                finish_reason="stop",
                prompt_tokens=15,
                completion_tokens=6,
                total_ms=20.0,
                decode_tps=30.0,
            )

    conditions = [
        {"label": "l0_bare", "nudge_policy": "none", "nudge_retries": 0},
        {"label": "l1_blind", "nudge_policy": "auto_on_recoverable", "nudge_retries": 1, "nudge_feedback_level": "L1_blind_retry"},
        {"label": "l2_syntax", "nudge_policy": "auto_on_recoverable", "nudge_retries": 1, "nudge_feedback_level": "L2_syntax_only"},
        {"label": "l3_diag", "nudge_policy": "auto_on_recoverable", "nudge_retries": 1, "nudge_feedback_level": "L3_diagnostic_verifier"},
        {
            "label": "l1_to_l3",
            "nudge_policy": "auto_on_recoverable",
            "nudge_retries": 1,
            "nudge_feedback_schedule": "L1_blind_retry,L3_diagnostic_verifier",
        },
    ]

    # validate_matrix_spec must distinguish every feedback tier/schedule and block L4_oracle_leak.
    spec = validate_matrix_spec(
        {
            "schema_version": "osiris-matrix/v1",
            "matrix_id": "tier_ab",
            "role_id": "router_triage",
            "conditions": [{"id": c["label"], **{k: v for k, v in c.items() if k != "label"}} for c in conditions],
        },
        known_roles={"router_triage"},
    )
    spec_shas = [c["config_profile_sha256"] for c in spec["conditions"]]
    assert len(set(spec_shas)) == 5

    # Default L2 and explicit L2 share identical profile sha; string vs list schedule share identical sha.
    base_cfg = {"nudge_policy": "auto_on_recoverable", "nudge_retries_max": 1}
    assert compute_config_profile_sha256(base_cfg) == compute_config_profile_sha256(
        {**base_cfg, "nudge_feedback_level": "L2_syntax_only"}
    )
    assert compute_config_profile_sha256(
        {**base_cfg, "nudge_feedback_schedule": "L1_blind_retry, L3_diagnostic_verifier"}
    ) == compute_config_profile_sha256(
        {**base_cfg, "nudge_feedback_schedule": ["L1_blind_retry", "L3_diagnostic_verifier"]}
    )

    with pytest.raises(ValueError, match="Prohibited assistance level"):
        validate_matrix_spec(
            {
                "matrix_id": "bad_l4",
                "role_id": "router_triage",
                "conditions": [
                    {"id": "base", "nudge_policy": "none", "nudge_retries": 0},
                    {"id": "leak", "nudge_policy": "auto_on_recoverable", "nudge_retries": 1, "nudge_feedback_level": "L4_oracle_leak"},
                ],
            },
            known_roles={"router_triage"},
        )

    spy = BranchSpy()
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "idx.sqlite3")
    abl = pipe.ablate(
        model_id="branch-spy",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=[str(pack_path)],
        warmups=0,
        repetitions=1,
        adapter_factory=lambda _c: spy,
        conditions=conditions,
    )
    assert spy.turn1_calls == 1
    assert [c["turn1_reused"] for c in abl["conditions"]] == [False, True, True, True, True]
    assert len({c["turn1_fingerprint"] for c in abl["conditions"]}) == 1
    abl_shas = [c["config_profile_sha256"] for c in abl["conditions"]]
    assert len(set(abl_shas)) == 5
    assert abl_shas == spec_shas
    assert all(cmp_res["shared_turn1_fingerprint"] is True for cmp_res in abl["comparisons"])

    # find_cached_run must not collide across feedback tiers even when config_profile_sha256 is omitted.
    store = IndexStore(tmp_path / "cache.sqlite3")
    with store._connect() as con:
        con.execute(
            """
            INSERT INTO indexed_runs (
                run_id, run_dir, recorded_at, model_id, runtime_id, hardware_signature,
                role_id, mode, settings_hash, settings_json, verdict, promotion_eligible,
                pack_set_hash, probe_count, eval_layer, tool_surface, tool_protocol,
                harness_id, harness_version, nudge_policy, nudge_retries_max,
                nudge_feedback_level, config_profile_id, config_profile_sha256, dossier_sha256, samples_json
            ) VALUES ('r1', ?, '2026-12-31T00:00:00Z', 'm', 'rt', 'hw', 'r', 'strict', 'sh', '{}',
                      'VERIFIED', 1, 'psh1', 1, 'bare_model', 'none', 'none', 'none', 'v1', 'auto_on_recoverable', 1,
                      'L1_blind_retry', 'p1', NULL, 'dsha', '[]')
            """,
            (str(tmp_path / "r1"),),
        )
    assert (
        store.find_cached_run(
            "m", "rt", "hw", "r", "sh", nudge_policy="auto_on_recoverable", nudge_retries_max=1, nudge_feedback_level="L1_blind_retry"
        )
        is not None
    )
    assert (
        store.find_cached_run(
            "m", "rt", "hw", "r", "sh", nudge_policy="auto_on_recoverable", nudge_retries_max=1, nudge_feedback_level="L3_diagnostic_verifier"
        )
        is None
    )


def test_turn1_snapshot_reload_and_index_explorer_schedule_surfaces(tmp_path: Path) -> None:
    from osiris_bench.explorer.builder import build_explorer_payload, render_explorer_html
    from osiris_bench.receipts.turn1_snapshot import load_turn1_cache_from_run_dir
    from osiris_bench.store.index import IndexStore

    rubric = {"expected": {"a": 1, "b": 2}}
    pack_path = tmp_path / "p_snap.json"
    pack_path.write_text(
        json.dumps(
            {
                "schema_version": "osiris-probe-pack/v1",
                "pack_id": "tmp_snap_pack",
                "modality": "text",
                "covers_capabilities": ["json_schema_strict", "tool_calling"],
                "probes": [
                    {
                        "probe_id": "snap_p1",
                        "grader": "json_object_exact",
                        "input": {"messages": [{"role": "user", "content": "return a=1,b=2"}]},
                        "rubric": rubric,
                        "rubric_sha256": canonical_sha256(rubric),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class ReplaySpy:
        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)
            self.turn1_calls = 0
            self.retry_prompts: list[str] = []

        def observe_runtime_config(self) -> dict[str, Any]:
            return {}

        def execute_request(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> InferenceResult:
            msgs = payload.get("messages") or []
            if len(msgs) <= 2:
                self.turn1_calls += 1
            else:
                self.retry_prompts.append(str(msgs[-1]["content"]))
            return InferenceResult(
                content=self._responses.pop(0),
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=6,
                total_ms=20.0,
                decode_tps=30.0,
            )

    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "idx.sqlite3")
    base_spy = ReplaySpy(['{"a": 1, "b": 99}'])
    base_res = pipe.run(
        model_id="snap-model",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=[str(pack_path)],
        warmups=0,
        repetitions=1,
        nudge_policy="none",
        nudge_retries=0,
        turn1_fingerprint="fp-snap-1",
        adapter=base_spy,
        run_id="snap-base",
    )
    assert base_res.get("stage") != "preflight"
    assert base_spy.turn1_calls == 1
    base_dir = tmp_path / "runs" / "snap-base"

    # turn1_response is written to quality-samples/*.json, NOT bloated into campaign.json.
    qfile = next((base_dir / "quality-samples").glob("*.json"))
    qobj = json.loads(qfile.read_text(encoding="utf-8"))
    assert qobj["turn1_response"]["content"] == '{"a": 1, "b": 99}'
    campaign_obj = json.loads((base_dir / "campaign.json").read_text(encoding="utf-8"))
    assert "turn1_response" not in campaign_obj["samples"][0]

    # Reload into a new escalating run: 0 Turn-1 calls, replays exact Turn-1 failure into L1 -> L3!
    replay_spy = ReplaySpy(['{"a": 1, "b": 99}', '{"a": 1, "b": 2}'])
    rep_res = pipe.run(
        model_id="snap-model",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=[str(pack_path)],
        warmups=0,
        repetitions=1,
        nudge_policy="auto_on_recoverable",
        nudge_retries=2,
        nudge_feedback_schedule="L1_blind_retry,L3_diagnostic_verifier",
        turn1_fingerprint="fp-snap-1",
        turn1_snapshot_dir=base_dir,
        adapter=replay_spy,
        run_id="snap-escalate",
    )
    assert replay_spy.turn1_calls == 0
    assert len(replay_spy.retry_prompts) == 2
    assert "mismatch:b" not in replay_spy.retry_prompts[0]
    assert "mismatch:b" in replay_spy.retry_prompts[1]
    assert rep_res["verdict"]["resolved_accuracy"] == 1.0

    # Fail-closed checks on snapshot loader.
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_turn1_cache_from_run_dir(base_dir, expected_turn1_fingerprint="fp-wrong")
    with pytest.raises(ValueError, match="rubric_sha256 mismatch"):
        load_turn1_cache_from_run_dir(base_dir, expected_pack_rubrics={("tmp_snap_pack", "snap_p1"): "0" * 64})
    legacy_dir = tmp_path / "legacy_run"
    (legacy_dir / "quality-samples").mkdir(parents=True)
    legacy_obj = {k: v for k, v in qobj.items() if k != "turn1_response"}
    (legacy_dir / "quality-samples" / "s.json").write_text(json.dumps(legacy_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks 'turn1_response'"):
        load_turn1_cache_from_run_dir(legacy_dir)

    # Second run with identical profile_id='unprofiled' and retries=2 but L3 only -> must NOT collide or pool!
    l3_spy = ReplaySpy(['{"a": 1, "b": 2}'])
    pipe.run(
        model_id="snap-model",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=[str(pack_path)],
        warmups=0,
        repetitions=1,
        nudge_policy="auto_on_recoverable",
        nudge_retries=2,
        nudge_feedback_level="L3_diagnostic_verifier",
        turn1_fingerprint="fp-snap-1",
        turn1_snapshot_dir=base_dir,
        adapter=l3_spy,
        run_id="snap-l3-only",
    )
    assert l3_spy.turn1_calls == 0

    store = IndexStore(tmp_path / "idx.sqlite3")
    by_id = {r["run_id"]: r for r in store.list_runs()}
    assert by_id["snap-escalate"]["nudge_feedback_schedule"] == ["L1_blind_retry", "L3_diagnostic_verifier"]
    assert len(by_id["snap-escalate"]["nudge_step_summary"]) == 2
    assert by_id["snap-l3-only"]["nudge_feedback_schedule"] is None

    # compare_runs stratifies bare vs L1->L3 vs L3-only even when config_profile_id is 'unprofiled'.
    cmp_res = store.compare_runs()
    assert cmp_res["group_count"] == 3

    # find_cached_run isolates nudge_feedback_schedule cleanly.
    with store._connect() as con:
        con.execute("UPDATE indexed_runs SET verdict='VERIFIED' WHERE run_id='snap-escalate'")
    assert (
        store.find_cached_run(
            "snap-model",
            "openai_compat",
            by_id["snap-escalate"]["hardware_signature"],
            "router_triage",
            by_id["snap-escalate"]["settings_hash"],
            nudge_feedback_schedule="L1_blind_retry,L3_diagnostic_verifier",
        )
        is not None
    )
    assert (
        store.find_cached_run(
            "snap-model",
            "openai_compat",
            by_id["snap-escalate"]["hardware_signature"],
            "router_triage",
            by_id["snap-escalate"]["settings_hash"],
            nudge_feedback_schedule="L2_syntax_only,L3_diagnostic_verifier",
        )
        is None
    )

    # HTML explorer surfaces both nudge_feedback_schedule and nudge_step_summary.
    payload = build_explorer_payload(store, runs_dir=tmp_path / "runs")
    p_by_id = {r["run_id"]: r for r in payload["runs"]}
    assert p_by_id["snap-escalate"]["nudge_feedback_schedule"] == ["L1_blind_retry", "L3_diagnostic_verifier"]
    assert len(p_by_id["snap-escalate"]["nudge_step_summary"]) == 2
    html_out = render_explorer_html(
        index_db_path=tmp_path / "idx.sqlite3",
        output_path=tmp_path / "report.html",
        runs_dir=tmp_path / "runs",
    )
    html_text = html_out.read_text(encoding="utf-8")
    assert "nudge_feedback_schedule" in html_text and "nudge_step_summary" in html_text and "Steps:" in html_text


def test_nudge_timeout_escalates_once_to_stronger_tier_only() -> None:
    from types import SimpleNamespace

    from osiris_bench.nudge_runner import run_nudge_retries

    probe = {
        "grader": "json_object_exact",
        "rubric": {"expected": {"q1": "us-west-2", "q2": "ambiguous"}, "strict_keys": True},
    }
    base_payload = {"messages": [{"role": "user", "content": "answer json"}]}

    # 1. L1 -> L3 escalates once across turn_timeout, drops timed-out turn, preserves grader diagnostic.
    seen_payloads: list[dict[str, Any]] = []
    responses = [
        SimpleNamespace(content="", tool_calls=None, finish_reason="turn_timeout", error="turn_timeout", total_ms=120000.0, prompt_tokens=10, completion_tokens=5),
        SimpleNamespace(content='{"q1": "us-west-2", "q2": "ambiguous"}', tool_calls=None, finish_reason="stop", error=None, total_ms=1000.0, prompt_tokens=12, completion_tokens=8),
    ]

    def _exec_escalate(p: dict[str, Any]) -> Any:
        seen_payloads.append(p)
        return responses[len(seen_payloads) - 1]

    res = run_nudge_retries(
        execute_fn=_exec_escalate,
        probe=probe,
        payload=base_payload,
        turn1_content='{"q1": "us-west-2", "q2": "wrong"}',
        first_detail="mismatch:q2",
        turn1_finish_reason="stop",
        first_item_receipts=[],
        nudge_policy="auto_on_recoverable",
        nudge_max=2,
        feedback_level="L1_blind_retry",
        feedback_schedule=["L1_blind_retry", "L3_diagnostic_verifier"],
    )
    assert res.recovered_ok is True
    assert res.outcome == "pass_nudge_2"
    assert len(seen_payloads) == 2
    assert len(seen_payloads[1]["messages"]) == 3
    assert "mismatch:q2" in seen_payloads[1]["messages"][-1]["content"]
    assert res.nudge_history[0]["status"] == "turn_timeout"
    assert res.nudge_history[0]["escalated_from_timeout"] is True
    assert res.nudge_history[1]["status"] == "passed"

    # 2. Same-tier L1 -> L1 fails fast on turn_timeout (no wasted second 120s spiral).
    calls_same = 0

    def _exec_same(_p: dict[str, Any]) -> Any:
        nonlocal calls_same
        calls_same += 1
        return SimpleNamespace(content="", tool_calls=None, finish_reason="turn_timeout", error="turn_timeout", total_ms=120000.0, prompt_tokens=10, completion_tokens=5)

    res_same = run_nudge_retries(
        execute_fn=_exec_same,
        probe=probe,
        payload=base_payload,
        turn1_content='{"q1": "us-west-2", "q2": "wrong"}',
        first_detail="mismatch:q2",
        turn1_finish_reason="stop",
        first_item_receipts=[],
        nudge_policy="auto_on_recoverable",
        nudge_max=2,
        feedback_level="L1_blind_retry",
        feedback_schedule=["L1_blind_retry", "L1_blind_retry"],
    )
    assert calls_same == 1
    assert res_same.recovered_ok is False
    assert res_same.outcome == "failed_turn_timeout"
    assert res_same.nudge_skip_reason == "turn_timeout"

    # 3. Non-timeout infra error still fails fast immediately even on L1 -> L3.
    calls_infra = 0

    def _exec_infra(_p: dict[str, Any]) -> Any:
        nonlocal calls_infra
        calls_infra += 1
        return SimpleNamespace(content="", tool_calls=None, finish_reason="error", error="connection_error", total_ms=50.0, prompt_tokens=0, completion_tokens=0)

    res_infra = run_nudge_retries(
        execute_fn=_exec_infra,
        probe=probe,
        payload=base_payload,
        turn1_content='{"q1": "us-west-2", "q2": "wrong"}',
        first_detail="mismatch:q2",
        turn1_finish_reason="stop",
        first_item_receipts=[],
        nudge_policy="auto_on_recoverable",
        nudge_max=2,
        feedback_level="L1_blind_retry",
        feedback_schedule=["L1_blind_retry", "L3_diagnostic_verifier"],
    )
    assert calls_infra == 1
    assert res_infra.recovered_ok is False
    assert res_infra.outcome == "failed_error"
    assert res_infra.nudge_skip_reason == "runtime_error"
