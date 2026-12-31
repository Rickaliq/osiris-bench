"""Phase 2 tests: SSE streaming guards, dynamic output ceilings, outcome taxonomy, builtin packs."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from osiris_bench.adapters.openai_compat import OpenAICompatAdapter
from osiris_bench.constants import canonical_sha256
from osiris_bench.gates.postflight import _check_first_pass_grading, classify_probe_outcome
from osiris_bench.packs.registry import list_probe_packs, load_probe_pack
from osiris_bench.pipeline import OsirisPipeline, _apply_output_ceiling
from osiris_bench.store.index import IndexStore


def _start_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def test_sse_streaming_aggregates_content_reasoning_tool_calls_and_usage() -> None:
    captured: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            captured.append(json.loads(self.rfile.read(length).decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                {"choices": [{"delta": {"reasoning_content": "step1 "}}]},
                {"choices": [{"delta": {"content": '{"ok":'}}]},
                {"choices": [{"delta": {"content": "true}"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_", "arguments": '{"a":'}}
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "delta": {"tool_calls": [{"index": 0, "function": {"name": "val", "arguments": "1}"}}]},
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 12}},
            ]
            for ev in events:
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server, port = _start_server(Handler)
    try:
        adapter = OpenAICompatAdapter(base_url=f"http://127.0.0.1:{port}/v1", model="m1")
        res = adapter.execute_request({"messages": [{"role": "user", "content": "hi"}]})
        assert res.error is None
        assert captured[0]["stream"] is True
        assert captured[0]["stream_options"] == {"include_usage": True}
        assert res.content == '{"ok":true}'
        assert res.finish_reason == "tool_calls"
        assert res.tool_calls[0]["function"] == {"name": "get_val", "arguments": '{"a":1}'}
        assert res.prompt_tokens == 20
        assert res.completion_tokens == 12
        assert res.metadata["usage_basis"] == "reported"
        assert res.metadata["reasoning_content_chars"] == 6
        assert res.metadata.get("suspected_loop") is not True
    finally:
        server.shutdown()
        server.server_close()


def test_sse_usage_missing_falls_back_to_estimated_and_loop_flag_never_aborts() -> None:
    repeated_line = "ROW_DATA|alpha=1|beta=2|gamma=3|delta=4\n"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(5):
                ev = {"choices": [{"delta": {"content": repeated_line}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(f'data: {json.dumps({"choices": [{"finish_reason": "stop", "delta": {}}]})}\n\n'.encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server, port = _start_server(Handler)
    try:
        adapter = OpenAICompatAdapter(base_url=f"http://127.0.0.1:{port}/v1", model="m1")
        res = adapter.execute_request({"messages": [{"role": "user", "content": "table"}]})
        assert res.error is None
        assert res.finish_reason == "stop"
        assert res.content.count(repeated_line) == 5
        assert res.metadata["usage_basis"] == "estimated"
        assert res.completion_tokens > 0
        assert res.metadata["suspected_loop"] is True
        assert res.metadata["suspected_loop_reason"] == "repeated_line"
        assert res.metadata["suspected_loop_tail"]
    finally:
        server.shutdown()
        server.server_close()


def test_sse_stream_stall_and_gateway_504_turn_timeout() -> None:
    class StallHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n')
            self.wfile.flush()
            time.sleep(0.6)

    class GwTimeoutHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            self.rfile.read(length)
            body = json.dumps(
                {
                    "error": {"message": "turn timeout"},
                    "thoth_meta": {"stop_reason": "turn_timeout", "suspected_loop": True},
                }
            ).encode("utf-8")
            self.send_response(504)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    s1, p1 = _start_server(StallHandler)
    s2, p2 = _start_server(GwTimeoutHandler)
    try:
        a1 = OpenAICompatAdapter(
            base_url=f"http://127.0.0.1:{p1}/v1",
            model="m1",
            cold_load_timeout_s=2.0,
            turn_wall_timeout_s=3.0,
            stream_idle_timeout_s=0.15,
        )
        r1 = a1.execute_request({"messages": [{"role": "user", "content": "hi"}]})
        assert r1.error == "stream_stall"
        assert r1.metadata["stop_reason"] == "stream_stall"
        assert r1.metadata["timed_out"] is True
        assert r1.content == "hel"

        a2 = OpenAICompatAdapter(base_url=f"http://127.0.0.1:{p2}/v1", model="m1")
        r2 = a2.execute_request({"messages": [{"role": "user", "content": "hi"}]})
        assert r2.error == "turn_timeout"
        assert r2.metadata["stop_reason"] == "turn_timeout"
        assert r2.metadata["suspected_loop"] is True
    finally:
        s1.shutdown()
        s1.server_close()
        s2.shutdown()
        s2.server_close()


def test_dynamic_output_ceiling_and_budget_constrained() -> None:
    # Default capability probe drops hardcoded max_tokens and computes ctx - est - margin.
    cap_probe = {"probe_id": "p1", "input": {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 128}}
    out, meta, err = _apply_output_ceiling(
        cap_probe["input"],
        probe=cap_probe,
        eff_min_max_tokens=0,
        ctx_per_slot=8192,
        model_max_output_tokens=4096,
    )
    assert err is None
    assert out["max_tokens"] == 4096
    assert meta["max_tokens_policy"] == "dynamic_ceiling"

    out2, meta2, err2 = _apply_output_ceiling(
        cap_probe["input"],
        probe=cap_probe,
        eff_min_max_tokens=0,
        ctx_per_slot=8192,
        model_max_output_tokens=None,
    )
    assert err2 is None
    assert 7000 < out2["max_tokens"] < 8192 - 512
    assert meta2["max_tokens_policy"] == "dynamic_ceiling"

    # budget_constrained: true preserves explicit max_tokens.
    bc_probe = {
        "probe_id": "p_bc",
        "budget_constrained": True,
        "input": {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 256},
    }
    out3, meta3, err3 = _apply_output_ceiling(
        bc_probe["input"],
        probe=bc_probe,
        eff_min_max_tokens=0,
        ctx_per_slot=32768,
        model_max_output_tokens=8192,
    )
    assert err3 is None
    assert out3["max_tokens"] == 256
    assert meta3["max_tokens_policy"] == "budget_constrained"

    # Prompt exceeding ctx_per_slot fails as infra without sending.
    huge_probe = {"probe_id": "p_big", "input": {"messages": [{"role": "user", "content": "x" * 4000}]}}
    _out4, meta4, err4 = _apply_output_ceiling(
        huge_probe["input"],
        probe=huge_probe,
        eff_min_max_tokens=0,
        ctx_per_slot=512,
        model_max_output_tokens=None,
    )
    assert err4 is not None and err4.startswith("prompt_exceeds_ctx_per_slot:")
    assert meta4["max_tokens_policy"] == "prompt_exceeds_ctx"


def test_postflight_outcome_taxonomy_and_infra_exclusion() -> None:
    assert classify_probe_outcome(first_pass_ok=True, recovered_ok=True, metadata={"suspected_loop": True}) == "passed"
    assert classify_probe_outcome(first_pass_ok=False, recovered_ok=False, error="turn_timeout") == "failed_turn_timeout"
    assert classify_probe_outcome(first_pass_ok=False, recovered_ok=False, error="cold_load_timeout") == "failed_infra"
    assert classify_probe_outcome(first_pass_ok=False, recovered_ok=False, finish_reason="length") == "truncated_by_budget"
    assert classify_probe_outcome(first_pass_ok=False, recovered_ok=False, finish_reason="stop") == "failed_capability"

    results = [
        {
            "phase": "warm",
            "probe_id": "p1",
            "first_pass_ok": True,
            "recovered_ok": True,
            "finish_reason": "stop",
            "metadata": {"suspected_loop": True},
        },
        {
            "phase": "warm",
            "probe_id": "p2",
            "first_pass_ok": False,
            "recovered_ok": False,
            "finish_reason": "turn_timeout",
            "error": "turn_timeout",
            "metadata": {"stop_reason": "turn_timeout", "timed_out": True},
        },
        {
            "phase": "warm",
            "probe_id": "p3",
            "first_pass_ok": False,
            "recovered_ok": False,
            "error": "cold_load_timeout",
            "metadata": {"stop_reason": "cold_load_timeout", "infra_error": True},
        },
    ]
    c3, fpa, rca = _check_first_pass_grading({"slas": {"first_pass_accuracy_min": 0.5}}, results)
    # p3 is excluded from denominator -> 1/2 = 0.5, yet status is FAILED due to infra error.
    # No recovery mechanism is active -> recovery metrics stay None.
    assert fpa == 0.5
    assert rca is None
    assert c3["recovery_active"] is False
    assert c3["resolved_accuracy"] is None
    assert c3["nudge_lift"] is None
    assert c3["status"] == "FAILED"
    assert c3["failed_infra_count"] == 1
    assert c3["failed_turn_timeout_count"] == 1
    assert c3["suspected_loop_count"] == 1
    assert c3["outcome_counts"] == {
        "passed": 1,
        "failed_capability": 0,
        "failed_turn_timeout": 1,
        "failed_infra": 1,
        "truncated_by_budget": 0,
    }


def test_builtin_packs_only_keep_max_tokens_on_budget_constrained() -> None:
    offenders: list[str] = []
    budget_constrained_ids: list[str] = []
    for meta in list_probe_packs():
        pack = load_probe_pack(meta["pack_id"])
        for pr in pack.get("probes") or []:
            has_mt = "max_tokens" in (pr.get("input") or {})
            is_bc = pr.get("budget_constrained") is True
            if is_bc:
                budget_constrained_ids.append(f"{pack['pack_id']}/{pr['probe_id']}")
            elif has_mt:
                offenders.append(f"{pack['pack_id']}/{pr['probe_id']}={pr['input']['max_tokens']}")
    assert not offenders, f"Non-budget-constrained builtin probes still have max_tokens: {offenders}"
    assert "calibration_v3/truncation_headroom_manifest_v3" in budget_constrained_ids


def test_index_store_persists_suspected_loop_and_failed_infra(tmp_path: Path) -> None:
    rubric = {"expected": {"ok": True}}
    pack_path = tmp_path / "p.json"
    pack_path.write_text(
        json.dumps(
            {
                "schema_version": "osiris-probe-pack/v1",
                "pack_id": "tmp_tax_pack",
                "modality": "text",
                "covers_capabilities": ["json_schema_strict", "tool_calling"],
                "probes": [
                    {
                        "probe_id": "p_big",
                        "grader": "json_object_exact",
                        "input": {"messages": [{"role": "user", "content": "x" * 4000}]},
                        "rubric": rubric,
                        "rubric_sha256": canonical_sha256(rubric),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    pipe = OsirisPipeline(runs_dir=tmp_path / "runs", index_db_path=tmp_path / "idx.sqlite3")
    res = pipe.run(
        model_id="m1",
        role_id="router_triage",
        mode="remote",
        probe_pack_ids=[str(pack_path)],
        warmups=0,
        repetitions=1,
        overrides={"ctx_size": 512, "parallel": 1},
    )
    assert res["ok"] is False
    assert res["verdict"]["failed_infra_count"] == 1
    assert res["verdict"]["outcome_counts"]["failed_infra"] == 1
    store = IndexStore(tmp_path / "idx.sqlite3")
    rows = store.list_runs()
    assert rows[0]["failed_infra_count"] == 1
    assert rows[0]["suspected_loop_count"] == 0


def test_prompt_token_estimator_and_pack_probe_dedup() -> None:
    from osiris_bench.packs.registry import load_probe_pack
    from osiris_bench.pipeline import _deduplicate_pack_probes, _estimate_prompt_tokens

    payload = {"messages": [{"role": "user", "content": "a" * 3000}]}
    est = _estimate_prompt_tokens(payload)
    # Must be at least len(json)/3.0 + 4 framing tokens (conservative vs ~11% undercount at 3.5).
    assert est >= 1004

    p1 = load_probe_pack("code_verification_v2")
    p2 = load_probe_pack("calibration_v3")
    deduped, skipped = _deduplicate_pack_probes([p1, p2])
    assert any(s["probe_id"] == "pytest_mutant_sliding_window" and s["pack_id"] == "calibration_v3" for s in skipped)
    all_ids = [(p["probe_id"], p["rubric_sha256"]) for pk in deduped for p in pk["probes"]]
    assert len(all_ids) == len(set(all_ids))


def test_role_slas_define_resolved_and_consistent_floors() -> None:
    from pathlib import Path

    import yaml

    roles_path = Path(__file__).resolve().parents[1] / "src" / "osiris_bench" / "config" / "roles.yaml"
    data = yaml.safe_load(roles_path.read_text(encoding="utf-8"))
    roles = data["roles"]
    for rid, spec in roles.items():
        slas = spec["slas"]
        assert "resolved_accuracy_min" in slas, f"{rid} missing resolved_accuracy_min"
        assert "avg_turns_to_pass_max" in slas, f"{rid} missing avg_turns_to_pass_max"
        # Out-of-core sequential oracle allows relaxed throughput variance.
        max_cv_cap = 60.0 if rid == "large_oracle" else 10.0
        assert slas["max_tps_cv_pct"] <= max_cv_cap, f"{rid} max_tps_cv_pct too loose"
        assert slas["warmups"] >= 1, f"{rid} must require warmups >= 1"
    assert roles["long_context"]["slas"]["min_ctx"] >= 32768

