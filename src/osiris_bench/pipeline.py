"""End-to-end Osiris Bench pipeline orchestrator (preflight -> run -> grade -> postflight -> receipt -> index)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from osiris_bench.config.resolver import EffectiveConfigResolver, extract_runtime_declared_settings
from osiris_bench.constants import SCHEMA_ABLATION, safe_id, utc_stamp
from osiris_bench.gates.postflight import verify_postflight
from osiris_bench.gates.preflight import PreflightRequest, detect_live_managed_fit, run_preflight
from osiris_bench.gates.remediation import propose_remediation
from osiris_bench.hardware.probe import detect_hardware
from osiris_bench.packs.registry import load_probe_pack
from osiris_bench.plugins import discover_runtime_adapters
from osiris_bench.receipts.bundle import write_receipt_bundle
from osiris_bench.scoring.calibration import compute_paired_ablation
from osiris_bench.scoring.graders import grade_probe
from osiris_bench.store.index import DEFAULT_INDEX_DB, IndexStore, default_runs_dir
from osiris_bench.tool_loop import run_tool_loop

logger = logging.getLogger(__name__)


def _infer_eval_context(
    *,
    runtime_id: str,
    adapter: Any | None,
    adapter_options: dict[str, Any] | None,
    packs: list[dict[str, Any]] | None,
    eval_layer: str | None,
    tool_surface: str | None,
    tool_protocol: str | None,
    harness_id: str | None,
    layer_preset: str | None,
) -> dict[str, str | None]:
    """Derive honest default (eval_layer, tool_surface, tool_protocol, harness_id) metadata."""
    opts = adapter_options or {}
    eff_preset = layer_preset or opts.get("layer_preset")
    is_cli = runtime_id.endswith("_cli") or getattr(adapter, "runtime_kind", "") == "cli_harness"
    has_loop = any(
        isinstance(pr.get("tool_loop"), dict)
        for pk in (packs or [])
        for pr in (pk.get("probes") or [])
    )
    has_tools = any(
        bool((pr.get("input") or {}).get("tools"))
        for pk in (packs or [])
        for pr in (pk.get("probes") or [])
    )
    max_tools = max(
        (len((pr.get("input") or {}).get("tools") or []) for pk in (packs or []) for pr in (pk.get("probes") or [])),
        default=0,
    )
    if eval_layer:
        eff_layer = str(eval_layer).strip().lower()
    elif has_loop:
        eff_layer = "agent_harness"
    elif is_cli:
        eff_layer = str(getattr(adapter, "default_eval_layer", "prompt_wrapped"))
    elif eff_preset and str(eff_preset).strip().lower() not in {"benchmark_raw", "raw", "none"}:
        eff_layer = "hooked_runtime"
    else:
        eff_layer = str(getattr(adapter, "default_eval_layer", "bare_model"))

    if tool_protocol:
        eff_proto = str(tool_protocol).strip().lower()
    elif has_loop:
        eff_proto = "live_tool_loop"
    elif is_cli and has_tools:
        eff_proto = "prompt_emulated_tool_call"
    elif has_tools:
        eff_proto = "native_tool_call"
    else:
        eff_proto = "none"

    if tool_surface:
        eff_surface = str(tool_surface).strip().lower()
    elif not has_tools and not has_loop:
        eff_surface = "none"
    elif max_tools == 1:
        eff_surface = "single_cli"
    elif max_tools >= 10:
        eff_surface = "full_mcp"
    else:
        eff_surface = "narrow_tools"

    if harness_id:
        eff_harness = str(harness_id).strip().lower()
    elif is_cli:
        eff_harness = str(getattr(adapter, "default_harness_id", runtime_id))
    elif eff_layer == "bare_model":
        eff_harness = "none"
    else:
        eff_harness = str(getattr(adapter, "default_harness_id", runtime_id if eff_layer != "simple_tools" else "none"))

    return {
        "eval_layer": eff_layer,
        "tool_surface": eff_surface,
        "tool_protocol": eff_proto,
        "harness_id": eff_harness,
        "layer_preset": str(eff_preset).strip() if eff_preset else None,
    }


class OsirisPipeline:
    """Single orchestration entrypoint shared by CLI, Python API, and future UI/MCP layers."""

    def __init__(
        self,
        *,
        runs_dir: Path | str | None = None,
        index_db_path: Path | str = DEFAULT_INDEX_DB,
        resolver: EffectiveConfigResolver | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir) if runs_dir is not None else default_runs_dir()
        self.index_store = IndexStore(index_db_path)
        self.resolver = resolver or EffectiveConfigResolver(index_store=self.index_store)

    def _build_adapter(
        self,
        *,
        runtime_id: str,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        adapter_options: dict[str, Any] | None = None,
    ) -> Any:
        adapters = discover_runtime_adapters()
        cls = adapters.get(runtime_id)
        if cls is None:
            raise ValueError(f"Unknown runtime_id {runtime_id!r}. Available: {sorted(adapters)}")
        kwargs: dict[str, Any] = {
            "base_url": base_url,
            "model": model_id,
            "api_key": api_key,
            "api_key_env": api_key_env,
        }
        if adapter_options:
            kwargs.update({k: v for k, v in adapter_options.items() if v is not None})
        return cls(**kwargs)

    def _preflight_with_resolved(
        self,
        *,
        model_id: str,
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 1,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        adapter: Any | None = None,
        api_key: str | None = None,
        adapter_options: dict[str, Any] | None = None,
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        tool_protocol: str | None = None,
        harness_id: str | None = None,
        layer_preset: str | None = None,
        runtime_obs_override: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        hw = hardware or detect_hardware()
        pre_obs: dict[str, Any] = dict(runtime_obs_override) if isinstance(runtime_obs_override, dict) else {}
        probe_rt = adapter
        if probe_rt is None and runtime_id not in {"openai_compat"} and not runtime_id.endswith("_cli"):
            try:
                cand_rt = self._build_adapter(
                    runtime_id=runtime_id,
                    base_url=base_url,
                    model_id=model_id,
                    api_key=api_key,
                    api_key_env=api_key_env,
                    adapter_options=adapter_options,
                )
                if getattr(cand_rt, "supports_applied_config_probe", False):
                    probe_rt = cand_rt
            except Exception as exc:
                logger.debug("Skipping pre-resolve runtime probe for %r: %s", runtime_id, exc)
        if not pre_obs and probe_rt is not None and getattr(probe_rt, "supports_applied_config_probe", False):
            try:
                pre_obs = probe_rt.observe_runtime_config() or {}
            except Exception as exc:
                logger.debug("Pre-resolve observe_runtime_config failed for %r: %s", runtime_id, exc)
                pre_obs = {}

        resolved = self.resolver.resolve(
            model_id=model_id,
            runtime_id=runtime_id,
            role_id=role_id,
            base_url=base_url,
            hardware=hw,
            overrides=overrides,
            runtime_obs=pre_obs or None,
        )
        resolved_full = resolved.to_dict()
        runtime_managed_fit = False
        if mode == "strict" and not resolved.vram_fit.get("fits", True):
            runtime_managed_fit = detect_live_managed_fit(pre_obs)
        loaded_for_ctx: list[dict[str, Any]] = []
        for pid in list(probe_pack_ids or []):
            try:
                loaded_for_ctx.append(load_probe_pack(pid))
            except (FileNotFoundError, ValueError, OSError) as exc:
                logger.debug("Skipping pack %r during eval_context inference (preflight will report): %s", pid, exc)
        if not loaded_for_ctx:
            try:
                from osiris_bench.packs.registry import resolve_role_spec

                for pid in resolve_role_spec(role_id).get("probe_packs") or []:
                    loaded_for_ctx.append(load_probe_pack(pid))
            except (FileNotFoundError, ValueError, OSError) as exc:
                logger.debug("Skipping role %r packs during eval_context inference (preflight will report): %s", role_id, exc)
        eval_ctx = _infer_eval_context(
            runtime_id=runtime_id,
            adapter=probe_rt,
            adapter_options=adapter_options,
            packs=loaded_for_ctx,
            eval_layer=eval_layer,
            tool_surface=tool_surface,
            tool_protocol=tool_protocol,
            harness_id=harness_id,
            layer_preset=layer_preset,
        )
        dossier = run_preflight(
            PreflightRequest(
                model_id=model_id,
                runtime_id=runtime_id,
                role_id=role_id,
                mode=mode,
                base_url=base_url,
                settings=resolved.settings,
                vram_fit=resolved.vram_fit,
                hardware=hw,
                probe_pack_ids=list(probe_pack_ids or []),
                warmups=warmups,
                repetitions=repetitions,
                index_store=self.index_store,
                api_key_env=api_key_env,
                resolved_config=resolved_full,
                runtime_managed_fit=runtime_managed_fit,
                eval_layer=eval_ctx["eval_layer"],
                tool_surface=eval_ctx["tool_surface"],
                tool_protocol=eval_ctx["tool_protocol"],
                harness_id=eval_ctx["harness_id"],
                layer_preset=eval_ctx["layer_preset"],
            )
        )
        return dossier, resolved_full

    def preflight(
        self,
        *,
        model_id: str,
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 1,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        adapter: Any | None = None,
        api_key: str | None = None,
        adapter_options: dict[str, Any] | None = None,
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        tool_protocol: str | None = None,
        harness_id: str | None = None,
        layer_preset: str | None = None,
    ) -> dict[str, Any]:
        dossier, _ = self._preflight_with_resolved(
            model_id=model_id,
            runtime_id=runtime_id,
            role_id=role_id,
            mode=mode,
            base_url=base_url,
            overrides=overrides,
            probe_pack_ids=probe_pack_ids,
            warmups=warmups,
            repetitions=repetitions,
            hardware=hardware,
            api_key_env=api_key_env,
            adapter=adapter,
            api_key=api_key,
            adapter_options=adapter_options,
            eval_layer=eval_layer,
            tool_surface=tool_surface,
            tool_protocol=tool_protocol,
            harness_id=harness_id,
            layer_preset=layer_preset,
        )
        return dossier

    def run(
        self,
        *,
        model_id: str,
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 1,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        adapter: Any | None = None,
        adapter_options: dict[str, Any] | None = None,
        enforce_schema: str = "off",
        eval_layer: str | None = None,
        tool_surface: str | None = None,
        tool_protocol: str | None = None,
        harness_id: str | None = None,
        layer_preset: str | None = None,
        run_id: str | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run full preflight -> execution -> grading -> postflight -> receipt -> index flow."""
        effective_opts = dict(adapter_options or {})
        if layer_preset is not None and "layer_preset" not in effective_opts:
            effective_opts["layer_preset"] = layer_preset
        dossier, resolved_meta = self._preflight_with_resolved(
            model_id=model_id,
            runtime_id=runtime_id,
            role_id=role_id,
            mode=mode,
            base_url=base_url,
            overrides=overrides,
            probe_pack_ids=probe_pack_ids,
            warmups=warmups,
            repetitions=repetitions,
            hardware=hardware,
            api_key_env=api_key_env,
            adapter=adapter,
            api_key=api_key,
            adapter_options=effective_opts,
            eval_layer=eval_layer,
            tool_surface=tool_surface,
            tool_protocol=tool_protocol,
            harness_id=harness_id,
            layer_preset=layer_preset,
        )
        if dossier.get("status") != "PASS":
            return {"ok": False, "stage": "preflight", "dossier": dossier, "resolved_config": resolved_meta}

        rt = adapter or self._build_adapter(
            runtime_id=runtime_id,
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            api_key_env=api_key_env,
            adapter_options=effective_opts,
        )
        runtime_obs = rt.observe_runtime_config() or {}
        pack_refs = list(probe_pack_ids) if probe_pack_ids else list(dossier["probe_pack_ids"])
        packs = [load_probe_pack(pid) for pid in pack_refs]

        probe_results: list[dict[str, Any]] = []
        # Warmup requests excluded from steady-state TPS & accuracy.
        if warmups > 0 and packs and packs[0].get("probes"):
            w_probe = packs[0]["probes"][0]
            for w_idx in range(1, warmups + 1):
                w_res = rt.execute_request(dict(w_probe["input"]))
                probe_results.append(
                    {
                        "phase": "warmup",
                        "pack_id": packs[0]["pack_id"],
                        "probe_id": w_probe["probe_id"],
                        "rubric_sha256": w_probe["rubric_sha256"],
                        "repeat_index": w_idx,
                        "first_pass_ok": None,
                        "recovered_ok": None,
                        "detail": "warmup_excluded",
                        "finish_reason": w_res.finish_reason,
                        "prompt_tokens": w_res.prompt_tokens,
                        "completion_tokens": w_res.completion_tokens,
                        "ttft_ms": w_res.ttft_ms,
                        "total_ms": w_res.total_ms,
                        "prefill_tps": w_res.prefill_tps,
                        "decode_tps": w_res.decode_tps,
                        "cost_usd": getattr(w_res, "cost_usd", None),
                        "api_duration_ms": getattr(w_res, "api_duration_ms", None),
                        "metadata": getattr(w_res, "metadata", {}) or {},
                        "error": w_res.error,
                    }
                )

        # Measured repetitions
        for rep_idx in range(1, max(1, repetitions) + 1):
            for pack in packs:
                for probe in pack.get("probes") or []:
                    payload = dict(probe["input"])
                    had_native_rf = bool(payload.get("response_format"))
                    schema_obj = (probe.get("rubric") or {}).get("schema")
                    if had_native_rf:
                        schema_mode = "native_response_format"
                    elif enforce_schema == "auto" and isinstance(schema_obj, dict):
                        payload["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {"name": probe["probe_id"], "schema": schema_obj, "strict": True},
                        }
                        schema_mode = "injected_response_format"
                    else:
                        schema_mode = "prompt_only"
                    if isinstance(probe.get("tool_loop"), dict):
                        loop_out = run_tool_loop(rt, probe, base_payload=payload)
                        if loop_out.error:
                            first_ok, rec_ok, detail = False, False, f"runtime_error:{loop_out.error}"
                        else:
                            first_ok, first_detail = grade_probe(
                                grader=str(probe["grader"]),
                                rubric=dict(probe["rubric"]),
                                content=loop_out.first_turn_content,
                                tool_calls=loop_out.first_turn_tool_calls,
                            )
                            rec_ok, detail = grade_probe(
                                grader=str(probe["grader"]),
                                rubric=dict(probe["rubric"]),
                                content=loop_out.final_content,
                                tool_calls=loop_out.final_tool_calls,
                            )
                            if first_ok and not rec_ok:
                                rec_ok = False
                            if not first_ok and rec_ok:
                                detail = f"recovered_after_{loop_out.turns}_turns: {detail} (turn1={first_detail})"
                        meta = {
                            "schema_enforcement_mode": schema_mode,
                            "tool_loop_turns": loop_out.turns,
                            "interventions": loop_out.interventions,
                        }
                        probe_results.append(
                            {
                                "phase": "warm",
                                "pack_id": pack["pack_id"],
                                "probe_id": probe["probe_id"],
                                "rubric_sha256": probe["rubric_sha256"],
                                "repeat_index": rep_idx,
                                "first_pass_ok": first_ok,
                                "recovered_ok": rec_ok,
                                "detail": detail,
                                "finish_reason": loop_out.finish_reason,
                                "prompt_tokens": loop_out.prompt_tokens,
                                "completion_tokens": loop_out.completion_tokens,
                                "ttft_ms": loop_out.ttft_ms,
                                "total_ms": loop_out.total_ms,
                                "prefill_tps": loop_out.prefill_tps,
                                "decode_tps": loop_out.decode_tps,
                                "cost_usd": loop_out.cost_usd,
                                "api_duration_ms": loop_out.api_duration_ms,
                                "metadata": meta,
                                "error": loop_out.error,
                            }
                        )
                        continue
                    res = rt.execute_request(payload)
                    if res.error:
                        ok, detail = False, f"runtime_error:{res.error}"
                    else:
                        ok, detail = grade_probe(
                            grader=str(probe["grader"]),
                            rubric=dict(probe["rubric"]),
                            content=res.content,
                            tool_calls=res.tool_calls,
                        )
                    meta = dict(getattr(res, "metadata", {}) or {})
                    meta.setdefault("schema_enforcement_mode", schema_mode)
                    probe_results.append(
                        {
                            "phase": "warm",
                            "pack_id": pack["pack_id"],
                            "probe_id": probe["probe_id"],
                            "rubric_sha256": probe["rubric_sha256"],
                            "repeat_index": rep_idx,
                            "first_pass_ok": ok,
                            "recovered_ok": ok,
                            "detail": detail,
                            "finish_reason": res.finish_reason,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "ttft_ms": res.ttft_ms,
                            "total_ms": res.total_ms,
                            "prefill_tps": res.prefill_tps,
                            "decode_tps": res.decode_tps,
                            "cost_usd": getattr(res, "cost_usd", None),
                            "api_duration_ms": getattr(res, "api_duration_ms", None),
                            "metadata": meta,
                            "error": res.error,
                        }
                    )

        # Re-observe after warmup/measured requests for lazy-loading runtimes
        # whose live config endpoints are unavailable before the first request.
        has_live_obs = bool(
            runtime_obs.get("props")
            or runtime_obs.get("server_props")
            or runtime_obs.get("argv")
            or runtime_obs.get("slots")
            or runtime_obs.get("server_slots")
        )
        if not has_live_obs:
            refreshed_obs = rt.observe_runtime_config() or {}
            if (
                refreshed_obs.get("props")
                or refreshed_obs.get("server_props")
                or refreshed_obs.get("argv")
                or refreshed_obs.get("slots")
                or refreshed_obs.get("server_slots")
                or not runtime_obs
            ):
                runtime_obs = refreshed_obs

        had_runtime_declared = any(
            isinstance(v, dict) and v.get("source") == "runtime_declared"
            for v in (resolved_meta.get("provenance") or {}).values()
        )
        if not had_runtime_declared and extract_runtime_declared_settings(runtime_obs):
            refreshed_dossier, refreshed_meta = self._preflight_with_resolved(
                model_id=model_id,
                runtime_id=runtime_id,
                role_id=role_id,
                mode=mode,
                base_url=base_url,
                overrides=overrides,
                probe_pack_ids=probe_pack_ids,
                warmups=warmups,
                repetitions=repetitions,
                hardware=hardware,
                api_key_env=api_key_env,
                adapter=rt,
                api_key=api_key,
                adapter_options=effective_opts,
                eval_layer=eval_layer,
                tool_surface=tool_surface,
                tool_protocol=tool_protocol,
                harness_id=harness_id,
                layer_preset=layer_preset,
                runtime_obs_override=runtime_obs,
            )
            if refreshed_dossier.get("status") == "PASS":
                dossier = refreshed_dossier
                resolved_meta = refreshed_meta

        verdict = verify_postflight(
            dossier=dossier,
            probe_results=probe_results,
            runtime_obs=runtime_obs,
            telemetry={},
        )
        remediation = propose_remediation(
            settings=dossier["target"]["settings"],
            postflight_verdict=verdict,
            probe_results=probe_results,
        )

        effective_run_id = run_id or f"{utc_stamp()}-{safe_id(model_id)}-{safe_id(role_id)}"
        run_dir = output_dir or (self.runs_dir / effective_run_id)
        receipt_paths = write_receipt_bundle(
            run_dir=run_dir,
            run_id=effective_run_id,
            dossier=dossier,
            probe_results=probe_results,
            postflight_verdict=verdict,
            runtime_obs=runtime_obs,
        )
        self.index_store.index_run_dir(run_dir)

        return {
            "ok": verdict.get("verdict") != "FAILED",
            "run_id": effective_run_id,
            "verdict": verdict,
            "remediation": remediation,
            "receipt_paths": receipt_paths,
            "resolved_config": resolved_meta,
            "eval_context": dossier.get("target", {}).get("eval_context") or {},
        }

    def ablate(
        self,
        *,
        model_id: str,
        conditions: list[dict[str, Any]],
        runtime_id: str = "openai_compat",
        role_id: str = "router_triage",
        mode: str = "remote",
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        overrides: dict[str, Any] | None = None,
        probe_pack_ids: list[str] | None = None,
        warmups: int = 0,
        repetitions: int = 1,
        hardware: dict[str, Any] | None = None,
        adapter_factory: Any | None = None,
        enforce_schema: str = "off",
        run_prefix: str | None = None,
    ) -> dict[str, Any]:
        """Run the same (model, hardware, settings, pack_set) across ordered layer conditions.

        First condition is treated as baseline; each subsequent condition gets a paired
        per-probe delta matrix quantifying harness/tool lift vs. tax.
        """
        if len(conditions) < 2:
            raise ValueError("ablate requires at least 2 conditions (baseline + candidate)")
        prefix = run_prefix or f"abl-{utc_stamp()}-{safe_id(model_id)[:24]}"
        run_summaries: list[dict[str, Any]] = []
        indexed_records: list[dict[str, Any]] = []

        for idx, cond in enumerate(conditions):
            label = safe_id(str(cond.get("label") or f"c{idx}"))
            cond_runtime = str(cond.get("runtime_id") or runtime_id)
            cond_mode = str(cond.get("mode") or mode)
            cond_opts = dict(cond.get("adapter_options") or {})
            if cond.get("layer_preset") is not None:
                cond_opts["layer_preset"] = cond["layer_preset"]
            cond_adapter = adapter_factory(cond) if callable(adapter_factory) else cond.get("adapter")
            rid = f"{prefix}-{idx}-{label}"
            res = self.run(
                model_id=model_id,
                runtime_id=cond_runtime,
                role_id=role_id,
                mode=cond_mode,
                base_url=str(cond.get("base_url") or base_url),
                api_key=api_key,
                api_key_env=api_key_env,
                overrides=overrides,
                probe_pack_ids=probe_pack_ids,
                warmups=warmups,
                repetitions=repetitions,
                hardware=hardware,
                adapter=cond_adapter,
                adapter_options=cond_opts,
                enforce_schema=enforce_schema,
                eval_layer=cond.get("eval_layer"),
                tool_surface=cond.get("tool_surface"),
                tool_protocol=cond.get("tool_protocol"),
                harness_id=cond.get("harness_id"),
                layer_preset=cond.get("layer_preset"),
                run_id=rid,
            )
            run_summaries.append(
                {
                    "label": label,
                    "run_id": rid,
                    "ok": bool(res.get("ok")),
                    "verdict": (res.get("verdict") or {}).get("verdict") if isinstance(res.get("verdict"), dict) else None,
                    "eval_context": res.get("eval_context") or {},
                    "stage": res.get("stage"),
                }
            )
            if res.get("stage") != "preflight":
                found = [r for r in self.index_store.list_runs() if r.get("run_id") == rid]
                if found:
                    indexed_records.append(found[0])
                else:
                    indexed_records.append({"run_id": rid, "samples": []})
            else:
                indexed_records.append({"run_id": rid, "samples": []})

        baseline_rec = indexed_records[0]
        comparisons = [
            {
                "baseline_label": run_summaries[0]["label"],
                "candidate_label": run_summaries[i]["label"],
                **compute_paired_ablation(baseline_rec, indexed_records[i]),
            }
            for i in range(1, len(indexed_records))
        ]
        return {
            "schema_version": SCHEMA_ABLATION,
            "model_id": model_id,
            "role_id": role_id,
            "repetitions": repetitions,
            "conditions": run_summaries,
            "comparisons": comparisons,
            "ok": all(c["ok"] for c in run_summaries),
        }
