"""End-to-end Osiris Bench pipeline orchestrator (preflight -> run -> grade -> postflight -> receipt -> index)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from osiris_bench.config.resolver import EffectiveConfigResolver
from osiris_bench.constants import safe_id, utc_stamp
from osiris_bench.gates.postflight import verify_postflight
from osiris_bench.gates.preflight import PreflightRequest, detect_live_managed_fit, run_preflight
from osiris_bench.gates.remediation import propose_remediation
from osiris_bench.hardware.probe import detect_hardware
from osiris_bench.packs.registry import load_probe_pack
from osiris_bench.plugins import discover_runtime_adapters
from osiris_bench.receipts.bundle import write_receipt_bundle
from osiris_bench.scoring.graders import grade_probe
from osiris_bench.store.index import DEFAULT_INDEX_DB, IndexStore


class OsirisPipeline:
    """Single orchestration entrypoint shared by CLI, Python API, and future UI/MCP layers."""

    def __init__(
        self,
        *,
        runs_dir: Path | str = Path("runs"),
        index_db_path: Path | str = DEFAULT_INDEX_DB,
        resolver: EffectiveConfigResolver | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir)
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
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        hw = hardware or detect_hardware()
        resolved = self.resolver.resolve(
            model_id=model_id,
            runtime_id=runtime_id,
            role_id=role_id,
            base_url=base_url,
            hardware=hw,
            overrides=overrides,
        )
        resolved_full = resolved.to_dict()
        runtime_managed_fit = False
        if mode == "strict" and not resolved.vram_fit.get("fits", True):
            try:
                probe_rt = adapter or self._build_adapter(
                    runtime_id=runtime_id,
                    base_url=base_url,
                    model_id=model_id,
                    api_key=api_key,
                    api_key_env=api_key_env,
                    adapter_options=adapter_options,
                )
                if getattr(probe_rt, "supports_applied_config_probe", False):
                    obs = probe_rt.observe_runtime_config() or {}
                    runtime_managed_fit = detect_live_managed_fit(obs)
            except Exception:
                runtime_managed_fit = False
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
        run_id: str | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run full preflight -> execution -> grading -> postflight -> receipt -> index flow."""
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
            adapter_options=adapter_options,
        )
        if dossier.get("status") != "PASS":
            return {"ok": False, "stage": "preflight", "dossier": dossier, "resolved_config": resolved_meta}

        rt = adapter or self._build_adapter(
            runtime_id=runtime_id,
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            api_key_env=api_key_env,
            adapter_options=adapter_options,
        )
        runtime_obs = rt.observe_runtime_config() or {}
        packs = [load_probe_pack(pid) for pid in dossier["probe_pack_ids"]]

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
        }
