"""Command-line interface for Osiris Bench (`osiris`)."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

from osiris_bench.config.schema import (
    DEFAULT_CONFIG_PATH,
    build_default_config,
    load_config,
    load_matrix_spec,
    write_config,
)
from osiris_bench.constants import (
    DEFAULT_NUDGE_POLICY,
    DEFAULT_NUDGE_RETRIES,
    SUPPORTED_GRADERS,
    SUPPORTED_MODALITIES,
    __version__,
)
from osiris_bench.explorer.builder import DEFAULT_HTML_OUT, render_explorer_html
from osiris_bench.packs.registry import (
    list_probe_packs,
    load_roles,
    load_suites,
    resolve_suite_packs,
    verify_probe_packs,
)
from osiris_bench.pipeline import OsirisPipeline
from osiris_bench.plugins import discover_runtime_adapters
from osiris_bench.receipts.verify import verify_receipt_bundle
from osiris_bench.scoring.calibration import calibrate_runs
from osiris_bench.store.index import DEFAULT_INDEX_DB, DEFAULT_RUNS_DIR, IndexStore, default_runs_dir


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2))


def _render_compare_markdown(cmp_res: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Osiris Stratified Run Comparison",
        "",
        f"- Groups: `{cmp_res.get('group_count', 0)}`",
        f"- Allow mixed layers: `{bool(cmp_res.get('allow_mixed_layers'))}`",
        "",
    ]
    for g in cmp_res.get("groups") or []:
        title = (
            f"## {','.join(g.get('pack_ids') or ['pack'])} · "
            f"`{g.get('eval_layer')}` / `{g.get('harness_id')}` / "
            f"`{g.get('harness_version')}` · nudge=`{g.get('nudge_policy')}:{g.get('nudge_retries_max')}`"
            f" · profile=`{g.get('config_profile_id') or 'unprofiled'}`"
        )
        lines.append(title)
        for adv in g.get("advisories") or []:
            lines.append(f"> Warning: {adv}")
        lines.append("")
        lines.append(
            "| Run ID | Model | Acc (1st) | Resolved | Lift | Nudges (mean) | Nudge tok | Mean TTC | TPS | Cost (USD) | Verdict |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in g.get("runs") or []:
            def _fmt(val: Any, fmt: str = ".4f") -> str:
                return format(float(val), fmt) if isinstance(val, (int, float)) and not isinstance(val, bool) else "—"
            cost_val = r.get("cost_usd")
            cost_str = (
                f"${float(cost_val):.4f}"
                if isinstance(cost_val, (int, float)) and not isinstance(cost_val, bool)
                else "—"
            )
            lines.append(
                f"| `{r.get('run_id')}` | `{r.get('model_id')}` | {_fmt(r.get('pass_rate'))} | "
                f"{_fmt(r.get('resolved_accuracy'))} | {_fmt(r.get('nudge_lift'))} | "
                f"{_fmt(r.get('mean_nudges'), '.3f')} | {r.get('nudge_tokens_total') if r.get('nudge_tokens_total') is not None else '—'} | "
                f"{_fmt(r.get('ttc_ms_mean'), '.1f')} ms | {_fmt(r.get('avg_decode_tps'), '.2f')} | {cost_str} | `{r.get('verdict')}` |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _parse_kv_options(pairs: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"Expected key=value option, got {item!r}")
        k, v = item.split("=", 1)
        key = k.strip()
        val_s = v.strip()
        if not key:
            raise ValueError(f"Empty key in option {item!r}")
        if val_s.lower() == "true":
            out[key] = True
        elif val_s.lower() == "false":
            out[key] = False
        else:
            out[key] = val_s
    return out


def _parse_condition_spec(raw: str) -> dict[str, Any]:
    """Parse 'label:eval_layer=bare_model,layer_preset=benchmark_raw' into a condition dict."""
    if ":" in raw:
        label, rest = raw.split(":", 1)
    else:
        label, rest = raw, ""
    cond: dict[str, Any] = {"label": label.strip()}
    if rest.strip():
        cond.update(_parse_kv_options([p.strip() for p in rest.split(",") if p.strip()]))
    return cond


def _build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for attr in ("ctx_size", "batch_size", "ubatch_size", "cache_type_k", "cache_type_v", "parallel", "n_gpu_layers"):
        val = getattr(args, attr, None)
        if val is not None:
            overrides[attr] = val
    if getattr(args, "flash_attn", None) is not None:
        overrides["flash_attn"] = bool(args.flash_attn)
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="osiris",
        description="Fail-closed, receipt-backed LLM benchmarking suite.",
    )
    parser.add_argument("--version", action="version", version=f"osiris-bench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Auto-detect local hardware and write osiris.yaml.")
    p_init.add_argument("--output", type=Path, default=DEFAULT_CONFIG_PATH)
    p_init.add_argument("--runtime", default="openai_compat")
    p_init.add_argument("--base-url", default="http://127.0.0.1:8080/v1")

    sub.add_parser("list-registry", help="List built-in runtimes, roles, graders, and probe packs.")

    for name, help_text in (
        ("preflight", "Run 0-GPU 6-axis preflight review without sending inference prompts."),
        ("run", "Run preflight, probes, deterministic grading, postflight, receipt emission, and indexing."),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--model", required=True)
        sp.add_argument("--runtime", default=None)
        sp.add_argument("--base-url", default=None)
        sp.add_argument("--api-key-env", default="OPENAI_API_KEY")
        sp.add_argument("--effort", default=None, help="Reasoning effort level for CLI harness adapters (e.g. low, medium, high).")
        sp.add_argument("--max-budget-usd", type=float, default=None, help="Optional per-request spend ceiling for CLI adapters supporting it.")
        sp.add_argument("--cli-bin", default=None, help="Override CLI binary path/name for CLI harness adapters.")
        sp.add_argument("--bare", action="store_true", default=False, help="Use --bare API-key-only isolation mode on CLI adapters (disables OAuth).")
        sp.add_argument("--role", default="router_triage")
        sp.add_argument("--mode", choices=["strict", "remote"], default=None)
        sp.add_argument("--pack", action="append", dest="packs", default=None)
        sp.add_argument("--suite", default=None, help="Named pack suite from suites.yaml (smoke, core, hard, frontier, full_v2).")
        sp.add_argument("--tier", action="append", dest="tiers", default=None, help="Select all packs matching target tier(s) (e.g. T1, T2, T3).")
        sp.add_argument("--enforce-schema", choices=["off", "auto"], default="off", help="Inject rubric.schema as input.response_format when missing.")
        sp.add_argument("--eval-layer", default=None, help="Evaluation layer (bare_model, prompt_wrapped, simple_tools, hooked_runtime, agent_harness).")
        sp.add_argument("--tool-surface", default=None, help="Tool surface (none, single_cli, narrow_tools, full_mcp, custom).")
        sp.add_argument("--tool-protocol", default=None, help="Tool protocol (none, native_tool_call, prompt_emulated_tool_call, live_tool_loop).")
        sp.add_argument("--harness-id", default=None, help="Harness identifier (e.g. none, claude_cli, hook_bridge).")
        sp.add_argument("--layer-preset", default=None, help="Optional middleware/gateway layer preset passed to adapter.")
        sp.add_argument(
            "--nudge-policy",
            choices=["none", "grader_error_retry", "auto_on_recoverable"],
            default=DEFAULT_NUDGE_POLICY,
            help="Nudge retry policy (default: auto_on_recoverable; use 'none' for pure single-turn latency sweeps).",
        )
        sp.add_argument(
            "--nudge-retries",
            type=int,
            default=DEFAULT_NUDGE_RETRIES,
            help="Max deterministic nudge retries when nudge policy is enabled (default: 2; orthogonal to eval_layer).",
        )
        sp.add_argument(
            "--nudge-feedback-level",
            choices=["L1_blind_retry", "L2_syntax_only", "L3_diagnostic_verifier"],
            default=None,
            help="Feedback information tier for retry prompts (L4_oracle_leak is prohibited).",
        )
        sp.add_argument(
            "--nudge-feedback-schedule",
            default=None,
            help=(
                "Optional comma-separated per-attempt escalating feedback tiers "
                "(e.g. L1_blind_retry,L3_diagnostic_verifier). Last tier repeats if retries exceed length; "
                "L4_oracle_leak is rejected fail-closed."
            ),
        )
        if name == "run":
            sp.add_argument(
                "--run-pushback",
                action="store_true",
                default=False,
                help="Run blind pushback firmness Turn 2 on already-passing probes with pushback_prompt.",
            )
        sp.add_argument("--adapter-option", action="append", dest="adapter_options", default=None, help="Extra runtime adapter key=value option (repeatable).")
        sp.add_argument("--warmups", type=int, default=1)
        sp.add_argument("--repetitions", type=int, default=1)
        sp.add_argument("--ctx-size", type=int, default=None)
        sp.add_argument("--batch-size", type=int, default=None)
        sp.add_argument("--ubatch-size", type=int, default=None)
        sp.add_argument("--cache-type-k", default=None)
        sp.add_argument("--cache-type-v", default=None)
        sp.add_argument("--parallel", type=int, default=None)
        sp.add_argument("--n-gpu-layers", type=int, default=None)
        sp.add_argument("--flash-attn", action="store_true", default=None)
        sp.add_argument("--runs-dir", type=Path, default=None)
        sp.add_argument("--index-db", type=Path, default=None)
        sp.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
        if name == "run":
            sp.add_argument("--run-id", default=None)
            sp.add_argument("--output-dir", type=Path, default=None)
            sp.add_argument("--turn1-from", type=Path, default=None, help="Reload frozen Turn-1 responses from a saved run directory's quality-samples/*.json.")

    p_verify = sub.add_parser("verify", help="Verify an existing receipt bundle directory offline.")
    p_verify.add_argument("run_dir", type=Path)

    p_packs = sub.add_parser("packs", help="Inspect and verify declarative probe packs.")
    packs_sub = p_packs.add_subparsers(dest="packs_cmd", required=True)
    p_pver = packs_sub.add_parser(
        "verify",
        help="Verify probe pack schemas, rubric SHA-256, max_tokens hygiene, and self_test fixtures (0-GPU).",
    )
    p_pver.add_argument("targets", nargs="*", help="Pack IDs, JSON paths, or directories (defaults to all builtin/plugin packs).")
    p_pver.add_argument("--require-self-test", action="store_true", default=False, help="Fail if any probe lacks self_test {gold, wrong}.")
    p_pver.add_argument(
        "--allow-hardcoded-max-tokens",
        action="store_true",
        default=False,
        help="Do not fail on hardcoded max_tokens for non-budget_constrained probes.",
    )

    p_match = sub.add_parser("match-role", help="Find highest-ranked VERIFIED run matching a role.")
    p_match.add_argument("--role", required=True)
    p_match.add_argument("--hardware-signature", default=None)
    p_match.add_argument("--eval-layer", default="bare_model", help="Filter by eval_layer (default: bare_model; pass 'any' to inspect all).")
    p_match.add_argument("--allow-legacy-unspecified", action="store_true", default=False, help="Include pre-v0.4 unspecified runs when matching bare_model.")
    p_match.add_argument(
        "--include-observed",
        action="store_true",
        default=False,
        help="Also include OBSERVED_UNVERIFIED_RUNTIME (remote/CLI) runs in ranking (never marked promotion-eligible).",
    )
    p_match.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)

    p_index = sub.add_parser("index", help="Manage the rebuildable osiris.sqlite3 index.")
    idx_sub = p_index.add_subparsers(dest="index_cmd", required=True)
    p_reb = idx_sub.add_parser("rebuild", help="Rebuild index DB from immutable receipt directories.")
    p_reb.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p_reb.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)

    p_rep = sub.add_parser("report", help="Build the static interactive HTML explorer.")
    p_rep.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)
    p_rep.add_argument("--runs-dir", type=Path, default=None, help="Optional runs directory containing calibration/ablation receipts.")
    p_rep.add_argument("--output", type=Path, default=DEFAULT_HTML_OUT)
    p_rep.add_argument("--open", action="store_true", dest="open_browser")

    p_cal = sub.add_parser("calibrate", help="Compute empirical probe discrimination and effort stats from indexed runs.")
    p_cal.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)
    p_cal.add_argument("--output", type=Path, default=None, help="Optional path to write calibration.json sidecar.")

    p_cmp = sub.add_parser("compare", help="Compare runs sharing the exact same pack_set_hash and eval layer with 95%% Wilson CIs.")
    p_cmp.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)
    p_cmp.add_argument("--pack-set-hash", default=None)
    p_cmp.add_argument("--eval-layer", default=None, help="Filter to a single eval_layer.")
    p_cmp.add_argument("--tool-surface", default=None, help="Filter to a single tool_surface.")
    p_cmp.add_argument("--nudge-policy", default=None, help="Filter to a single nudge_policy.")
    p_cmp.add_argument("--config-profile", default=None, help="Filter to a single config_profile_id.")
    p_cmp.add_argument("--format", choices=["json", "markdown"], default="json", help="Output format for compare results.")
    p_cmp.add_argument("--allow-mixed-layers", action="store_true", default=False, help="Pool different layers together with a confounding warning.")
    p_cmp.add_argument("--exclude-failed", action="store_true", default=False)

    p_abl = sub.add_parser("ablate", help="Run paired controlled ablation across ordered layer conditions on the same model and packs.")
    p_abl.add_argument("--model", default=None, help="Model ID (required unless specified in --matrix).")
    p_abl.add_argument("--runtime", default=None)
    p_abl.add_argument("--base-url", default=None)
    p_abl.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_abl.add_argument("--role", default=None)
    p_abl.add_argument("--mode", choices=["strict", "remote"], default=None)
    p_abl.add_argument("--pack", action="append", dest="packs", default=None)
    p_abl.add_argument("--suite", default=None)
    p_abl.add_argument("--tier", action="append", dest="tiers", default=None)
    p_abl.add_argument("--condition", action="append", dest="conditions", default=None, help="Condition spec: label:k=v,k=v (repeatable; first is baseline).")
    p_abl.add_argument("--matrix", type=Path, default=None, help="Path to an osiris-matrix/v1 YAML/JSON file.")
    p_abl.add_argument("--enforce-schema", choices=["off", "auto"], default=None)
    p_abl.add_argument("--warmups", type=int, default=None)
    p_abl.add_argument("--repetitions", type=int, default=None)
    p_abl.add_argument("--ctx-size", type=int, default=None)
    p_abl.add_argument("--batch-size", type=int, default=None)
    p_abl.add_argument("--ubatch-size", type=int, default=None)
    p_abl.add_argument("--cache-type-k", default=None)
    p_abl.add_argument("--cache-type-v", default=None)
    p_abl.add_argument("--parallel", type=int, default=None)
    p_abl.add_argument("--n-gpu-layers", type=int, default=None)
    p_abl.add_argument("--flash-attn", action="store_true", default=None)
    p_abl.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p_abl.add_argument("--index-db", type=Path, default=DEFAULT_INDEX_DB)
    p_abl.add_argument("--run-prefix", default=None)
    p_abl.add_argument("--turn1-from", type=Path, default=None, help="Reload frozen Turn-1 responses from a saved run directory's quality-samples/*.json.")
    p_abl.add_argument("--allow-setting-skew", action="store_true", default=False, help="Downgrade runtime_contract mismatches to explicit warnings.")
    p_abl.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.command == "init":
        cfg = build_default_config(base_url=args.base_url, runtime=args.runtime)
        path = write_config(cfg, args.output)
        _print_json({"ok": True, "config_path": str(path), "hardware": cfg["hardware"]})
        return 0

    if args.command == "list-registry":
        adapters = discover_runtime_adapters()
        cli_runtimes: dict[str, Any] = {}
        for name, cls in sorted(adapters.items()):
            if getattr(cls, "runtime_kind", None) == "cli_harness":
                try:
                    inst = cls()
                    cli_runtimes[name] = {
                        "cli_bin": getattr(inst, "cli_bin", ""),
                        "available": bool(inst.resolve_binary()),
                    }
                except Exception as exc:
                    cli_runtimes[name] = {"available": False, "error": str(exc)}
        roles = load_roles()
        role_details = {
            rid: {
                "label": str(raw.get("label") or rid),
                "description": str(raw.get("description") or ""),
                "modality": str(raw.get("modality") or "text"),
                "required_capabilities": list(raw.get("required_capabilities") or []),
                "min_vram_gib": float(raw.get("min_vram_gib") or 0.0),
                "slas": dict(raw.get("slas") or {}),
                "probe_packs": list(raw.get("probe_packs") or []),
            }
            for rid, raw in sorted(roles.items())
        }
        suites_cfg = load_suites()
        _print_json(
            {
                "runtimes": sorted(adapters.keys()),
                "cli_runtimes": cli_runtimes,
                "modalities": sorted(SUPPORTED_MODALITIES),
                "graders": sorted(SUPPORTED_GRADERS),
                "roles": sorted(roles.keys()),
                "role_details": role_details,
                "tiers": suites_cfg.get("tiers") or {},
                "capability_axes": suites_cfg.get("capability_axes") or {},
                "suites": suites_cfg.get("suites") or {},
                "probe_packs": list_probe_packs(),
            }
        )
        return 0

    if args.command in {"preflight", "run"}:
        cfg = load_config(args.config)
        defaults = cfg.get("defaults") or {}
        runtime_id = args.runtime or str(defaults.get("runtime") or "openai_compat")
        base_url = args.base_url or str(defaults.get("base_url") or "http://127.0.0.1:8080/v1")
        default_mode = "remote" if (runtime_id == "openai_compat" or runtime_id.endswith("_cli")) else "strict"
        mode = args.mode or str(defaults.get("mode") or default_mode)
        runs_dir = args.runs_dir or Path(str(defaults.get("runs_dir") or default_runs_dir()))
        index_db = args.index_db or Path(str(defaults.get("index_db") or DEFAULT_INDEX_DB))
        overrides = {**(cfg.get("overrides") or {}), **_build_overrides(args)}
        adapter_options = {
            "effort": args.effort,
            "max_budget_usd": args.max_budget_usd,
            "cli_bin": args.cli_bin,
            "bare": True if args.bare else None,
            **_parse_kv_options(args.adapter_options),
        }
        if args.layer_preset is not None:
            adapter_options["layer_preset"] = args.layer_preset

        selected_packs = list(args.packs or [])
        if args.suite or args.tiers:
            for pid in resolve_suite_packs(suite_id=args.suite, tiers=args.tiers):
                if pid not in selected_packs:
                    selected_packs.append(pid)
        effective_packs = selected_packs or None

        pipe = OsirisPipeline(runs_dir=runs_dir, index_db_path=index_db)
        if args.command == "preflight":
            dossier = pipe.preflight(
                model_id=args.model,
                runtime_id=runtime_id,
                role_id=args.role,
                mode=mode,
                base_url=base_url,
                overrides=overrides,
                probe_pack_ids=effective_packs,
                warmups=args.warmups,
                repetitions=args.repetitions,
                api_key_env=args.api_key_env,
                adapter_options=adapter_options,
                eval_layer=args.eval_layer,
                tool_surface=args.tool_surface,
                tool_protocol=args.tool_protocol,
                harness_id=args.harness_id,
                layer_preset=args.layer_preset,
                nudge_policy=args.nudge_policy,
                nudge_retries=args.nudge_retries,
                nudge_feedback_level=args.nudge_feedback_level,
                nudge_feedback_schedule=args.nudge_feedback_schedule,
            )
            _print_json(dossier)
            return 0 if dossier.get("status") == "PASS" else 2

        result = pipe.run(
            model_id=args.model,
            runtime_id=runtime_id,
            role_id=args.role,
            mode=mode,
            base_url=base_url,
            api_key_env=args.api_key_env,
            overrides=overrides,
            probe_pack_ids=effective_packs,
            warmups=args.warmups,
            repetitions=args.repetitions,
            adapter_options=adapter_options,
            enforce_schema=args.enforce_schema,
            eval_layer=args.eval_layer,
            tool_surface=args.tool_surface,
            tool_protocol=args.tool_protocol,
            harness_id=args.harness_id,
            layer_preset=args.layer_preset,
            nudge_policy=args.nudge_policy,
            nudge_retries=args.nudge_retries,
            nudge_feedback_level=args.nudge_feedback_level,
            nudge_feedback_schedule=args.nudge_feedback_schedule,
            run_pushback=bool(args.run_pushback),
            run_id=args.run_id,
            output_dir=args.output_dir,
            turn1_snapshot_dir=args.turn1_from,
        )
        _print_json(result)
        return 0 if result.get("ok") else 1

    if args.command == "verify":
        res = verify_receipt_bundle(args.run_dir)
        _print_json(res)
        return 0 if res.get("ok") else 1

    if args.command == "packs" and args.packs_cmd == "verify":
        res = verify_probe_packs(
            args.targets or None,
            require_self_test=bool(args.require_self_test),
            strict_max_tokens=not bool(args.allow_hardcoded_max_tokens),
        )
        _print_json(res)
        return 0 if res.get("ok") else 1

    if args.command == "match-role":
        store = IndexStore(args.index_db)
        res = store.match_role(
            args.role,
            hardware_signature=args.hardware_signature,
            include_observed=bool(args.include_observed),
            eval_layer=args.eval_layer,
            allow_legacy_unspecified=bool(args.allow_legacy_unspecified),
        )
        _print_json(res)
        return 0 if res.get("status") in {"MATCHED", "MATCHED_OBSERVED"} else 1

    if args.command == "index" and args.index_cmd == "rebuild":
        store = IndexStore(args.index_db)
        count = store.rebuild_from_runs_dir(args.runs_dir)
        _print_json({"ok": True, "indexed_runs": count, "index_db": str(args.index_db)})
        return 0

    if args.command == "report":
        out = render_explorer_html(index_db_path=args.index_db, output_path=args.output, runs_dir=args.runs_dir)
        if args.open_browser:
            webbrowser.open(out.as_uri())
        _print_json({"ok": True, "report_path": str(out)})
        return 0

    if args.command == "calibrate":
        store = IndexStore(args.index_db)
        report = calibrate_runs(store.list_runs())
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _print_json(report)
        return 0

    if args.command == "compare":
        store = IndexStore(args.index_db)
        cmp_res = store.compare_runs(
            pack_set_hash=args.pack_set_hash,
            include_failed=not bool(args.exclude_failed),
            allow_mixed_layers=bool(args.allow_mixed_layers),
            eval_layer=args.eval_layer,
            tool_surface=args.tool_surface,
            nudge_policy=args.nudge_policy,
            config_profile_id=args.config_profile,
        )
        if args.format == "markdown":
            print(_render_compare_markdown(cmp_res), end="")
        else:
            _print_json(cmp_res)
        return 0

    if args.command == "ablate":
        matrix_spec: dict[str, Any] = {}
        if args.matrix is not None:
            matrix_spec = load_matrix_spec(args.matrix, known_roles=set(load_roles().keys()))
        if not args.conditions and not matrix_spec:
            parser.error("ablate requires --condition (at least 2) or --matrix")
        model_id = args.model or matrix_spec.get("model_id")
        if not model_id:
            parser.error("ablate requires --model or matrix.model_id")
        runtime_id = args.runtime or str(matrix_spec.get("runtime_id") or "openai_compat")
        base_url = args.base_url or str(matrix_spec.get("base_url") or "http://127.0.0.1:8080/v1")
        role_id = args.role or str(matrix_spec.get("role_id") or "router_triage")
        mode = args.mode or str(matrix_spec.get("mode") or "remote")
        enforce_schema = args.enforce_schema or str(matrix_spec.get("enforce_schema") or "off")
        warmups = args.warmups if args.warmups is not None else int(matrix_spec.get("warmups") or 0)
        repetitions = args.repetitions if args.repetitions is not None else int(matrix_spec.get("repetitions") or 1)
        selected_packs = list(args.packs or matrix_spec.get("packs") or [])
        suite_id = args.suite or matrix_spec.get("suite")
        if suite_id or args.tiers:
            for pid in resolve_suite_packs(suite_id=suite_id, tiers=args.tiers):
                if pid not in selected_packs:
                    selected_packs.append(pid)
        conditions = (
            [_parse_condition_spec(c) for c in args.conditions]
            if args.conditions
            else list(matrix_spec.get("conditions") or [])
        )
        base_overrides = {**(matrix_spec.get("base_overrides") or {}), **(_build_overrides(args) or {})}
        if matrix_spec.get("min_max_tokens") is not None and "min_max_tokens" not in base_overrides:
            base_overrides["min_max_tokens"] = int(matrix_spec["min_max_tokens"])
        base_overrides = base_overrides or None
        pipe = OsirisPipeline(runs_dir=args.runs_dir, index_db_path=args.index_db)
        abl = pipe.ablate(
            model_id=model_id,
            runtime_id=runtime_id,
            role_id=role_id,
            mode=mode,
            base_url=base_url,
            api_key_env=args.api_key_env,
            overrides=base_overrides,
            probe_pack_ids=selected_packs or None,
            warmups=warmups,
            repetitions=repetitions,
            enforce_schema=enforce_schema,
            conditions=conditions,
            run_prefix=args.run_prefix or (matrix_spec.get("matrix_id") or None),
            turn1_snapshot_dir=args.turn1_from,
            runtime_contract=matrix_spec.get("runtime_contract"),
            model_limitations=matrix_spec.get("model_limitations"),
            allow_setting_skew=bool(args.allow_setting_skew),
        )
        if matrix_spec:
            abl["matrix_id"] = matrix_spec.get("matrix_id")
            abl["force_include"] = list(matrix_spec.get("force_include") or [])
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(abl, indent=2) + "\n", encoding="utf-8")
        _print_json(abl)
        return 0 if abl.get("ok") else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
