"""Subprocess code execution graders (pytest, mutation testing, constraint solver)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from osiris_bench.scoring.grader_modules.json_graders import _validate_schema, extract_json_object


def _extract_python_code(content: str) -> str:
    code = str(content or "").strip()
    code = re.sub(r"<think>.*?</think>", "", code, flags=re.DOTALL | re.IGNORECASE).strip()
    fences = re.findall(r"```(?:python|py)?\s*(.*?)```", code, flags=re.DOTALL | re.IGNORECASE)
    if fences:
        blocks = [blk.strip() for blk in fences if blk.strip()]
        if blocks:
            return "\n\n".join(blocks)
    if code.startswith("```"):
        code = re.sub(r"^```(?:python|py)?\s*", "", code, flags=re.IGNORECASE).strip()
    return code


def _summarize_pytest_failure(output: str) -> str:
    lines = [ln.strip() for ln in str(output or "").splitlines() if ln.strip()]
    for marker in ("FAILED ", "ERROR ", "E   "):
        for ln in lines:
            if marker in ln:
                cleaned = re.sub(r"\S*test_probe\.py::", "test_probe.py::", ln)
                return cleaned[:120]
    if lines:
        cleaned = re.sub(r"\S*test_probe\.py::", "test_probe.py::", lines[0])
        return cleaned[:120]
    return ""


def _run_pytest_source(src: str, timeout_s: int) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as tmp:
        tpath = Path(tmp) / "test_probe.py"
        tpath.write_text(src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=no", str(tpath)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            return proc.returncode, (proc.stdout + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            return -1, "timeout"


def collect_pytest_test_count(src: str, timeout_s: int = 10) -> tuple[int, int, str]:
    """Run pytest --collect-only and return (returncode, tests_collected, output)."""
    with tempfile.TemporaryDirectory() as tmp:
        tpath = Path(tmp) / "test_probe.py"
        tpath.write_text(src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "--collect-only", "-q", str(tpath)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            out = (proc.stdout + proc.stderr).strip()
        except subprocess.TimeoutExpired:
            return -1, 0, "timeout"
    m = re.search(r"(\d+)\s+tests?\s+collected", out)
    if m:
        return proc.returncode, int(m.group(1)), out
    # Fallback: count nodeid lines like "test_probe.py::test_foo"
    node_count = sum(1 for ln in out.splitlines() if "::" in ln and ln.strip().startswith(str(tpath.name)))
    if not node_count:
        node_count = sum(1 for ln in out.splitlines() if "test_probe.py::" in ln)
    return proc.returncode, node_count, out


def grade_pytest_exec(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    code = _extract_python_code(content)
    required_token = str(rubric.get("require_substring") or "")
    if required_token and required_token not in code:
        return False, f"missing_required:{required_token}"
    harness = str(rubric.get("test_harness") or "")
    preamble = str(rubric.get("preamble") or "")
    src = f"{preamble}\n\n{code}\n\n{harness}\n"
    rc, out = _run_pytest_source(src, int(rubric.get("timeout_s") or 15))
    if rc == -1:
        return False, "pytest_timeout"
    if rc == 5 and harness.strip():
        return False, "invalid_rubric:pytest_no_tests_collected"
    if rc != 0:
        summary = _summarize_pytest_failure(out)
        return False, f"pytest_failed:{rc}:{summary}" if summary else f"pytest_failed:{rc}"
    return True, "pytest_ok"


def grade_pytest_mutant_exec(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    code = _extract_python_code(content)
    required_token = str(rubric.get("require_substring") or "")
    if required_token and required_token not in code:
        return False, f"missing_required:{required_token}"
    reference = str(rubric.get("reference") or "")
    mutants = list(rubric.get("mutants") or [])
    timeout_s = int(rubric.get("timeout_s") or 15)
    if not reference or not mutants:
        return False, "invalid_mutant_rubric"
    # Step 1: generated tests must pass on the correct reference implementation.
    ref_rc, ref_out = _run_pytest_source(f"{reference}\n\n{code}\n", timeout_s)
    if ref_rc == -1:
        return False, "ref_pytest_timeout"
    if ref_rc != 0:
        summary = _summarize_pytest_failure(ref_out)
        return False, f"ref_pytest_failed:{ref_rc}:{summary}" if summary else f"ref_pytest_failed:{ref_rc}"
    # Step 2: generated tests must FAIL on every injected mutant.
    killed = 0
    survived: list[str] = []
    for idx, mutant in enumerate(mutants, start=1):
        m_id = str(mutant.get("id") or f"m{idx}") if isinstance(mutant, dict) else f"m{idx}"
        m_code = str(mutant.get("code") or "") if isinstance(mutant, dict) else str(mutant)
        m_rc, _ = _run_pytest_source(f"{m_code}\n\n{code}\n", timeout_s)
        if m_rc == -1:
            survived.append(f"{m_id}:timeout")
        elif m_rc == 0:
            survived.append(m_id)
        else:
            killed += 1
    if survived:
        return False, f"mutants_survived:{killed}/{len(mutants)}:{','.join(survived)}"
    return True, f"mutants_killed:{killed}/{len(mutants)}"


def grade_constraint_exec(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    obj = extract_json_object(content)
    if obj is None:
        return False, "invalid_json"
    if isinstance(rubric.get("schema"), dict):
        errs = _validate_schema(obj, rubric["schema"])
        if errs:
            return False, "schema_errors:" + ";".join(errs[:3])
    verifier = str(rubric.get("verifier") or "")
    if not verifier:
        return False, "missing_verifier"
    timeout_s = int(rubric.get("timeout_s") or 10)
    payload_json = json.dumps(obj)
    script = (
        "import json, sys\n"
        f"DATA = json.loads({payload_json!r})\n"
        f"{verifier}\n"
        "ok, msg = verify(DATA)\n"
        "print(msg)\n"
        "sys.exit(0 if ok else 2)\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "constraint_timeout"
    msg = (proc.stdout.strip() or proc.stderr.strip() or "constraint_check").splitlines()[-1][:120]
    if proc.returncode != 0:
        return False, f"constraint_failed:{msg}"
    return True, f"constraint_ok:{msg}"


def build_constraint_exec_receipts(
    *,
    rubric: dict[str, Any],
    content: str = "",
    item_solvability: str | dict[str, str] | None = None,
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Grade ``constraint_exec`` and emit per-assertion receipt vectors.

    When a verifier defines ``verify_items(data)``, all returned assertions are
    recorded without short-circuiting. Legacy verifiers defining only ``verify(data)``
    remain unchanged and produce a single receipt entry (plus schema errors if any).
    """
    obj = extract_json_object(content)
    if obj is None:
        return False, "invalid_json", [
            {
                "item_id": "payload",
                "passed": False,
                "disposition": "format_or_protocol_error",
                "reason_code": "invalid_json",
            }
        ]
    if isinstance(rubric.get("schema"), dict):
        errs = _validate_schema(obj, rubric["schema"])
        if errs:
            receipts = [
                {
                    "item_id": f"schema[{idx}]",
                    "passed": False,
                    "disposition": "format_or_protocol_error",
                    "reason_code": str(err)[:120],
                }
                for idx, err in enumerate(errs)
            ]
            return False, "schema_errors:" + ";".join(errs[:3]), receipts
    verifier = str(rubric.get("verifier") or "")
    if not verifier:
        return False, "missing_verifier", [
            {
                "item_id": "verifier",
                "passed": False,
                "disposition": "failed_infra",
                "reason_code": "missing_verifier",
            }
        ]
    if "def verify_items(" not in verifier:
        ok, detail = grade_constraint_exec(rubric=rubric, content=content)
        solv = item_solvability if isinstance(item_solvability, str) else None
        entry: dict[str, Any] = {
            "item_id": "constraint_verify",
            "passed": bool(ok),
            "disposition": "answered_correct" if ok else "answered_wrong",
            "reason_code": detail,
        }
        if solv:
            entry["item_solvability"] = solv
        return ok, detail, [entry]

    timeout_s = int(rubric.get("timeout_s") or 10)
    payload_json = json.dumps(obj)
    script = (
        "import json, sys\n"
        f"DATA = json.loads({payload_json!r})\n"
        f"{verifier}\n"
        "raw_items = verify_items(DATA)\n"
        "norm = []\n"
        "for idx, entry in enumerate(raw_items or []):\n"
        "    if isinstance(entry, dict):\n"
        "        norm.append({'item_id': str(entry.get('item_id') or f'c{idx}'), 'passed': bool(entry.get('passed')), 'reason_code': str(entry.get('reason_code') or '')[:120]})\n"
        "    else:\n"
        "        iid, iok, imsg = entry[0], entry[1], entry[2] if len(entry) > 2 else ''\n"
        "        norm.append({'item_id': str(iid), 'passed': bool(iok), 'reason_code': str(imsg)[:120]})\n"
        "all_ok = bool(norm) and all(x['passed'] for x in norm)\n"
        "print(json.dumps({'ok': all_ok, 'items': norm}))\n"
        "sys.exit(0 if all_ok else 2)\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "constraint_timeout", [
            {
                "item_id": "constraint_verify",
                "passed": False,
                "disposition": "failed_turn_timeout",
                "reason_code": "constraint_timeout",
            }
        ]
    try:
        parsed = json.loads((proc.stdout or "").strip().splitlines()[-1])
        raw_items = parsed.get("items") or []
    except Exception:
        msg = (proc.stdout.strip() or proc.stderr.strip() or "constraint_check").splitlines()[-1][:120]
        return False, f"constraint_failed:{msg}", [
            {
                "item_id": "constraint_verify",
                "passed": False,
                "disposition": "answered_wrong",
                "reason_code": f"constraint_failed:{msg}",
            }
        ]
    receipts: list[dict[str, Any]] = []
    failed_codes: list[str] = []
    for item in raw_items:
        iid = str(item.get("item_id") or "")
        iok = bool(item.get("passed"))
        rcode = str(item.get("reason_code") or ("ok" if iok else "failed"))
        solv = (
            item_solvability.get(iid)
            if isinstance(item_solvability, dict)
            else (item_solvability if isinstance(item_solvability, str) else None)
        )
        solv_scope = "item" if isinstance(item_solvability, dict) else ("probe" if isinstance(item_solvability, str) and item_solvability.strip() else None)
        entry = {
            "item_id": iid,
            "passed": iok,
            "disposition": "answered_correct" if iok else "answered_wrong",
            "reason_code": rcode,
        }
        if solv:
            entry["item_solvability"] = str(solv)
            if solv_scope is not None:
                entry["solvability_scope"] = solv_scope
        receipts.append(entry)
        if not iok:
            failed_codes.append(rcode or iid)
    all_ok = bool(proc.returncode == 0 and receipts and not failed_codes)
    if all_ok:
        return True, f"constraint_ok:{len(receipts)}_assertions", receipts
    first = failed_codes[0] if failed_codes else "constraint_failed"
    extra = len(failed_codes) - 1
    detail = f"constraint_failed:{first}" if extra <= 0 else f"constraint_failed:{first} (+{extra} more)"
    return False, detail, receipts
