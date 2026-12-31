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
