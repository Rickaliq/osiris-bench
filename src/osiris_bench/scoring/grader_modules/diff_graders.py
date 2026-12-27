"""Unified diff parsing and surgical diff verification graders."""

from __future__ import annotations

import re
from typing import Any


def _strip_diff_path_prefix(raw: str) -> str:
    cleaned = raw.strip().split("\t", 1)[0].strip()
    if cleaned.startswith(("a/", "b/")):
        return cleaned[2:]
    return cleaned


def _extract_unified_diff(content: str) -> str:
    text = str(content or "").strip()
    fence = re.search(r"```(?:diff|patch)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _apply_unified_diff(
    diff_text: str,
    base_files: dict[str, str],
) -> tuple[dict[str, str], int, str | None]:
    """Parse and deterministically apply a unified diff against ``base_files``.

    Returns ``(patched_files, changed_line_count, error_reason)``.
    """
    lines = diff_text.splitlines()
    if not lines:
        return {}, 0, "no_diff_found"

    file_hunks: dict[str, list[tuple[int, int, int, list[str]]]] = {}
    cur_old: str | None = None
    cur_new: str | None = None
    cur_file: str | None = None
    i = 0
    saw_header = False

    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            cur_old = None
            cur_new = None
            cur_file = None
            i += 1
            continue
        if line.startswith("--- "):
            cur_old = _strip_diff_path_prefix(line[4:])
            saw_header = True
            i += 1
            continue
        if line.startswith("+++ "):
            cur_new = _strip_diff_path_prefix(line[4:])
            saw_header = True
            target = cur_new if cur_new and cur_new != "/dev/null" else cur_old
            if not target or target == "/dev/null":
                return {}, 0, "invalid_diff:missing_target_path"
            cur_file = target
            file_hunks.setdefault(cur_file, [])
            i += 1
            continue
        m = _HUNK_HEADER_RE.match(line)
        if m:
            if not cur_file:
                return {}, 0, "invalid_diff:hunk_before_file_header"
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            hunk_lines: list[str] = []
            i += 1
            while i < len(lines):
                hl = lines[i]
                if hl.startswith(("diff --git ", "--- ", "+++ ", "@@ ")):
                    break
                if hl.startswith("\\ No newline at end of file"):
                    i += 1
                    continue
                if hl and hl[0] in (" ", "+", "-"):
                    hunk_lines.append(hl)
                elif hl == "":
                    # Treat empty line inside a hunk as a blank context line.
                    hunk_lines.append(" ")
                else:
                    return {}, 0, f"invalid_diff:bad_hunk_prefix:{cur_file}"
                i += 1
            file_hunks[cur_file].append((old_start, old_count, new_count, hunk_lines))
            continue
        i += 1

    if not saw_header or not file_hunks:
        return {}, 0, "no_diff_found"

    patched: dict[str, str] = {}
    changed_lines = 0
    for rel_path, hunks in file_hunks.items():
        if rel_path not in base_files:
            return {}, 0, f"unknown_file:{rel_path}"
        if not hunks:
            return {}, 0, f"invalid_diff:no_hunks:{rel_path}"
        had_trailing_nl = base_files[rel_path].endswith("\n")
        orig_lines = base_files[rel_path].splitlines()
        out_lines: list[str] = []
        cursor = 0
        for old_start, old_count, new_count, hunk_lines in hunks:
            start_idx = max(0, old_start - 1) if old_start > 0 else 0
            if start_idx < cursor or start_idx > len(orig_lines):
                return {}, 0, f"hunk_mismatch:{rel_path}:line_{old_start}"
            out_lines.extend(orig_lines[cursor:start_idx])
            cursor = start_idx
            for hl in hunk_lines:
                tag = hl[0]
                text = hl[1:]
                if tag == " ":
                    if cursor >= len(orig_lines) or orig_lines[cursor] != text:
                        return {}, 0, f"hunk_mismatch:{rel_path}:context_line_{cursor + 1}"
                    out_lines.append(orig_lines[cursor])
                    cursor += 1
                elif tag == "-":
                    if cursor >= len(orig_lines) or orig_lines[cursor] != text:
                        return {}, 0, f"hunk_mismatch:{rel_path}:remove_line_{cursor + 1}"
                    cursor += 1
                    changed_lines += 1
                elif tag == "+":
                    out_lines.append(text)
                    changed_lines += 1
            actual_old = sum(1 for hl in hunk_lines if hl[0] in (" ", "-"))
            actual_new = sum(1 for hl in hunk_lines if hl[0] in (" ", "+"))
            if actual_old != old_count or actual_new != new_count:
                return {}, 0, f"invalid_diff:hunk_count_mismatch:{rel_path}"
        out_lines.extend(orig_lines[cursor:])
        patched[rel_path] = "\n".join(out_lines) + ("\n" if had_trailing_nl or out_lines else "")

    return patched, changed_lines, None


def grade_surgical_diff_check(
    *,
    rubric: dict[str, Any],
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    embedding: list[float] | None = None,
) -> tuple[bool, str]:
    base_files = rubric.get("base_files")
    if not isinstance(base_files, dict) or not base_files:
        return False, "invalid_diff_rubric"
    diff_text = _extract_unified_diff(content)
    patched, changed_lines, err = _apply_unified_diff(diff_text, {str(k): str(v) for k, v in base_files.items()})
    if err is not None:
        return False, err
    allowed = rubric.get("allowed_files")
    if isinstance(allowed, list):
        allowed_set = {str(p) for p in allowed}
        extra = sorted(p for p in patched if p not in allowed_set)
        if extra:
            return False, f"unexpected_file:{','.join(extra)}"
    required = rubric.get("required_files")
    if isinstance(required, list):
        missing = sorted(str(p) for p in required if str(p) not in patched)
        if missing:
            return False, f"missing_file:{','.join(missing)}"
    max_changed = rubric.get("max_changed_lines")
    if max_changed is not None and changed_lines > int(max_changed):
        return False, f"diff_too_large:{changed_lines}>{int(max_changed)}"
    for rel_path, tokens in (rubric.get("must_preserve") or {}).items():
        final_text = patched.get(str(rel_path), str(base_files.get(str(rel_path), "")))
        for tok in tokens or []:
            if str(tok) not in final_text:
                return False, f"clobbered_content:{rel_path}"
    for rel_path, tokens in (rubric.get("must_contain") or {}).items():
        if str(rel_path) not in patched:
            return False, f"missing_file:{rel_path}"
        final_text = patched[str(rel_path)]
        for tok in tokens or []:
            if str(tok) not in final_text:
                return False, f"missing_expected_change:{rel_path}"
    for rel_path, tokens in (rubric.get("must_not_contain") or {}).items():
        final_text = patched.get(str(rel_path), str(base_files.get(str(rel_path), "")))
        for tok in tokens or []:
            if str(tok) in final_text:
                return False, f"forbidden_change:{rel_path}"
    return True, f"surgical_diff_ok:{len(patched)}files:{changed_lines}lines"
