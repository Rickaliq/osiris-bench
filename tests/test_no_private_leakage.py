"""Guard against leaking private host paths, personal rigs, or internal repo names."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

BANNED_PATTERNS = (
    "/home/rick",
    "/media/rick",
    "rx6800",
    "gtx1070",
    "0-inference",
    "0-thoth",
    "0-harness",
    "0-stacks",
    "0-mega",
    "0-brain",
    "0-vault",
    "0-forge",
    "0-consulting",
    "0-gaming",
    "0-system",
    ":18380",
    ":18381",
    ":18181",
    "0-mega-cli",
    "amon-ra",
    "amonra",
)

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "runs",
    ".osiris",
    "dist",
    "build",
    "node_modules",
}
SKIP_FILES = {"tests/test_no_private_leakage.py", "AGENTS.md", "contracts.yaml"}


def test_no_private_tokens_in_public_source() -> None:
    violations: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in SKIP_FILES:
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".sqlite3", ".whl", ".pyc"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for pat in BANNED_PATTERNS:
            if pat in text:
                violations.append(f"{rel} contains {pat!r}")
    assert not violations, "Private leakage detected:\n" + "\n".join(violations)
