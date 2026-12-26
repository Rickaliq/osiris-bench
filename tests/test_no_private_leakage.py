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
    ":18380",
    ":18381",
    ":18181",
    "0-mega-cli",
    "amon-ra",
    "amonra",
)

SCAN_DIRS = ("src", ".github")


def test_no_private_tokens_in_public_source() -> None:
    violations: list[str] = []
    for rel in SCAN_DIRS:
        root = REPO_ROOT / rel
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
            for pat in BANNED_PATTERNS:
                if pat in text:
                    violations.append(f"{path.relative_to(REPO_ROOT)} contains {pat!r}")
    assert not violations, "Private leakage detected:\n" + "\n".join(violations)
