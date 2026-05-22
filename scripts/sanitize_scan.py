"""
Public-safety sanitization scanner.

This repo is intended to be a clean, public-safe ML demo. This script fails fast
if it detects:
- blocked internal/company terms
- .env files
- secret-like strings (common API keys, private keys, JWTs)
- absolute internal source paths
- log files or dataset snapshots that must not be committed
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "env",
    "build",
    "dist",
}

# This file is intentionally gitignored and contains internal absolute paths
# for the release task instructions. It must never be committed.
IGNORE_FILES = {
    "CLAUDE_UNCLESAM_PUBLIC_RELEASE_TASK.md",
}

# Fail if these are present anywhere in the repo (or staged).
FORBIDDEN_FILENAMES = {
    ".env",
    "insurance_run.log",
    "insurance_dataset_snapshot.parquet",
}

# Repo-wide blocked terms: keep this small and explicit.
BLOCKED_TERMS = [
    "africaval",
    "afrikaval",
    "afrikabal",
    "axk",
    "axion",
    "anhur",
    "omni",
]

# Any occurrence of this absolute path is considered a leak.
BLOCKED_PATH_SNIPPETS = [
    r"c:\project\anhur",
    r"c:/project/anhur",
]

# Only scan text-ish files to avoid reading large/binary artifacts.
TEXT_EXTS = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
}


@dataclass(frozen=True)
class Finding:
    path: Path
    message: str
    line: int | None = None


def _iter_files(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        try:
            rel_parts = p.relative_to(root).parts
        except Exception:
            continue

        if any(part in IGNORE_DIRS for part in rel_parts):
            continue
        if p.is_dir():
            continue
        if p.name in IGNORE_FILES:
            continue
        yield p


def _git_staged_paths() -> List[str]:
    try:
        out = subprocess.check_output(
            ["git", "diff", "--cached", "--name-only"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except Exception:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def _looks_like_jwt(s: str) -> bool:
    # Conservative: three base64url-ish segments separated by dots.
    return bool(re.search(r"\b[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b", s))


def _secret_patterns() -> Sequence[Tuple[str, re.Pattern[str]]]:
    return [
        ("private_key_block", re.compile(r"-----BEGIN (RSA|EC|OPENSSH) PRIVATE KEY-----")),
        ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        ("gcp_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
        ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
        ("db_url", re.compile(r"\b(postgres|postgresql|mysql|mariadb|mongodb|redis)://[^\s]+", re.I)),
    ]


def _scan_text_file(path: Path) -> List[Finding]:
    # Avoid self-flagging: this script necessarily contains blocked-term patterns.
    if path.name == "sanitize_scan.py":
        return []

    findings: List[Finding] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return [Finding(path=path, message=f"unreadable_text_file:{exc}")]

    lower = text.lower()

    for snippet in BLOCKED_PATH_SNIPPETS:
        if snippet in lower:
            findings.append(Finding(path=path, message=f"blocked_path:{snippet}"))
            break

    for term in BLOCKED_TERMS:
        if term in lower:
            findings.append(Finding(path=path, message=f"blocked_term:{term}"))
            break

    for name, pat in _secret_patterns():
        if pat.search(text):
            findings.append(Finding(path=path, message=f"secret_like:{name}"))
            break

    if _looks_like_jwt(text):
        findings.append(Finding(path=path, message="secret_like:jwt"))

    return findings


def _scan_forbidden_files(files: Iterable[Path]) -> List[Finding]:
    findings: List[Finding] = []
    for p in files:
        if p.name in FORBIDDEN_FILENAMES:
            findings.append(Finding(path=p, message=f"forbidden_file_present:{p.name}"))
        if p.name.endswith(".log"):
            # Generic: we don't want logs committed in this public repo.
            findings.append(Finding(path=p, message="forbidden_log_file_present"))
        if p.name.endswith("dataset_snapshot.parquet") or p.suffix.lower() == ".parquet":
            findings.append(Finding(path=p, message="forbidden_dataset_snapshot_present"))
    return findings


def main(argv: Sequence[str]) -> int:
    files = list(_iter_files(REPO_ROOT))

    findings: List[Finding] = []
    findings.extend(_scan_forbidden_files(files))

    for p in files:
        if p.suffix.lower() in TEXT_EXTS:
            findings.extend(_scan_text_file(p))

    staged = set(_git_staged_paths())
    for rel in staged:
        name = Path(rel).name
        if name in FORBIDDEN_FILENAMES:
            findings.append(Finding(path=REPO_ROOT / rel, message=f"forbidden_file_staged:{name}"))
        if name.endswith(".log"):
            findings.append(Finding(path=REPO_ROOT / rel, message="forbidden_log_file_staged"))
        if name.endswith("dataset_snapshot.parquet") or name.endswith(".parquet"):
            findings.append(Finding(path=REPO_ROOT / rel, message="forbidden_dataset_snapshot_staged"))

    # A simple check for any .env* files except a potential .env.example.
    for p in files:
        if p.name.startswith(".env") and p.name != ".env.example":
            findings.append(Finding(path=p, message="forbidden_env_file_present"))

    if findings:
        print("SANITIZE_SCAN: FAILED")
        for f in findings:
            rel = str(f.path.relative_to(REPO_ROOT))
            if f.line is not None:
                print(f"- {rel}:{f.line} {f.message}")
            else:
                print(f"- {rel} {f.message}")
        return 2

    print("SANITIZE_SCAN: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
