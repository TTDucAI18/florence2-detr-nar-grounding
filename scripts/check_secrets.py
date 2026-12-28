"""Repository secret and tracked-artifact hygiene scanner.

Scans all git-tracked files and non-ignored working-tree files for forbidden
secret patterns, and verifies that no sensitive/large directories or weight
checkpoints are tracked by git.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_TRACKED_DIRS = (
    "data/",
    "report_florence/",
    "submission/",
    "template/",
    "paper/",
)

FORBIDDEN_TRACKED_SUFFIXES = (".pt", ".pth", ".ckpt")


def _build_secret_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Construct secret regexes without embedding raw trigger prefixes."""
    specs = [
        ("KAGGLE_API_TOKEN", "KGAT" + "_"),
        ("GITHUB_CLASSIC_TOKEN", "ghp" + "_"),
        ("GITHUB_PAT_TOKEN", "github_" + "pat_"),
        ("HF_TOKEN", "hf" + "_[A-Za-z0-9]{20,}"),
        ("SK_API_KEY", "sk" + "-[A-Za-z0-9]{20,}"),
        ("GOOGLE_API_KEY", "AI" + "za[A-Za-z0-9_-]{30,}"),
        ("KAGGLE_KEY_ENV", "KAGGLE_" + "KEY="),
        ("AWS_KEY_SECRET", "AWS_" + "SECRET"),
    ]
    return [(name, re.compile(pattern)) for name, pattern in specs]


SECRET_PATTERNS = _build_secret_patterns()


def _git_list_files(repo_root: Path, args: list[str]) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        capture_output=True,
    )
    raw = proc.stdout.decode("utf-8", errors="replace")
    return [entry for entry in raw.split("\0") if entry]


def find_tracked_path_violations(tracked_files: list[str]) -> list[str]:
    """Return diagnostics for forbidden tracked directories, checkpoints, or .env* files."""
    violations: list[str] = []
    for rel_path in tracked_files:
        norm = rel_path.replace("\\", "/")
        name = Path(norm).name
        if any(norm.startswith(prefix) for prefix in FORBIDDEN_TRACKED_DIRS):
            violations.append(f"[TRACKED_PATH] Forbidden tracked directory entry: {norm}")
        if norm.lower().endswith(FORBIDDEN_TRACKED_SUFFIXES):
            violations.append(f"[TRACKED_WEIGHT] Forbidden tracked checkpoint/weight file: {norm}")
        if name.startswith(".env"):
            violations.append(f"[TRACKED_ENV] Forbidden tracked environment file: {norm}")
    return violations


def scan_file_for_secrets(file_path: Path, rel_path: str) -> list[str]:
    """Scan a single file line-by-line for forbidden secret patterns."""
    if not file_path.is_file():
        return []
    try:
        content = file_path.read_bytes().decode("utf-8", errors="ignore")
    except OSError as exc:
        return [f"[READ_ERROR] {rel_path}: {exc}"]

    violations: list[str] = []
    for line_no, line in enumerate(content.splitlines(), start=1):
        for pattern_name, regex in SECRET_PATTERNS:
            if regex.search(line):
                violations.append(
                    f"[SECRET:{pattern_name}] {rel_path}:{line_no}"
                )
    return violations


def scan_repo(repo_root: Path) -> list[str]:
    """Scan tracked and non-ignored working tree files in repo_root."""
    tracked = _git_list_files(repo_root, ["ls-files", "-z"])
    untracked_non_ignored = _git_list_files(
        repo_root, ["ls-files", "-z", "--others", "--exclude-standard"]
    )

    violations = find_tracked_path_violations(tracked)
    seen: set[str] = set()
    for rel_path in tracked + untracked_non_ignored:
        norm = rel_path.replace("\\", "/")
        if norm in seen:
            continue
        seen.add(norm)
        violations.extend(scan_file_for_secrets(repo_root / norm, norm))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan git-tracked and non-ignored files for secrets and forbidden tracked artifacts."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the git repository root (defaults to project root).",
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()

    try:
        violations = scan_repo(repo_root)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip() if exc.stderr else str(exc)
        print(f"[ERROR] git ls-files failed in {repo_root}: {stderr}", file=sys.stderr)
        return 2

    if violations:
        print(f"Secret/hygiene check FAILED with {len(violations)} violation(s):", file=sys.stderr)
        for item in violations:
            print(f"  {item}", file=sys.stderr)
        return 1

    print(f"Secret/hygiene check PASSED (clean tree: {repo_root}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
