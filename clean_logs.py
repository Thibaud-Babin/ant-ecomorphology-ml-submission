"""Remove Python warning noise and local paths from committed experiment logs.

Edits existing logs in place, so the experiments do not need to be rerun.

Usage:
    python clean_logs.py                 # clean all logs under experiments/outputs/logs
    python clean_logs.py --check         # report what would change, without writing
    python clean_logs.py path/to/log.log # clean specific log files
"""
from pathlib import Path
import argparse
import re

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "experiments" / "outputs" / "logs"

WARNING_MARKERS = (
    "UserWarning:",
    "FutureWarning:",
    "DeprecationWarning:",
    "RuntimeWarning:",
)

PATH_REPLACEMENTS = (
    # Python environment paths: keep only the package-relative part.
    (re.compile(r"C:\\Users\\[^\\\r\n]+\\(?:[^\\\r\n]+\\)*site-packages\\"), "site-packages/"),
    # Repo paths: keep only the path from experiments/ or results/ onward.
    (re.compile(r"C:\\Users\\[^\\\r\n]+\\(?:[^\\\r\n]+\\)*?(?=(?:experiments|results)\\)"), ""),
    # Any remaining user-directory path: hide the username.
    (re.compile(r"C:\\Users\\[^\\\r\n]+\\"), "<user>/"),
    (re.compile(r"C:/Users/[^/\r\n]+/"), "<user>/"),
)


def clean_log_text(text: str) -> tuple[str, int, int]:
    """Return cleaned text plus counts of removed warning lines and path-cleaned lines."""
    out = []
    removed = changed = 0
    for line in text.splitlines(keepends=True):
        if any(marker in line for marker in WARNING_MARKERS):
            removed += 1
            continue
        if line.lstrip().startswith("warnings.warn("):
            removed += 1
            continue
        cleaned = line
        for pattern, replacement in PATH_REPLACEMENTS:
            cleaned = pattern.sub(replacement, cleaned)
        if cleaned != line:
            changed += 1
        out.append(cleaned)
    return "".join(out), removed, changed


def clean_file(path: Path, check: bool = False) -> tuple[int, int]:
    """Clean one log file. Returns (removed_lines, changed_lines)."""
    with path.open("r", encoding="utf-8", errors="surrogateescape", newline="") as f:
        text = f.read()
    new, removed, changed = clean_log_text(text)
    if new != text and not check:
        with path.open("w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write(new)
    return removed, changed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path,
                        help="log files to clean (default: experiments/outputs/logs/*.log)")
    parser.add_argument("--check", action="store_true",
                        help="show which logs would change without writing them")
    args = parser.parse_args()

    paths = args.paths or sorted(LOG_DIR.glob("*.log"))
    if not paths:
        raise SystemExit(f"no log files found under {LOG_DIR}")

    changed_files = 0
    for path in paths:
        removed, changed = clean_file(path, check=args.check)
        if removed or changed:
            changed_files += 1
            state = "would clean" if args.check else "cleaned"
            print(f"{state}: {path} ({removed} warning lines removed, {changed} lines changed)")
    if args.check:
        print(f"{changed_files} log file(s) would change")
    else:
        print(f"{changed_files} log file(s) cleaned")


if __name__ == "__main__":
    main()
