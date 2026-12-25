"""Reproduce the attached 3-D elastic ALOHA experiment."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=["all", "check", "figures", "tables", "report", "sensitivity"],
        default="all",
        help="all runs from scratch, report rebuilds tables and figures from completed trials",
    )
    args = parser.parse_args()

    def execute(script, mode):
        subprocess.run(
            [sys.executable, str(ROOT / "code" / script), mode], check=True, cwd=ROOT
        )

    mode = "iter42"
    if args.task == "all":
        execute("reproduce.py", mode)
    if args.task in ("check", "report", "all"):
        execute("check.py", mode)
    if args.task in ("tables", "report", "all"):
        execute("tables.py", mode)
    if args.task in ("all", "sensitivity"):
        execute("sensitivity.py", mode)
    if args.task in ("figures", "report", "all"):
        execute("figures.py", mode)
    print("Completed", args.task, "in", ROOT / "results" / mode)


if __name__ == "__main__":
    main()
