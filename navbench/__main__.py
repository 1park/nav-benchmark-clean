"""Run a configured navigation scenario and generate a standalone report."""

import argparse
import json
from pathlib import Path

from .planner import run
from .scenario import load
from .viewer import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path, help="Scenario JSON file")
    parser.add_argument("--output", "-o", type=Path, default=Path("runs/latest"))
    args = parser.parse_args()
    try:
        result = run(load(args.scenario))
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(2, f"Scenario error: {error}\n")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "result.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
    render(result, args.output / "report.html")
    print(f"{len(result['paths'])} non-dominated plan(s) · {result['metrics']['total_s']:.2f} s")
    print((args.output / "report.html").resolve())


if __name__ == "__main__":
    main()
