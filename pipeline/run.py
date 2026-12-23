"""CLI: python -m pipeline.run "task" --scenario {none,transient,permanent,timeout,malformed} [--no-handling] --llm {ollama,anthropic,scripted} --out trace.json

Exit code 0 for complete or degraded runs, 1 for failed runs. The trace is written in every case.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .faults import SCENARIOS
from .graph import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the planner/worker/judge pipeline once.")
    parser.add_argument("task", help="the task to plan, work on and judge")
    parser.add_argument("--scenario", choices=SCENARIOS, default="none", help="fault injected into task t2")
    parser.add_argument("--no-handling", action="store_true",
                        help="contrast run: no worker catch, timeout, retry or validation")
    parser.add_argument("--llm", choices=["ollama", "anthropic", "scripted"], default="ollama")
    parser.add_argument("--out", default="trace.json", help="where to write the JSON trace")
    parser.add_argument("--timeout", type=float, default=None,
                        help="per-attempt worker timeout in seconds (default: 1 scripted, 300 ollama, 120 anthropic)")
    parser.add_argument("--scripted-weak-judge", action="store_true",
                        help="scripted only: make the judge score one finding weak once, to exercise the revision loop")
    args = parser.parse_args(argv)

    trace = run_pipeline(
        args.task,
        scenario=args.scenario,
        handling=not args.no_handling,
        llm=args.llm,
        timeout=args.timeout,
        weak_judge=args.scripted_weak_judge,
    )
    Path(args.out).write_text(json.dumps(trace, indent=2, ensure_ascii=False))
    print(f"status={trace['status']} missing={trace['missing']} llm={trace['llm']} "
          f"elapsed={trace['elapsed_s']}s trace={args.out}", file=sys.stderr)
    if trace["error"]:
        print(f"run error: {trace['error']}", file=sys.stderr)
    return 1 if trace["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
