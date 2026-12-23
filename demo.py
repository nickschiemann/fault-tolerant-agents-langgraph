"""Run every failure scenario on the scripted model and print a timeline per worker.

    .venv/bin/python demo.py                 # scripted model, no network, about 10 seconds
    .venv/bin/python demo.py --llm ollama    # live model, slow; needs `ollama pull qwen3:8b`
"""

from __future__ import annotations

import argparse

from pipeline.faults import SCENARIOS
from pipeline.graph import run_pipeline

TASK = "Compare SQLite, PostgreSQL and DuckDB for a small analytics product."
WIDTH = 56


def timeline(trace: dict) -> None:
    calls = [c for c in trace["calls"] if c["role"] in ("worker", "reviser")]
    if not calls:
        print("  (no worker calls)")
        return
    t0 = min(c["started"] for c in calls)
    span = max(max(c["ended"] for c in calls) - t0, 0.001)
    print(f"  {'worker':<18}{'timeline':<{WIDTH + 2}}outcome")
    for c in sorted(calls, key=lambda c: (c["task_id"], c["started"])):
        start = int((c["started"] - t0) / span * WIDTH)
        end = max(start + 1, int((c["ended"] - t0) / span * WIDTH))
        bar = " " * start + ("█" * (end - start)).ljust(WIDTH - start)
        label = f"{c['task_id']} try {c['attempt']}" + (" (revise)" if c["role"] == "reviser" else "")
        outcome = "ok" if c["ok"] else f"FAILED: {c['error']}"
        print(f"  {label:<18}|{bar}| {outcome}")


def show(title: str, trace: dict) -> None:
    print(f"\n=== {title}")
    print(f"  status={trace['status']}  missing={trace['missing'] or 'none'}  elapsed={trace['elapsed_s']}s")
    timeline(trace)
    if trace["error"]:
        print(f"  run error: {trace['error']}")
        if trace["finished_but_lost"]:
            print(f"  finished but lost with the crashed superstep: {', '.join(trace['finished_but_lost'])}")
    first = (trace["final_answer"].splitlines() or [""])[0]
    print(f"  final answer: {first[:110] if first else '(none)'}")
    gap = [line for line in trace["final_answer"].splitlines() if "Gap disclosure" in line or "does NOT cover" in line]
    for line in gap[:1]:
        print(f"  disclosed: {line[:110]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["scripted", "ollama", "anthropic"], default="scripted")
    args = parser.parse_args()
    print(f"Task: {TASK}")
    print(f"Model: {args.llm}. Faults are injected into t2. Bars show each worker attempt on a shared clock.")

    for scenario in SCENARIOS:
        timeout = None if args.llm != "scripted" else 1.0
        show(f"scenario: {scenario}", run_pipeline(TASK, scenario=scenario, llm=args.llm, timeout=timeout))

    show("CONTRAST scenario: permanent, handling OFF (--no-handling)",
         run_pipeline(TASK, scenario="permanent", handling=False, llm=args.llm,
                      timeout=None if args.llm != "scripted" else 1.0))

    show("revision loop: judge scores one finding 4/10 (scripted)",
         run_pipeline(TASK, scenario="none", llm=args.llm, weak_judge=True,
                      timeout=None if args.llm != "scripted" else 1.0))


if __name__ == "__main__":
    main()
