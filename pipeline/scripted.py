"""A deterministic stand-in model for tests and demos. No network, answers by agent role.

Each role's system prompt starts with ``ROLE: <name>``, and the user prompt uses the
line formats defined in prompts.py. Workers sleep briefly so parallelism is visible.
"""

from __future__ import annotations

import json
import re
import threading
import time


class ScriptedLLM:
    name = "scripted"

    def __init__(self, weak_judge: bool = False, worker_delay: float = 0.3):
        # weak_judge: the first judge call scores one finding 4/10, which drives the
        # single revision loop. Off by default so the failure scenarios stay clean.
        self.weak_judge = weak_judge
        self.worker_delay = worker_delay
        self._judge_calls = 0
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, schema: dict | None = None) -> str:
        role = re.search(r"ROLE: (\w+)", system)
        role = role.group(1) if role else ""
        if role == "planner":
            return json.dumps(
                {
                    "subtasks": [
                        {"title": "Key facts", "instructions": "List the facts that matter for the task."},
                        {"title": "Trade-offs", "instructions": "Compare the options on cost, risk and effort."},
                        {"title": "Recommendation", "instructions": "Recommend one option and the next step."},
                    ]
                }
            )
        if role == "worker":
            time.sleep(self.worker_delay)
            m = re.search(r"SUBTASK (t\d+): ([^\n]*)", user)
            title = m.group(2) if m else "subtask"
            suffix = " (revised after judge notes)" if "NOTES:" in user else ""
            return json.dumps(
                {"finding": f"Scripted finding for '{title}': the key facts were listed and checked{suffix}."}
            )
        if role == "synthesizer":
            findings = re.findall(r"^FINDING (t\d+): ([^\n]*)$", user, re.MULTILINE)
            prefix = "[revised] " if "REVISION NOTES" in user else "[draft] "
            titles = "; ".join(text.split("'")[1] if "'" in text else text[:40] for _, text in findings)
            return json.dumps(
                {"answer": f"{prefix}Based on {len(findings)} completed subtask(s): {titles}."}
            )
        if role == "judge":
            ids = re.findall(r"^FINDING (t\d+):", user, re.MULTILINE)
            missing = re.findall(r"^MISSING (t\d+):", user, re.MULTILINE)
            with self._lock:
                self._judge_calls += 1
                first_call = self._judge_calls == 1
            overall = 7 if missing else 8
            subtasks = []
            for i, tid in enumerate(ids):
                weak = self.weak_judge and first_call and i == 0
                subtasks.append(
                    {
                        "task_id": tid,
                        "score": 4 if weak else 8,
                        "feedback": "Too generic; add concrete trade-offs." if weak else "Specific and on-task.",
                    }
                )
            return json.dumps({"overall_score": overall, "subtasks": subtasks})
        raise ValueError(f"scripted model has no answer for role {role!r}")
