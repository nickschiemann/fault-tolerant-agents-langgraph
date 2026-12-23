"""Fault scenarios. Faults are injected only into task t2, at the worker's model call.

Injection sits in front of the real model call, so detection, retry and
disclosure run exactly as they would for a real failure, whichever provider is used.
"""

from __future__ import annotations

SCENARIOS = ("none", "transient", "permanent", "timeout", "malformed")
TARGET_TASK = "t2"

_ALWAYS = {"permanent": "permanent", "timeout": "hang", "malformed": "malformed"}


def fault_for(scenario: str, task_id: str, attempt: int) -> str | None:
    """Return the fault kind for this task attempt, or None for a healthy call."""
    if task_id != TARGET_TASK or scenario == "none":
        return None
    if scenario == "transient":
        # fails once, then succeeds on retry
        return "transient" if attempt == 1 else None
    return _ALWAYS[scenario]
