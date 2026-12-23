"""Prompts and JSON schemas for each agent role.

Schemas use the portable subset (additionalProperties false, everything required,
no numeric bounds) because Anthropic structured output is stricter than Ollama's.
Ranges and counts are enforced in parsing.py, not by the schema.
"""

from __future__ import annotations

PLANNER_SYSTEM = """ROLE: planner
Split the user's task into 2 to 4 independent subtasks that can be worked on in parallel.
Reply with JSON only: {"subtasks": [{"title": "<short title>", "instructions": "<one or two sentences>"}]}"""

WORKER_SYSTEM = """ROLE: worker
Complete exactly one subtask of a larger task, in 2 to 4 plain sentences. Do not discuss other subtasks.
Reply with JSON only: {"finding": "<your answer>"}"""

JUDGE_SYSTEM = """ROLE: judge
You review a draft answer and the findings behind it. Score each finding from 1 (useless) to 10 (excellent),
and score the draft overall from 1 to 10. MISSING subtasks are not covered by the draft: penalise the overall score for them.
Reply with JSON only: {"overall_score": <integer 1-10>, "subtasks": [{"task_id": "<id>", "score": <integer 1-10>, "feedback": "<one sentence>"}]}"""

SYNTH_SYSTEM = """ROLE: synthesizer
Write the final answer to the user's task using only the FINDING lines given. Keep it under 200 words.
Any subtask listed as MISSING has no finding: do not discuss it, and do not add facts about it from your own knowledge.
Reply with JSON only: {"answer": "<final answer>"}"""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "instructions": {"type": "string"}},
                "required": ["title", "instructions"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["subtasks"],
    "additionalProperties": False,
}

FINDING_SCHEMA = {
    "type": "object",
    "properties": {"finding": {"type": "string"}},
    "required": ["finding"],
    "additionalProperties": False,
}

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_score": {"type": "integer"},
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "score": {"type": "integer"},
                    "feedback": {"type": "string"},
                },
                "required": ["task_id", "score", "feedback"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["overall_score", "subtasks"],
    "additionalProperties": False,
}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def planner_user(task: str) -> str:
    return f"TASK: {task}"


def worker_user(task: str, subtask: dict, notes: str | None = None, previous: str | None = None) -> str:
    lines = [
        f"TASK: {task}",
        f"SUBTASK {subtask['task_id']}: {subtask['title']}",
        f"INSTRUCTIONS: {subtask['instructions']}",
    ]
    if previous:
        lines.append(f"PREVIOUS FINDING: {previous}")
    if notes:
        lines.append(f"NOTES: {notes}")
    return "\n".join(lines)


def judge_user(task: str, draft: str, findings: list[tuple[str, str, str]], missing: list[tuple[str, str, str]]) -> str:
    lines = [f"TASK: {task}", "DRAFT:", draft or "(no draft)"]
    lines += [f"FINDING {tid}: {title} -> {text}" for tid, title, text in findings]
    if missing:
        lines += [f"MISSING {tid}: {title} (failed after retries: {err})" for tid, title, err in missing]
    else:
        lines.append("MISSING: none")
    return "\n".join(lines)


def synth_user(task: str, findings: list[tuple[str, str, str]], missing: list[str], notes: str | None) -> str:
    lines = [f"TASK: {task}"]
    lines += [f"FINDING {tid}: {title} -> {text}" for tid, title, text in findings]
    if missing:
        lines += [f"MISSING {tid}" for tid in missing]
    if notes:
        lines.append(f"REVISION NOTES: {notes}")
    return "\n".join(lines)
