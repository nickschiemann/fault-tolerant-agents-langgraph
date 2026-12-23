"""Output validation: every model answer is parsed and checked in code before it is trusted."""

from __future__ import annotations

import json
import re
from typing import Any

MIN_TASKS = 2
MAX_TASKS = 4


class ValidationError(ValueError):
    """A model output is not usable."""


def extract_json(text: str) -> Any:
    """Parse a JSON object out of model text, tolerating <think> blocks and code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValidationError("no JSON object in output")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValidationError(f"output is not valid JSON ({exc.msg})") from exc


def _text(value: Any, field: str, min_len: int) -> str:
    if not isinstance(value, str) or len(value.strip()) < min_len:
        raise ValidationError(f"field '{field}' must be a string of at least {min_len} characters")
    return value.strip()


def _score(value: Any, field: str) -> int:
    # bool is a subclass of int in Python, so exclude it explicitly
    if type(value) is not int or not 1 <= value <= 10:
        raise ValidationError(f"'{field}' must be an integer from 1 to 10")
    return value


def validate_plan(obj: Any) -> list[dict]:
    """Return 2-4 subtasks as {title, instructions}. Extra subtasks are dropped in code."""
    if not isinstance(obj, dict) or not isinstance(obj.get("subtasks"), list):
        raise ValidationError("planner output needs a 'subtasks' list")
    subtasks = []
    for item in obj["subtasks"][:MAX_TASKS]:
        if not isinstance(item, dict):
            raise ValidationError("each subtask must be an object")
        instructions = item.get("instructions")
        subtasks.append(
            {
                "title": _text(item.get("title"), "title", 3),
                "instructions": instructions.strip() if isinstance(instructions, str) else "",
            }
        )
    if len(subtasks) < MIN_TASKS:
        raise ValidationError(f"planner produced {len(subtasks)} subtask(s); need at least {MIN_TASKS}")
    return subtasks


def validate_finding(obj: Any) -> str:
    if not isinstance(obj, dict):
        raise ValidationError("worker output must be a JSON object")
    return _text(obj.get("finding"), "finding", 20)


def validate_answer(obj: Any) -> str:
    if not isinstance(obj, dict):
        raise ValidationError("synthesizer output must be a JSON object")
    return _text(obj.get("answer"), "answer", 20)


def validate_judge(obj: Any, reviewed_ids: list[str]) -> tuple[int, dict[str, int], dict[str, str]]:
    """Return (overall score, {task_id: score}, {task_id: feedback}).

    Scores for ids the judge was not asked about are ignored. The judge's own
    verdict is not trusted: the caller decides revisions from the numbers.
    """
    if not isinstance(obj, dict):
        raise ValidationError("judge output must be a JSON object")
    overall = _score(obj.get("overall_score"), "overall_score")
    items = obj.get("subtasks")
    if not isinstance(items, list):
        raise ValidationError("judge output needs a 'subtasks' list")
    scores: dict[str, int] = {}
    feedback: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict) or item.get("task_id") not in reviewed_ids:
            continue
        tid = item["task_id"]
        scores[tid] = _score(item.get("score"), f"score for {tid}")
        feedback[tid] = str(item.get("feedback", ""))[:300]
    if reviewed_ids and not scores:
        raise ValidationError("judge scored none of the reviewed subtasks")
    return overall, scores, feedback
