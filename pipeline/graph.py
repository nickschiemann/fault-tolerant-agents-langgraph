"""The LangGraph pipeline.

    START -> planner -> (Send one worker per subtask) -> worker -> collect
    collect -> (Send retries for failed workers only, while attempts remain) -> worker -> collect
    collect -> synthesize -> judge -> (Send revisions for weak findings, at most one round) -> reviser -> revise_collect -> synthesize
    judge -> finalize -> END

Failure handling lives in code, not in the models:
  * workers catch their own errors and return a structured failure record;
  * each attempt is bounded by a timeout that really stops the caller waiting;
  * outputs are validated before use;
  * results are keyed by task id in a reducer, so a retry replaces a record;
  * finalize computes ``missing`` and writes the gap notice naming each task id.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import prompts
from .boundary import InjectedFault, WorkerTimeout, call_with_timeout
from .faults import SCENARIOS, fault_for
from .llm import get_llm
from .parsing import (
    ValidationError,
    extract_json,
    validate_answer,
    validate_finding,
    validate_judge,
    validate_plan,
)
from .scripted import ScriptedLLM

MAX_ATTEMPTS = 3  # per subtask: one try plus two bounded retries
REVISE_BELOW = 6  # subtask scores under this are sent back once
MAX_REVISION_ROUNDS = 1
DEFAULT_TIMEOUTS = {"scripted": 1.0, "ollama": 300.0, "anthropic": 120.0}


class PipelineError(RuntimeError):
    """A stage failed in a way the run cannot recover from."""


def merge_results(left: dict | None, right: dict | None) -> dict:
    """Reducer keyed by task id: a later record for the same id replaces the earlier one."""
    return {**(left or {}), **(right or {})}


class PipelineState(TypedDict, total=False):
    task: str
    plan: list[dict]
    results: Annotated[dict, merge_results]
    draft: str
    draft_source: str
    verdict: dict
    revise_targets: list[str]
    revision_round: int
    final_answer: str
    status: str
    missing: list[str]


@dataclass
class Runtime:
    task: str
    llm: Any
    timeout: float
    handling: bool
    scenario: str
    backoff: float
    calls: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def log(self, **entry: Any) -> None:
        with self.lock:
            self.calls.append(entry)


def describe(exc: BaseException) -> str:
    if isinstance(exc, (WorkerTimeout, ValidationError, InjectedFault, PipelineError)):
        return str(exc) if not isinstance(exc, ValidationError) else f"invalid output: {exc}"
    return f"{type(exc).__name__}: {exc}"


def _one_attempt(rt: Runtime, role: str, system: str, user: str, schema: dict,
                 validate, *, bounded: bool = True, fault: str | None = None,
                 task_id: str | None = None, attempt: int = 1):
    """One model call. Returns validated output (or raw text if validate is None); raises on failure."""
    started = time.time()

    def call() -> str:
        if fault == "permanent":
            raise InjectedFault(f"injected permanent failure in {task_id} (attempt {attempt})")
        if fault == "transient":
            raise InjectedFault(f"injected transient failure in {task_id} (attempt {attempt}): simulated 503 from model server")
        if fault == "hang":
            time.sleep(rt.timeout + 0.5)  # a finite stall that outlasts the timeout
            raise InjectedFault(f"injected hang in {task_id} ended after the timeout window")
        text = rt.llm.complete(system, user, schema)
        if fault == "malformed":
            text = "Sure! Here is my answer in prose: the choice is probably fine, no JSON here."
        return text

    try:
        text = call_with_timeout(call, rt.timeout) if bounded else call()
        out = validate(extract_json(text)) if validate else text
    except Exception as exc:
        rt.log(role=role, task_id=task_id, attempt=attempt, started=started, ended=time.time(),
               ok=False, error=describe(exc))
        raise
    rt.log(role=role, task_id=task_id, attempt=attempt, started=started, ended=time.time(), ok=True, error=None)
    return out


def _call_role(rt: Runtime, role: str, system: str, user: str, schema: dict, validate, max_attempts: int):
    """Bounded retry for the non-worker agents (planner, synthesizer, judge)."""
    last: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _one_attempt(rt, role, system, user, schema, validate, attempt=attempt)
        except Exception as exc:
            last = exc
    assert last is not None
    raise last


def _subtask_text(state: PipelineState) -> tuple[list, list]:
    """Return (findings, missing) for the planned subtasks, in plan order."""
    results = state.get("results", {})
    findings, missing = [], []
    for st in state["plan"]:
        rec = results.get(st["task_id"], {})
        if rec.get("ok"):
            findings.append((st["task_id"], st["title"], rec["finding"]))
        else:
            missing.append((st["task_id"], st["title"], rec.get("error") or "no result"))
    return findings, missing


def build_graph(rt: Runtime):
    def planner(state: PipelineState) -> dict:
        try:
            subtasks = _call_role(rt, "planner", prompts.PLANNER_SYSTEM, prompts.planner_user(rt.task),
                                  prompts.PLAN_SCHEMA, validate_plan, max_attempts=3)
        except Exception as exc:
            raise PipelineError(f"planner failed after 3 attempts: {describe(exc)}") from exc
        plan = [{"task_id": f"t{i}", **s} for i, s in enumerate(subtasks, start=1)]
        return {"plan": plan, "results": {}, "revision_round": 0, "revise_targets": [], "verdict": {}}

    def fan_out(state: PipelineState) -> list[Send]:
        return [
            Send("worker", {"mode": "first", "subtask": st, "attempt": 1,
                            "first_started": None, "feedback": None, "previous": None})
            for st in state["plan"]
        ]

    def make_worker(role: str):
        def worker(payload: dict) -> dict:
            st, tid, mode = payload["subtask"], payload["subtask"]["task_id"], payload["mode"]
            attempt, prev = payload["attempt"], payload.get("previous") or {}
            attempt_started = time.time()
            first = payload.get("first_started") or attempt_started
            fault = fault_for(rt.scenario, tid, attempt) if mode != "revise" else None
            if mode != "revise" and attempt > 1 and rt.backoff:
                time.sleep(rt.backoff)
            user = prompts.worker_user(rt.task, st, payload.get("feedback"), prev.get("finding") if mode == "revise" else None)

            if rt.handling:
                try:
                    finding = _one_attempt(rt, role, prompts.WORKER_SYSTEM, user, prompts.FINDING_SCHEMA,
                                           validate_finding, fault=fault, task_id=tid, attempt=attempt)
                    ok, error = True, None
                except Exception as exc:  # the worker boundary: failures become records, never crashes
                    finding, ok, error = None, False, describe(exc)
            else:
                # contrast run: no timeout, no catch, no validation, so the first error escapes the superstep
                finding = _one_attempt(rt, role, prompts.WORKER_SYSTEM, user, prompts.FINDING_SCHEMA, None,
                                       bounded=False, fault=fault, task_id=tid, attempt=attempt)
                ok, error = True, None

            now = time.time()
            if mode == "revise":
                # a failed revision keeps the earlier good finding; it never overwrites it
                if ok:
                    record = {**prev, "finding": finding, "revisions": prev.get("revisions", 0) + 1,
                              "revision_error": None, "ended": now}
                else:
                    record = {**prev, "revision_error": error, "ended": now}
            else:
                record = {"ok": ok, "attempts": attempt, "error": error, "started": first, "ended": now,
                          "finding": finding, "revisions": 0, "title": st["title"]}
            return {"results": {tid: record}}

        return worker

    def after_workers(state: PipelineState):
        """Join point. Retry only the failed subtasks, and only while attempts remain."""
        results = state.get("results", {})
        retries = []
        for st in state["plan"]:
            rec = results.get(st["task_id"], {})
            if not rec.get("ok") and rec.get("attempts", 0) < MAX_ATTEMPTS:
                retries.append(Send("worker", {
                    "mode": "retry", "subtask": st, "attempt": rec["attempts"] + 1,
                    "first_started": rec["started"], "feedback": f"previous attempt failed: {rec['error']}",
                    "previous": None,
                }))
        if retries:
            return retries
        if any(rec.get("ok") for rec in results.values()):
            return "synthesize"
        return "finalize"

    def synthesize(state: PipelineState) -> dict:
        findings, missing = _subtask_text(state)
        rnd = state.get("revision_round", 0)
        notes = None
        if rnd:
            fb = state.get("verdict", {}).get("feedback", {})
            notes = " ".join(f"{tid}: {fb[tid]}" for tid in fb)
        user = prompts.synth_user(rt.task, findings, [m[0] for m in missing], notes)
        try:
            answer = _call_role(rt, "synthesizer", prompts.SYNTH_SYSTEM, user, prompts.ANSWER_SCHEMA,
                                validate_answer, max_attempts=2)
            return {"draft": answer, "draft_source": "model"}
        except Exception as exc:
            if rnd and state.get("draft"):
                # a failed revision keeps the earlier draft
                return {"draft_source": f"kept previous draft: {describe(exc)}"}
            joined = "\n".join(f"- {title} ({tid}): {text}" for tid, title, text in findings)
            return {"draft": "Model synthesis failed, so the subtask findings are listed directly:\n" + joined,
                    "draft_source": f"fallback join: {describe(exc)}"}

    def judge(state: PipelineState) -> dict:
        findings, missing = _subtask_text(state)
        reviewed = [tid for tid, _, _ in findings]
        results = state.get("results", {})
        rnd = state.get("revision_round", 0)
        user = prompts.judge_user(rt.task, state.get("draft", ""), findings, missing)
        try:
            overall, scores, feedback = _call_role(
                rt, "judge", prompts.JUDGE_SYSTEM, user, prompts.JUDGE_SCHEMA,
                lambda obj: validate_judge(obj, reviewed), max_attempts=2)
        except Exception as exc:
            return {"verdict": {"status": "unavailable", "error": describe(exc), "overall_score": None,
                                "subtask_scores": {}, "feedback": {}, "revised": []},
                    "revise_targets": []}
        weak = []
        if rnd < MAX_REVISION_ROUNDS:
            weak = [tid for tid in reviewed
                    if tid in scores and scores[tid] < REVISE_BELOW and results[tid].get("revisions", 0) == 0]
        already = state.get("verdict", {}).get("revised", [])  # cumulative, so the trace keeps the revision record
        update: dict = {
            "verdict": {"status": "scored", "error": None, "overall_score": overall,
                        "subtask_scores": scores, "feedback": feedback, "revised": already + weak},
            "revise_targets": weak,
        }
        if weak:
            update["revision_round"] = rnd + 1
        return update

    def route_after_judge(state: PipelineState):
        targets = state.get("revise_targets") or []
        if not targets:
            return "finalize"
        plan = {st["task_id"]: st for st in state["plan"]}
        feedback = state.get("verdict", {}).get("feedback", {})
        return [Send("reviser", {"mode": "revise", "subtask": plan[tid], "attempt": 1, "first_started": None,
                                 "feedback": feedback.get(tid), "previous": state["results"][tid]})
                for tid in targets]

    def finalize(state: PipelineState) -> dict:
        results = state.get("results", {})
        missing_ids = [st["task_id"] for st in state["plan"] if not results.get(st["task_id"], {}).get("ok")]
        completed = [st["task_id"] for st in state["plan"] if results.get(st["task_id"], {}).get("ok")]
        if not completed:
            return {"final_answer": "", "status": "failed", "missing": missing_ids}

        parts = [state.get("draft", "").strip()]
        if missing_ids:
            lines = [f"- {st['task_id']} ({st['title']}): {results[st['task_id']]['error']}"
                     for st in state["plan"] if st["task_id"] in missing_ids]
            parts.append("Gap disclosure: this answer does NOT cover the following subtask(s), which failed "
                         "after retries:\n" + "\n".join(lines))
        verdict = state.get("verdict", {})
        if verdict.get("status") != "scored":
            parts.append(f"Note: the judge could not score this answer ({verdict.get('error')}); it is unreviewed.")
        final = "\n\n".join(p for p in parts if p)
        for tid in missing_ids:  # enforced in code: the notice must name every missing task id
            if tid not in final:
                final += f"\n\nGap disclosure: {tid} is missing."
        return {"final_answer": final, "status": "degraded" if missing_ids else "complete", "missing": missing_ids}

    g = StateGraph(PipelineState)
    g.add_node("planner", planner)
    g.add_node("worker", make_worker("worker"))
    g.add_node("reviser", make_worker("reviser"))
    g.add_node("collect", lambda state: {})  # join: waits for every worker in the superstep
    g.add_node("synthesize", synthesize)
    g.add_node("judge", judge)
    g.add_node("revise_collect", lambda state: {})
    g.add_node("finalize", finalize)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out)
    g.add_edge("worker", "collect")
    g.add_conditional_edges("collect", after_workers)
    g.add_edge("synthesize", "judge")
    g.add_conditional_edges("judge", route_after_judge)
    g.add_edge("reviser", "revise_collect")
    g.add_edge("revise_collect", "synthesize")
    g.add_edge("finalize", END)
    return g.compile()


def make_llm(name: str, timeout: float, weak_judge: bool = False):
    """'scripted' is the deterministic fake; ollama/anthropic go through the unchanged llm.get_llm()."""
    if name == "scripted":
        return ScriptedLLM(weak_judge=weak_judge)
    return get_llm(name, timeout=timeout)


def run_pipeline(task: str, *, scenario: str = "none", handling: bool = True, llm: str = "scripted",
                 timeout: float | None = None, weak_judge: bool = False, llm_obj=None,
                 backoff: float | None = None) -> dict:
    """Run the graph once and return the trace dict. Never raises: crashes become status 'failed'."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    timeout = timeout if timeout is not None else DEFAULT_TIMEOUTS.get(llm, 300.0)
    started = time.time()
    rt = None
    last: dict = {}
    error: str | None = None
    llm_name = llm
    try:
        model = llm_obj or make_llm(llm, timeout, weak_judge)
        llm_name = getattr(model, "name", llm)
        rt = Runtime(task=task, llm=model, timeout=timeout, handling=handling, scenario=scenario,
                     backoff=backoff if backoff is not None else (0.2 if llm == "scripted" else 1.0))
        graph = build_graph(rt)
        init = {"task": task, "results": {}, "revision_round": 0, "revise_targets": [], "verdict": {}}
        for state in graph.stream(init, {"recursion_limit": 60}, stream_mode="values"):
            last = state
    except Exception as exc:
        error = describe(exc)

    plan = last.get("plan", [])
    results = last.get("results", {})
    if error is None and "status" in last:
        status, final_answer, missing = last["status"], last["final_answer"], last["missing"]
    else:
        status, final_answer = "failed", ""
        missing = [st["task_id"] for st in plan if not results.get(st["task_id"], {}).get("ok")]
    calls = sorted(rt.calls, key=lambda c: c["started"]) if rt else []
    # workers that finished in a superstep that then crashed: their results never reached state
    finished_but_lost = sorted({c["task_id"] for c in calls if c["ok"] and c["role"] == "worker"
                                and not results.get(c["task_id"], {}).get("ok")}) if error else []
    return {
        "scenario": scenario,
        "status": status,
        "plan": plan,
        "results": results,
        "verdict": last.get("verdict", {}),
        "final_answer": final_answer,
        "missing": missing,
        "llm": llm_name,
        "handling": handling,
        "error": error,
        "timeout_s": timeout,
        "elapsed_s": round(time.time() - started, 3),
        "finished_but_lost": finished_but_lost,
        "calls": calls,
    }
