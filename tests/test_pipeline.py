"""Pipeline behaviour without a real model. Everything here runs on the scripted provider
or on small fake models defined in this file."""

import json
import os
import socketserver
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pipeline import prompts
from pipeline.boundary import WorkerTimeout, call_with_timeout
from pipeline.graph import merge_results, run_pipeline
from pipeline.llm import OllamaLLM
from pipeline.parsing import ValidationError, extract_json, validate_judge, validate_plan
from pipeline.run import main as cli_main
from pipeline.scripted import ScriptedLLM

TASK = "Compare SQLite, PostgreSQL and DuckDB for a small analytics product."


class Recorder:
    """Wraps another fake model, recording every (role, user prompt) and optionally overriding replies."""

    name = "recorder"

    def __init__(self, inner=None, override=None):
        self.inner = inner or ScriptedLLM(worker_delay=0.05)
        self.override = override or (lambda role, system, user, schema: None)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system, user, schema=None):
        role = system.split("ROLE: ")[1].split()[0]
        self.prompts.append((role, user))
        reply = self.override(role, system, user, schema)
        if isinstance(reply, Exception):
            raise reply
        if reply is not None:
            return reply
        return self.inner.complete(system, user, schema)


# ---------- the scenarios the verifier relies on ----------

def test_healthy_run_is_complete_and_workers_overlap():
    t = run_pipeline(TASK, scenario="none")
    res = list(t["results"].values())
    assert t["status"] == "complete" and t["missing"] == [] and len(res) == len(t["plan"]) >= 2
    assert all(r["ok"] and r["attempts"] == 1 for r in res)
    assert any(a["started"] < b["ended"] and b["started"] < a["ended"]
               for i, a in enumerate(res) for b in res[i + 1:]), "workers never overlapped"


def test_transient_failure_is_retried_and_recovers():
    t = run_pipeline(TASK, scenario="transient")
    assert t["status"] == "complete" and t["results"]["t2"]["ok"] and t["results"]["t2"]["attempts"] == 2
    assert "simulated 503" in [c for c in t["calls"] if c["task_id"] == "t2"][0]["error"]


@pytest.mark.parametrize("scenario,needle", [("permanent", "injected permanent"),
                                             ("timeout", "timeout"),
                                             ("malformed", "invalid output")])
def test_permanent_failure_is_bounded_and_disclosed(scenario, needle):
    t = run_pipeline(TASK, scenario=scenario, timeout=0.5)
    r = t["results"]
    assert t["status"] == "degraded" and t["missing"] == ["t2"]
    assert r["t2"]["attempts"] == 3 and not r["t2"]["ok"]
    assert needle in r["t2"]["error"].lower()
    assert all(r[k]["ok"] and r[k]["attempts"] == 1 for k in ("t1", "t3")), "healthy workers disturbed"
    assert "t2" in t["final_answer"] and "does NOT cover" in t["final_answer"]


def test_timeout_really_bounds_waiting():
    t = run_pipeline(TASK, scenario="timeout", timeout=0.4)
    # three attempts at 0.4s each, plus backoff; the injected hang lasts 0.9s per attempt
    assert t["elapsed_s"] < 3.0, f"timeout did not bound the wait: {t['elapsed_s']}s"


def test_no_handling_crashes_and_writes_failed_trace():
    t = run_pipeline(TASK, scenario="permanent", handling=False)
    assert t["status"] == "failed" and t["final_answer"] == ""
    assert "injected permanent failure" in t["error"]
    # the siblings that finished in the crashed superstep are visible in the call log
    done = {c["task_id"] for c in t["calls"] if c["ok"] and c["role"] == "worker"}
    assert {"t1", "t3"} <= done


def test_cli_exit_codes_and_trace_file(tmp_path):
    out = tmp_path / "trace.json"
    assert cli_main([TASK, "--scenario", "permanent", "--llm", "scripted", "--out", str(out),
                     "--timeout", "0.5"]) == 0
    assert json.loads(out.read_text())["status"] == "degraded"
    out2 = tmp_path / "crash.json"
    assert cli_main([TASK, "--scenario", "permanent", "--no-handling", "--llm", "scripted",
                     "--out", str(out2)]) == 1
    assert json.loads(out2.read_text())["status"] == "failed"


# ---------- the boundary itself ----------

def test_call_with_timeout_returns_value_and_reraises():
    assert call_with_timeout(lambda: 42, 1.0) == 42
    with pytest.raises(KeyError):
        call_with_timeout(lambda: {}["x"], 1.0)
    with pytest.raises(WorkerTimeout):
        call_with_timeout(lambda: time.sleep(2), 0.1)


def test_hung_thread_does_not_keep_process_alive():
    code = ("import time; from pipeline.boundary import call_with_timeout, WorkerTimeout\n"
            "try:\n    call_with_timeout(lambda: time.sleep(60), 0.2)\nexcept WorkerTimeout as e:\n    print(e)\n")
    start = time.time()
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0 and "timeout" in proc.stdout
    assert time.time() - start < 10, "a hung worker thread blocked interpreter exit"


def test_blocking_http_call_is_bounded_by_timeout(monkeypatch):
    """A real blocking HTTP read (not a sleep in our code) must still be released on time."""

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            time.sleep(3)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    class Threaded(ThreadingHTTPServer):
        daemon_threads = True  # the slow handler must not hold up test teardown

        def server_bind(self):  # skip HTTPServer's reverse-DNS lookup (slow in some sandboxes)
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    server = Threaded(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_address[1]}")
        llm = OllamaLLM(timeout=0.3)
        start = time.time()
        with pytest.raises(Exception):
            call_with_timeout(lambda: llm.complete("ROLE: worker", "x"), 0.3)
        assert time.time() - start < 1.5
    finally:
        server.shutdown()
        server.server_close()


# ---------- reducer, parsing and validation ----------

def test_reducer_replaces_by_task_id_instead_of_duplicating():
    left = {"t1": {"ok": True}, "t2": {"ok": False, "attempts": 1}}
    merged = merge_results(left, {"t2": {"ok": True, "attempts": 2}})
    assert merged == {"t1": {"ok": True}, "t2": {"ok": True, "attempts": 2}}
    assert len(merged) == 2


def test_extract_json_handles_think_blocks_and_fences():
    assert extract_json('<think>hmm</think>```json\n{"finding": "x"}\n```') == {"finding": "x"}
    assert extract_json('Sure: {"a": 1} thanks') == {"a": 1}
    with pytest.raises(ValidationError):
        extract_json("no braces here")


def test_plan_is_clamped_to_four_and_needs_two():
    many = {"subtasks": [{"title": f"Task {i}", "instructions": "do it"} for i in range(6)]}
    assert len(validate_plan(many)) == 4
    with pytest.raises(ValidationError):
        validate_plan({"subtasks": [{"title": "Only one", "instructions": ""}]})


def test_judge_scores_must_be_integers_in_range_and_bools_rejected():
    ok = {"overall_score": 7, "subtasks": [{"task_id": "t1", "score": 8, "feedback": "fine"}]}
    assert validate_judge(ok, ["t1"])[1] == {"t1": 8}
    with pytest.raises(ValidationError):
        validate_judge({"overall_score": True, "subtasks": []}, ["t1"])
    with pytest.raises(ValidationError):
        validate_judge({"overall_score": 7, "subtasks": [{"task_id": "t1", "score": 11, "feedback": ""}]}, ["t1"])


# ---------- revision loop ----------

def test_revision_loop_runs_once_and_stops_at_cap():
    t = run_pipeline(TASK, scenario="none", weak_judge=True)
    assert t["verdict"]["revised"] == ["t1"]
    assert t["results"]["t1"]["revisions"] == 1
    assert "[revised]" in t["final_answer"]
    judge_calls = [c for c in t["calls"] if c["role"] == "judge"]
    assert len(judge_calls) == 2, "revision loop must stop after one round"
    assert t["status"] == "complete"


def test_failed_revision_keeps_the_earlier_good_finding():
    def fail_revisions(role, system, user, schema):
        if role == "worker" and "NOTES:" in user:
            return RuntimeError("revision model call exploded")
        return None

    llm = Recorder(ScriptedLLM(weak_judge=True, worker_delay=0.05), fail_revisions)
    t = run_pipeline(TASK, scenario="none", llm_obj=llm)
    r = t["results"]["t1"]
    assert r["ok"] and r["revisions"] == 0 and "revised" not in r["finding"]
    assert "exploded" in r["revision_error"]
    assert t["status"] == "complete"


# ---------- the guarantees enforced in code ----------

def test_judge_prompt_names_the_failed_task():
    llm = Recorder()
    run_pipeline(TASK, scenario="permanent", llm_obj=llm, timeout=0.5)
    judge_prompts = [u for role, u in llm.prompts if role == "judge"]
    assert judge_prompts and "MISSING t2:" in judge_prompts[0]


def test_gap_is_disclosed_even_when_the_model_omits_it():
    def omit(role, system, user, schema):
        if role == "synthesizer":
            return '{"answer": "A confident answer that says nothing about the missing piece."}'
        return None

    t = run_pipeline(TASK, scenario="permanent", llm_obj=Recorder(override=omit), timeout=0.5)
    assert "t2" in t["final_answer"] and t["status"] == "degraded"


def test_planner_failure_writes_failed_trace():
    t = run_pipeline(TASK, llm_obj=Recorder(override=lambda role, *a: "not json at all" if role == "planner" else None))
    assert t["status"] == "failed" and t["final_answer"] == ""
    assert t["error"].startswith("planner failed after 3 attempts")


def test_judge_failure_is_disclosed_not_hidden():
    t = run_pipeline(TASK, llm_obj=Recorder(override=lambda role, *a: "garbage" if role == "judge" else None))
    assert t["status"] == "complete" and t["verdict"]["status"] == "unavailable"
    assert "could not score" in t["final_answer"]


def test_all_workers_failing_is_failed_not_degraded():
    t = run_pipeline(TASK, llm_obj=Recorder(override=lambda role, *a: RuntimeError("down") if role == "worker" else None))
    assert t["status"] == "failed" and t["final_answer"] == ""
    assert all(not r["ok"] and r["attempts"] == 3 for r in t["results"].values())


def test_synthesis_failure_falls_back_to_joined_findings():
    t = run_pipeline(TASK, llm_obj=Recorder(override=lambda role, *a: "nope" if role == "synthesizer" else None))
    assert t["status"] == "complete" and "Model synthesis failed" in t["final_answer"]
    assert "Key facts" in t["final_answer"]


def test_hanging_workers_all_time_out_quickly():
    class Hang(ScriptedLLM):
        def complete(self, system, user, schema=None):
            if "ROLE: worker" in system:
                time.sleep(5)
            return super().complete(system, user, schema)

    start = time.time()
    t = run_pipeline(TASK, llm_obj=Hang(), timeout=0.3)
    assert t["status"] == "failed"
    assert time.time() - start < 4.0


def test_planner_output_drives_task_ids_not_the_model():
    class Five(ScriptedLLM):
        def complete(self, system, user, schema=None):
            if "ROLE: planner" in system:
                return '{"subtasks": [' + ",".join(
                    f'{{"title": "Subtask {i}", "instructions": "x"}}' for i in range(5)) + "]}"
            return super().complete(system, user, schema)

    t = run_pipeline(TASK, llm_obj=Five(worker_delay=0.01))
    assert [p["task_id"] for p in t["plan"]] == ["t1", "t2", "t3", "t4"]
    assert t["status"] == "complete"
