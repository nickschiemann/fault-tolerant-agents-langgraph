# Fault-tolerant multi-agent pipeline in LangGraph

[![tests](https://github.com/nickschiemann/fault-tolerant-agents-langgraph/actions/workflows/tests.yml/badge.svg)](https://github.com/nickschiemann/fault-tolerant-agents-langgraph/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Design question.** When one of several parallel agents fails, how can a pipeline still finish, and say honestly what is missing?

**Short answer:** failures are contained at a worker boundary (timeout, bounded retry), results merge through a keyed reducer, and code, not the model, enforces that the final answer discloses the gap.

A planner splits a task into 2 to 4 subtasks. Workers handle them in parallel. A judge scores the output, and one capped revision round can send weak findings back. The point of the project is what happens when one worker fails: the failure is caught, retried if it is worth retrying, and if it still fails, the final answer says so and names the missing subtask.

Run it with a deterministic fake model, or with a local model (Ollama, `qwen3:8b`).

## Architecture

```
                         task
                          |
                     [planner]          2 to 4 subtasks; ids t1..tn assigned in code
                          |
          Send one worker per subtask (all in the same superstep)
          +---------------+---------------+
          |               |               |
     [worker t1]     [worker t2]     [worker t3]   each attempt: timeout, validation,
          |               |               |        failures returned as records, not raised
          +---------------+---------------+
                          |
                     [collect]          join: waits for every worker in the superstep
                          |
        failed subtasks with attempts left? --yes--> Send retry for ONLY those --> workers
                          | no
                   [synthesize]         draft answer from the findings that succeeded
                          |
                      [judge]           scores each finding 1-10 and the draft
                          |
          weak finding (< 6) and first round? --yes--> Send revise --> [reviser]
                          | no                                             |
                          |                                        [revise_collect]
                          |                                                |
                          |                                  back to [synthesize], once
                          v
                     [finalize]         computes `missing` in code; adds a gap notice
                          |             naming every missing task id; sets the status
                          v
                    END: complete | degraded | failed
```

Files:

| File | What it does |
|---|---|
| `pipeline/graph.py` | State, the graph, the worker boundary, routing, finalize, `run_pipeline()` |
| `pipeline/boundary.py` | `call_with_timeout()`: the time limit that really stops the caller waiting |
| `pipeline/parsing.py` | Output validation: JSON extraction, plan clamp to 2 to 4, score ranges |
| `pipeline/faults.py` | Fault scenarios. Faults hit only task `t2`, in front of the real model call |
| `pipeline/scripted.py` | Deterministic fake model by role (`--llm scripted`) |
| `pipeline/prompts.py` | Prompts and JSON schemas per role |
| `pipeline/llm.py` | The shared model layer, unchanged (`get_llm()`) |
| `pipeline/run.py` | CLI. Writes the trace JSON, including on failure |
| `demo.py` | Runs every scenario and prints a timeline per worker |
| `tests/test_pipeline.py` | 25 pytest tests, no real model needed |

## Failure handling

| Failure | Detection | Response | What the user sees |
|---|---|---|---|
| Transient error (for example a 503) | The worker catches the exception and returns `ok: false` with the error text | Retry only that worker, after a short pause. Max 3 attempts per subtask | Trace shows `t2` attempt 1 failed, attempt 2 `ok`. Status `complete`. Final answer has no gap |
| Permanent error | Same as above, on every attempt | After 3 attempts the subtask is `missing`. Healthy workers are untouched | Status `degraded`. The judge sees a `MISSING t2` line. Final answer ends with a gap notice that names `t2` |
| Timeout (hung or slow call) | Each attempt runs in a daemon thread. The worker stops waiting after the per-attempt timeout, whether or not the call has returned | Same as a permanent error. The thread may keep running in the background, but the graph does not wait for it | Error `timeout after 1.0s` in the trace. Status `degraded`. Gap notice names `t2`. Process exits normally |
| Malformed output (not JSON, wrong shape, score out of range) | `parsing.py` validates every worker output before use | Counts as a failed attempt and is retried like any other error | Error `invalid output: ...`. Status `degraded` if it never produces valid JSON |
| Planner fails | Output validation fails 3 times in a row | Run stops with status `failed`. There is nothing to plan, so there is no partial answer | Trace written with `status: failed`, `error` set and an empty `final_answer`. Exit code 1 |
| Judge fails | Output validation fails 2 times | The draft ships without a score | `verdict.status: unavailable`. Final answer says it is unreviewed. Status follows the subtasks |
| Synthesizer fails | Output validation fails 2 times | Falls back to listing the raw findings. In a revision pass, keeps the earlier draft | Final answer says synthesis failed and lists the findings. Status follows the subtasks |
| Every worker fails | No subtask has a valid finding | Status `failed`, no answer | Trace `status: failed`, `final_answer: ""` |
| Revision fails | A revision call errors | The earlier good finding is kept. The error is recorded in `revision_error` | Finding unchanged. The trace shows the error |
| Model ignores the gap rule | `finalize` checks that each missing id appears in the answer and adds it if not | The gap notice is added in code. It does not depend on the model | Gap notice always names the task id, even if the model's text does not |
| Crash (no handling) | `--no-handling` turns off the worker boundary | The first raw exception stops the superstep. `run_pipeline` catches it, writes the trace, and exits 1 | `status: failed`. `error` names the exception. `finished_but_lost` lists workers that finished in that superstep but whose results never reached state |

Two things that are easy to get wrong, and what the code does about them:

- **Exceptions in a parallel superstep.** One uncaught exception in a worker fails the whole superstep: the healthy workers' results are lost too. That is why the worker catches its own errors and returns a record. `--no-handling` shows the alternative.
- **Retries replace, they do not duplicate.** Results are stored in a dict keyed by task id, with a reducer that merges by key. A retry writes `t2` again and overwrites the old record. The results never contain two records for one task.

## How to run

Set up:

```bash
git clone https://github.com/nickschiemann/fault-tolerant-agents-langgraph.git
cd fault-tolerant-agents-langgraph
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

One run:

```bash
.venv/bin/python -m pipeline.run "Compare SQLite, PostgreSQL and DuckDB for a small analytics product." \
    --scenario permanent --llm scripted --out trace.json
```

`--scenario` is one of `none`, `transient`, `permanent`, `timeout`, `malformed`. Add `--no-handling` for the contrast run. `--llm` is `scripted`, `ollama` or `anthropic`. Exit code is 0 for complete or degraded runs and 1 for failed runs. The trace is written in every case.

All scenarios with a timeline per worker (scripted, about 10 seconds):

```bash
.venv/bin/python demo.py
```

Tests (no real model needed, about 15 seconds):

```bash
.venv/bin/python -m pytest -q
```

Live model: `ollama pull qwen3:8b`, then add `--llm ollama`. The default per-attempt timeout is 300 seconds. Change it with `--timeout`.

Anthropic: `--llm anthropic` uses `pipeline/llm.py` with `ANTHROPIC_API_KEY` set. **Not tested here**, because no key was available.

## Sample output

Source labels: **scripted** means the deterministic fake model. **live** means `qwen3:8b` through Ollama on this machine. Files are in `samples/`. The live runs are single illustrative runs, not an evaluation.

### Scripted: demo timeline (`samples/demo_scripted_output.txt`, excerpts)

```
=== scenario: permanent
  status=degraded  missing=['t2']  elapsed=0.732s
  worker            timeline                                                  outcome
  t1 try 1          |███████████████████████                                 | ok
  t2 try 1          |█                                                       | FAILED: injected permanent failure in t2 (attempt 1)
  t2 try 2          |                                       █                | FAILED: injected permanent failure in t2 (attempt 2)
  t2 try 3          |                                                       █| FAILED: injected permanent failure in t2 (attempt 3)
  t3 try 1          |███████████████████████                                 | ok
  final answer: [draft] Based on 2 completed subtask(s): Key facts; Recommendation.
  disclosed: Gap disclosure: this answer does NOT cover the following subtask(s), which failed after retries:

=== scenario: timeout
  status=degraded  missing=['t2']  elapsed=3.434s
  t2 try 1          |████████████████                                        | FAILED: timeout after 1.0s
  t2 try 2          |                   █████████████████                    | FAILED: timeout after 1.0s
  t2 try 3          |                                       █████████████████| FAILED: timeout after 1.0s

=== CONTRAST scenario: permanent, handling OFF (--no-handling)
  status=failed  missing=['t1', 't2', 't3']  elapsed=0.314s
  t1 try 1          |███████████████████████████████████████████████████████ | ok
  t2 try 1          |█                                                       | FAILED: injected permanent failure in t2 (attempt 1)
  t3 try 1          |████████████████████████████████████████████████████████| ok
  run error: injected permanent failure in t2 (attempt 1)
  finished but lost with the crashed superstep: t1, t3
  final answer: (none)
```

In the contrast run, `t1` and `t3` finished successfully, but their results were lost when the superstep crashed. The trace shows that, and it is why the handled run is the one you would ship.

### Live: `qwen3:8b` via Ollama (`samples/live_qwen3_none.json`, `samples/live_qwen3_permanent.json`)

Healthy run, timings from the trace (seconds from first call):

```
planner      -    try1  start 0.0   end 6.6   ok
worker       t1   try1  start 6.6   end 23.3  ok
worker       t2   try1  start 6.6   end 28.3  ok
worker       t3   try1  start 6.6   end 32.5  ok
synthesizer  -    try1  start 32.5  end 55.0  ok
judge        -    try1  start 55.0  end 75.5  ok
status: complete, judge overall score 9
```

The three workers started together but finished one after another. Ollama serves one request at a time by default, so "parallel" here is concurrent scheduling, not parallel model compute.

Permanent failure of `t2`, live (`samples/live_qwen3_permanent.json`, status `degraded`):

```
worker       t2   try1  start 23.0  end 23.0  ERR injected permanent failure in t2 (attempt 1)
worker       t1   try1  start 23.0  end 31.8  ok
worker       t3   try1  start 23.0  end 27.8  ok
worker       t2   try2  start 32.8  end 32.8  ERR (attempt 2)   <- waited for t1, the slowest sibling
worker       t2   try3  start 33.8  end 33.8  ERR (attempt 3)
```

Final answer, last lines:

```
PostgreSQL, while not discussed here, typically provides robust features and scalability ...

Gap disclosure: this answer does NOT cover the following subtask(s), which failed after retries:
- t2 (Evaluate PostgreSQL): injected permanent failure in t2 (attempt 3)
```

The first live run of this case did not behave this well: the model wrote a full PostgreSQL section even though it had been told `t2` was missing. The code-enforced disclosure still named `t2`. The prompt was tightened afterwards. It now says "not discussed here", but the model still adds some outside knowledge. So the prompt reduces the problem, and the code check is what guarantees the disclosure.


## Limitations

- **A timed-out thread is not killed.** Python cannot stop a thread. The worker stops waiting on time, and the thread is a daemon, so it never blocks exit. For HTTP, the same timeout is passed to the HTTP client, so the socket closes when the bound is reached. Still, a request already sent to Ollama may keep the model busy for a moment.
- **Ollama queues requests.** The default Ollama server handles one request at a time, so the three workers queue. Time spent waiting in that queue counts against the per-attempt timeout. A live timeout of 300 seconds is generous for that reason. If another process is using the same Ollama server, timeouts can come from contention, not from a broken worker.
- **Retries wait for the slowest sibling.** Retries are graph-level and happen at a join. A failed subtask is retried only after every other worker in that round finishes.
- **A crash loses the whole round's results.** In the `--no-handling` case, the results of workers that finished in the same superstep are lost. They appear in `finished_but_lost` and in the call log, not in `results`.
- **The judge is the same model family as the workers.** It grades its own kind of output. Scores are a sanity check, not a benchmark.
- **Revision is decided in code.** The judge returns numbers only. Routing sends any finding scored under 6 back once; the judge does not decide that.
- **The synthesizer can still add outside knowledge.** The prompt forbids it, and the trace shows it can happen anyway. The gap notice is what the user can rely on.
- **Anthropic path is untested.** `llm.py` supports it, and the schemas stick to a conservative subset, but there was no API key to test with.
- **Structured output is trusted only after validation.** Schemas are passed to the model, but every field is checked again in code. Counts and score ranges are enforced in code only.
- **No checkpointing or persistence.** A crash means starting the run again. LangGraph supports checkpointers, but they are not wired in.
- **Scripted mode is not a quality test.** Its answers are placeholders. It exists to test control flow, timing and failure handling.

## Development

Built with AI assistance (Claude). Reported numbers come from the scripts and result files in this repository.

## Licence

Code: [MIT](LICENSE). Third-party models and datasets keep their own licences.
