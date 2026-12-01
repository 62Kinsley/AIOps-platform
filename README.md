# AIOps-platform

Root cause analysis (RCA) for microservice systems, built on the
[RCAEval](https://github.com/phamquiluan/RCAEval) benchmark (WWW 2025): 735 failure
cases from Online Boutique, Sock Shop and Train Ticket, with metrics, logs and traces.

**Phase 1 — RCAEval data pipeline:** download the cases, read metrics, logs and
traces into pandas, and isolate the ground truth so an RCA method can't see the answer.

**Phase 2 — MCP servers:** a Monitoring server and a Knowledge server give an LLM agent
seven read-only tools to investigate one case ([below](#phase-2--mcp-servers)).

**Evaluation:** `aiops-eval` scores any RCA method the way RCAEval does, with a fixed
dev/test split and two baselines that need no LLM ([below](#evaluation-and-baselines)).

**RCA agent:** an LLM agent that investigates each case through the seven tools only,
run on Claude Code's headless mode ([below](#rca-agent)).

**Model comparison and ablations:** the same agent on smaller models and with tools taken
away, to see where its accuracy comes from ([below](#model-comparison-and-ablations)).

**LLM-as-a-judge:** an LLM reads each answer, its evidence and the data the tools returned,
and judges whether the answer was right for the right reasons
([below](#llm-as-a-judge)).

**Dashboard:** React, TypeScript, FastAPI and PostgreSQL. It shows every run's scores,
replays the agents' investigations step by step, and runs the agent live on a case
([below](#dashboard)).

## Quickstart

```bash
uv sync
uv run aiops-data download --all          # 735 cases, 3.4 GB (or: -d RE2-OB, --max-reps 1, ...)
uv run aiops-data build                   # blind views + ground-truth tables + leakage audit
uv run aiops-data inspect                 # what is downloaded / built
uv run aiops-data inspect RE2-OB-0078b4ee # load one case's metrics, logs and traces
uv run aiops-monitoring-server            # MCP servers (stdio); see Phase 2 below
uv run aiops-knowledge-server
uv run aiops-eval run anomaly             # score the no-LLM baseline on every case
uv run pytest
```

Data goes to `./data` (or `$AIOPS_DATA_DIR`). Downloads come from the Parquet copy on
[Hugging Face](https://huggingface.co/datasets/phamquiluan/RCAEval), pinned to one
dataset commit. They resume where they stopped and skip files already on disk. `build`
rebuilds a dataset from scratch (all 735 cases take a few seconds) and keeps its case ids.

## Data layout

The pipeline keeps three zones apart:

```
data/
├── raw/rcaeval/     LABEL-BEARING  Hugging Face mirror; directory names are the answers
│   ├── cases.parquet                 (re2ob_checkoutservice_cpu_1 = service + fault)
│   └── re2ob_checkoutservice_cpu_1/{metrics,logs,traces}.parquet, inject_time.txt
├── labels/          LABEL-BEARING  for evaluators only
│   ├── RE2-OB.parquet                ground truth, one row per case_id
│   └── RE2-OB.json                   salt, source revision, leakage audit
└── blind/           LABEL-FREE     the only zone an RCA method reads
    └── RE2-OB/
        ├── manifest.json             case ids, candidate services
        └── cases/RE2-OB-0078b4ee/
            ├── metrics.parquet       byte-identical copies of the raw telemetry
            ├── logs.parquet
            ├── traces.parquet
            └── case.json             inject time, time range, files, row counts
```

## Using it from code

An RCA method sees only the blind view:

```python
from aiops.data import BlindDataset

for case in BlindDataset.open("RE2-OB"):
    metrics = case.metrics                    # index: time (unix s); one column per {service}_{metric}
    normal = metrics[metrics.index < case.inject_time]
    faulty = metrics[metrics.index >= case.inject_time]
    logs, traces = case.logs, case.traces     # None when the system records none
    span_p90 = traces.groupby("service")["duration_us"].quantile(0.9)
```

An evaluator joins predictions to the labels by `case_id`:

```python
from aiops.data.ground_truth import load_labels

labels = load_labels("data/labels", "RE2-OB")   # indexed by case_id
labels.loc["RE2-OB-0078b4ee", ["root_cause_service", "fault", "indicator"]]
```

## Telemetry readers

`aiops.data.readers` normalises each source. All three share one clock: `time` is
int64 unix seconds, the unit of the metrics and of the inject time.

| Source | Frame | Notes |
|---|---|---|
| `read_metrics` | index `time`; float64 columns `{service}_{metric}` | ~1 sample/s. Nulls mean "not observed" and are kept; `fill=True` forward-fills, back-fills, then zero-fills (RCAEval's convention). `metrics_long()` gives `time, service, metric, value`. |
| `read_logs` | `time, service, message` | Sorted by time. A missing message becomes `""`, so log volume stays intact. |
| `read_traces` | `time, start_time_us, duration_us, trace_id, span_id, parent_span_id, service, operation, method, status_code` | Sorted by start time. Root spans have a null parent. `status_code` is nullable: Train Ticket records none, Online Boutique uses gRPC codes (0 = OK). |

Service names match across sources. RE2-OB traces call the frontend `frontendservice`, and
the reader maps that to `frontend`, its name in the metrics and logs. A scan of all 735
cases found no other mismatch. Sock Shop records no traces, RE1 has metrics only, and
`re2tt_ts-auth-service_cpu_1` has no logs.

## Ground-truth isolation

A raw case gives away its answer in several ways. `aiops-data build` closes each one:

| Leak | How the blind view handles it |
|---|---|
| Directory name `re2ob_checkoutservice_cpu_1` | Renamed to `RE2-OB-<8 hex>`, a prefix of HMAC-SHA256(salt, name). The salt is random, stored only in `labels/`, and reused on rebuild, so ids stay stable. A plain hash of the public case names could be recomputed. |
| `cases.parquet`, `root_cause.txt` (the root-cause log line in 8 RE3-SS cases) | Not copied. Their content goes to `labels/`. |
| `inject_time.txt` | Its value moves to `case.json`. RCAEval gives the inject time to RCA methods as the anomaly-detection time, so it is an input. Note that it is always the midpoint of the window. |
| File inode numbers and timestamps | Telemetry is **copied**, in case-id order. A hardlink, which RCAEval's own export uses, keeps the raw file's inode and mtime. On the mirror both follow the alphabetical order of the answer-bearing names (rank correlation 0.90–1.00), so `ls -li` would undo the renaming. `--hardlink` saves the 3.2 GB but the audit flags it. |

Every build audits its own output before swapping it in. It aborts if a file other than
telemetry or `case.json` is present, or if a raw case name appears in any path, JSON file
or Parquet metadata. It also reports two properties of the benchmark data itself that a
method could exploit (⚠ = flagged):

| Dataset | Cases | Column-presence cheat AC@1 (random) | Back-to-back cases with same label (chance) | Metric columns common to all cases |
|---|---:|---:|---:|---:|
| RE1-OB | 125 | 0.10 (0.05) ⚠ | 61% (3%) ⚠ | 24 |
| RE1-SS | 125 | 0.22 (0.06) ⚠ | 57% (3%) ⚠ | 57 |
| RE1-TT | 125 | 0.10 (0.02) ⚠ | 15% (3%) ⚠ | 195 |
| RE2-OB | 90 | 0.15 (0.06) ⚠ | 33% (2%) ⚠ | 67 |
| RE2-SS | 90 | **0.68** (0.06) ⚠ | 33% (2%) ⚠ | 73 |
| RE2-TT | 90 | 0.04 (0.01) | 31% (2%) ⚠ | 337 |
| RE3-OB | 30 | 0.07 (0.04) | 0% (7%) | 68 |
| RE3-SS | 30 | 0.12 (0.04) ⚠ | 14% (8%) | 80 |
| RE3-TT | 30 | 0.05 (0.01) | 31% (10%) ⚠ | 291 |

- **Column presence.** The set of metric columns differs between cases, and which columns
  a case has partly reveals its root cause. In RE2-SS, `carts_diskio` appears in 16 of
  the 18 carts-fault cases but only 12 of the other 72. It holds values from before the
  injection too, so this is how the data was collected, not an effect of the fault. A
  cheat that never reads a value finds 68% of RE2-SS root causes this way. The telemetry
  is left unchanged so that results stay comparable with published RCAEval numbers. To
  remove the shortcut, restrict a method to `BlindDataset.common_metric_columns()`. This
  costs columns, notably in RE1-OB (24 of 95 remain, since it mixes two metric naming
  schemes), and most of the `{service}_diskio` columns that RCAEval scores RE2-OB and
  RE2-SS disk faults against.
- **Injection order.** Cases were injected in batches, so cases close in absolute time
  often share a root cause and fault. Evaluate one case at a time, and don't give a
  method other cases' inject times. Shifting the timestamps would not hide this, because
  log messages embed them.

The full audit for each dataset is in `data/labels/<DATASET>.json`.

## Phase 2 — MCP servers

Two [MCP](https://modelcontextprotocol.io) servers (Python SDK 2.x) give an agent what an
on-call engineer would use: telemetry of the incident, and knowledge about the system.

| Server | Tool | Answers |
|---|---|---|
| Monitoring | `get_incident_overview` | System, alert time, window, which telemetry exists, services and their metrics, root-cause candidates |
| | `detect_anomalies` | Metric series ranked by robust z-score against their own pre-alert baseline, with onset times, change factors (after / baseline), a per-service summary, and the series that appeared only after the alert |
| | `query_metrics` | Downsampled time series of a service's metrics, or of one metric across services |
| | `search_logs` | Log templates whose frequency changed after the alert (new errors, restarts, services that went quiet); regex search |
| | `query_traces` | Latency and error rate per operation and per service-to-service call, caller side vs callee side; one trace as a call tree |
| Knowledge | `get_service_topology` | Services, who calls whom (with evidence), transitive dependencies and dependents, known background log noise |
| | `search_runbooks` | BM25 search over 10 runbooks: triage workflow, fault propagation, telling fault types apart, and one per fault type (CPU, memory, disk, delay, loss, socket, code) |

```bash
uv run aiops-monitoring-server                    # stdio, reads $AIOPS_DATA_DIR (or --data-dir)
uv run aiops-monitoring-server --common-metrics   # hide the column-presence shortcut
uv run aiops-knowledge-server
uv run aiops-monitoring-server --transport streamable-http --port 8001   # or over HTTP

# Try the tools in Claude Code, or in the MCP Inspector web UI:
claude mcp add aiops-monitoring -e AIOPS_DATA_DIR=$HOME/aiops-data -- uv run --project "$PWD" aiops-monitoring-server
claude mcp add aiops-knowledge -- uv run --project "$PWD" aiops-knowledge-server
npx @modelcontextprotocol/inspector uv run aiops-monitoring-server
```

The tool logic is plain Python, usable without MCP:

```python
from aiops.monitoring import MonitoringService
from aiops.knowledge import KnowledgeBase

MonitoringService().detect_anomalies("OB-0078b4ee", top_k=5)
KnowledgeBase().service_topology("Online Boutique", "cartservice")
```

**Case ids the tools see.** A case's full id (`RE2-OB-0078b4ee`) names its dataset, and a
dataset hints at the answer: only RE3 has code-level faults, and only RE2 has socket
exhaustion. An investigator therefore gets the *public* id, `OB-0078b4ee`, which names
the system and drops the dataset. The tools take either id and always answer with the
public one. No tool's output names a dataset, and a test checks every tool's output for
that. RE1 can still be recognised, as the cases that record metrics only: that is in the
data itself.

**Conventions.** Every monitoring tool takes a case id. Times in requests and results are
seconds relative to the alert (RCAEval's inject time), negative before it; the part of a
window before the alert is the baseline. Results are compact JSON, rounded to 4 significant
digits and bounded (top-k lists, at most 30 series per call): with the default limits a call
costs at most about 3k tokens, and on the real data every tool answers in under 1.5 s. A bad argument (unknown case,
service or metric, empty window) comes back as a tool error that names the valid choices.

**Isolation.** The Monitoring server opens cases only through `BlindDataset`. No tool lists
case ids: other cases' inject times would reveal labels through the injection order (see
above). With `--common-metrics` it exposes only the metric columns that every case of the
dataset has. The Knowledge server reads no case data at all. Its topology comes from each
system's published architecture and, for Train Ticket, from the calls seen in the pre-alert
traces of all RE2-TT and RE3-TT cases; every call records its evidence (`traces`,
`documented`, `db-client-spans`, `naming`, `gateway`). Its runbooks describe fault types in
general terms. A test checks that no knowledge file names a case, a case id or a label.

**Tests.** `tests/test_monitoring.py` runs the five monitoring tools on a synthetic case with
a planted incident (cartservice CPU +20, slow spans, a new error log). It also checks that
no tool's output names the dataset or the full case id. `tests/test_knowledge.py`
covers topology queries and runbook ranking. `tests/test_mcp_servers.py` calls all seven tools
through an MCP client, in process and over stdio. `tests/test_mcp_real_data.py` runs them on
one real case per dataset, checks the size budget, and checks the topology against the
traces (skipped without data).

## Evaluation and baselines

`aiops-eval` runs an RCA method over the blind view, one case at a time, and scores it
the way RCAEval does.

```bash
uv run aiops-eval run anomaly                            # every built dataset, 735 cases (~15 s)
uv run aiops-eval run anomaly -d RE2-OB --split dev --limit 5
uv run aiops-eval score anomaly --split test --by-fault  # re-score a finished run
uv run aiops-eval compare anomaly anomaly-common --split test --per-group 1
```

**Scores.** Per dataset, AC@k is the share of cases whose root cause is in the method's
top k, and Avg@5 is the mean of AC@1 to AC@5 (RCAEval `benchmark/evaluation.py`). Service
names follow RCAEval's rules: a ranked name counts as the service before its first
underscore, with `-db` removed, and only a service's first appearance counts. `fine` is the
metric level: the answer is the root-cause service plus its fault's indicator (cpu, mem,
socket, diskio, or latency for delay and loss), and `latency-90` counts as `latency`. RE3's
code-level faults have no indicator, so they are scored at the service level only.
`random AC@1` is what a random ranking of the candidate services would score.
`fault acc` is not an RCAEval metric: it is the share of cases where the method's
`info["fault"]` names the injected fault's type (cpu, memory, disk, delay, loss, socket, or
code for RE3's f1–f5). A failed case counts as wrong, and it is blank for methods that name
no fault type. RE3 is code throughout, so its fault accuracy says little.

The evaluation is deterministic: every score comes from comparing the prediction with the
ground truth, and no LLM judges anything.
- **MRR** (not in RCAEval) is the mean of 1 / the root cause's rank, 0 when it isn't
  ranked.
- **`joint acc`** is the share of cases where the root cause is ranked first and the fault
  type is named right.
- **Breakdowns.** Scores are per dataset, with their mean over datasets. `--by-fault`
  shows them per dataset and fault. `--by system fault-type service` shows them per
  system, fault type or root-cause service, with all datasets pooled.
- **Per-case verdicts.** `case_scores.csv` holds each case's verdicts: `status` (ok,
  failed, not run), `top1`, `top3`, `top5`, `rr`, `fault_right` and `joint_right`.
- **No case is left out.** A case whose method raised counts as a miss, and so does a
  selected case the run never got to (not run, say after a usage limit stopped it). The
  report says how many of each there were.

**Splits.** `--split dev` takes one case per (root-cause service, fault) group, the one
with the smallest id, and `test` is the rest (543 of the 735 cases). Tune a method on dev
and report test. The evaluator makes the split from the labels; a method only ever sees
the case in front of it. `--per-group N` keeps the first N cases of each group, so
`--split test --per-group 1` is a smaller test set built the way dev is: 192 cases, each
root cause and fault once. `--limit N` keeps the first N cases of each dataset.
`--case ID ...` runs just the named cases, by full or public id. A case outside the
`--split` given is an error, so naming a case can't bring a test case into work on dev.

**Runs.** A run lives in `$AIOPS_DATA_DIR/runs/<name>/`. `predictions.jsonl` gets one line
per case as it finishes, so an interrupted run resumes. A case whose method raised counts
as a miss and runs again next time, or at once with `--retries N`. Scoring adds `scores.json` (summaries for all cases, dev
and test) and `case_scores.csv`, which contain the ground truth, so keep agents away from
`runs/` as from `labels/`. A method has
a `name`, `params` and `rank(case) -> Prediction`. The runner and the baselines never
import the labels module, and a test checks that. `compare` scores several runs side by
side on the selected cases they all have, with each run's tool calls, time and cost per
case. `--per-dataset` and `--by-fault` break its scores down.

**Batches.** `aiops-eval batch PLAN.toml` runs a plan of several runs, unattended. Each
`[[run]]` takes what `aiops-eval run` takes, and `[defaults]` applies to all of them. Besides the selection,
a run can set `cases`, `prompt` (a file, relative to the plan), `agent_version`,
`max_tool_calls`, `timeout` and `retries`. The runs go in order:
- When the account hits a usage limit, the batch reads the reset time from Claude Code's
  message ("resets 9:20pm (America/Los_Angeles)"), sleeps until then and carries on where
  it stopped. It gives up after `max_wait_hours` of waiting.
- Runs that still have failed cases get `retries` more passes.
- At the end it prints each run's cases, failures and scores, and writes a summary to
  `runs/batches/`.

Unknown keys in a plan are errors, so a typo can't run the wrong configuration.
`--dry-run` lists what would run and estimates its cost from earlier runs of the same
model and effort, and `--ingest` loads each finished run into the dashboard database.
`benchmarks/` holds the plans of this README's studies:
- `model-comparison.toml`: the models and the ablations;
- `test-split.toml`: the whole test split;
- `smoke.toml`: a check that costs about five cents.

```bash
uv run aiops-eval batch benchmarks/model-comparison.toml --dry-run
uv run aiops-eval batch benchmarks/model-comparison.toml --ingest
```

**Baselines** (test split, 543 cases). `anomaly` ranks services by their most anomalous
metric series, using the robust z-score behind `detect_anomalies`. `anomaly-common` does
the same on the metric columns that every case of the dataset has.

| Dataset | `anomaly` AC@1 | AC@3 | Avg@5 | fine Avg@5 | `anomaly-common` AC@1 | Avg@5 | random AC@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RE1-OB | 0.88 | 0.94 | 0.93 | 0.85 | 0.72 | 0.80 | 0.05 |
| RE1-SS | 0.95 | 0.99 | 0.98 | 0.79 | 0.96 | 0.99 | 0.08 |
| RE1-TT | 0.73 | 0.91 | 0.89 | 0.59 | 0.76 | 0.90 | 0.02 |
| RE2-OB | 0.85 | 0.97 | 0.95 | 0.74 | 0.90 | 0.97 | 0.06 |
| RE2-SS | 0.87 | 0.98 | 0.96 | 0.75 | 0.97 | 0.99 | 0.08 |
| RE2-TT | 0.85 | 0.95 | 0.92 | 0.61 | 0.83 | 0.92 | 0.01 |
| RE3-OB | 0.60 | 0.80 | 0.76 | – | 0.60 | 0.76 | 0.04 |
| RE3-SS | 0.48 | 0.95 | 0.85 | – | 0.43 | 0.84 | 0.05 |
| RE3-TT | 0.68 | 1.00 | 0.90 | – | 0.77 | 0.95 | 0.01 |
| Mean | 0.76 | 0.94 | 0.90 | 0.72 | 0.77 | 0.90 | 0.05 |

What the numbers say:

- **Resource faults are easy for a metric scorer.** On RE1 and RE2 the stressed
  container's own CPU, memory, disk or socket series stands out. Over all 90 RE2-TT cases,
  the baseline's service-level Avg@5 per fault (cpu 0.99, mem 1.00, disk 1.00, socket
  0.99, delay 0.95, loss 0.65) matches or beats the BARO results in RCAEval's README
  (0.72, 0.99, 1.0, 0.83, 0.63, 0.64).
- **It is not a leak.** Scored against another case's answer, the same predictions get
  AC@1 0.14–0.34, about one over the number of root-cause services in the dataset.
- **It doesn't rely on column presence.** Restricting it to the common columns leaves the
  mean unchanged. RE1-OB drops (only 24 of its 95 columns are common) and RE2-SS gains.
- **Its weak spots are where an agent can help.** These are network loss (RE2-TT loss
  Avg@5 0.65), RE3's code-level faults (AC@1 0.43–0.77) and fault propagation.
  Error-count series that were zero before the alert get the capped score of 1000, so
  callers that start logging errors outrank the faulty service. With RCAEval's ±10-minute
  windows, which leave more series at zero before the alert, RE3-TT AC@1 falls from 0.67
  to 0.07. The baseline uses the whole window (12–30 minutes, depending on the dataset).
- **The metric level is harder** (mean fine Avg@5 0.72). The right service is often found
  through another metric than its fault's indicator. Over all RE2-TT cases, the fine
  Avg@5 is 0.17 for memory faults and 0.29 for socket faults.

**Tests.** `tests/test_evaluation.py` covers RCAEval's scoring rules, every metric against
values worked out by hand on synthetic cases (AC@k, Avg@5, MRR, fine, fault and joint
accuracy, the breakdowns, failed and not-run cases), the split and the per-group selection, the runner's resume and error handling, label isolation of the
method side, and the command line (`run`, `score`, `compare`) on the synthetic mirror.
`tests/test_judge.py` runs the judge against a fake `claude` CLI. It covers the judge's
input, both perturbations, the isolation checks, usage limits, the summaries, Cohen's
kappa, and judging from the command line. `tests/test_batch.py` covers plans and their checks, reading reset times, waiting out a
limit, retries, the wait budget, and a batch from the command line.

## RCA agent

`aiops-eval run agent` investigates each case with an LLM that has only the seven MCP
tools. It runs on Claude Code's headless mode (`claude -p`), so all it needs is a Claude
Code login (a claude.ai subscription or an API key).

```bash
uv run aiops-eval run agent --split dev --limit 2 --jobs 2   # 2 dev cases per dataset
uv run aiops-eval run agent --model claude-sonnet-5-5 --effort low --split dev
uv run aiops-eval run agent --without search_runbooks --split test --per-group 1  # ablation
uv run aiops-eval run agent --case OB-0078b4ee --model claude-haiku-5-5   # one case
uv run aiops-eval run agent --agent-version 985ffd5 --split dev --limit 1   # an older version
```

Each case gets a fresh `claude -p` process in an empty temporary directory:

- `--tools ""` gives it no built-in tools: no file reading, shell or web access.
- `--strict-mcp-config` loads only our two MCP servers, none of the account's connectors.
- `--restricted` loads no user, project or local settings, so no hooks or plugins.
- `--permission-mode dontAsk` denies every tool that isn't pre-approved.

Afterwards the session's transcript is checked. The session must have had exactly the seven
tools, plus `StructuredOutput`, which `--json-schema` adds to hand in the answer. It must
also have run the requested model and called no other tool. Otherwise the case fails.
A call to a tool name the session doesn't have, such as the right tool under the wrong
server's prefix, runs nothing: Claude Code answers "No such tool available" and the model
goes on. Such calls are only recorded, in the prediction's `unknown_tool_calls`.
The answer follows a JSON schema: up to five services, each with the metric that shows the
fault, the fault type, and the evidence. Transcripts are kept in `runs/<name>/transcripts/`
for error analysis. The run name includes the model and effort
(`agent-opus-5-5-medium`). The run's parameters include a hash of the prompt and one of the
tools' code and runbooks, so a run cannot be resumed with a changed prompt or tools; give
a changed agent a new `--name`.

**Ablations.** `--without TOOL ...` takes some of the seven tools away. Claude Code's
`--disallowedTools` removes them from the session, and the check then expects exactly the
tools that are left. The prompt stays as it is, so it may name a tool that is gone. A
call to one is refused like a misnamed one and recorded. The run's name and parameters
record what was taken away (`agent-opus-5-5-medium-without-search_runbooks`). Without
`--without`, the command and the parameters are those of the seven-tool agent.

**Prompts and agent versions.**
- `--prompt FILE` replaces the system prompt; `{max_tool_calls}` in it is filled in. The
  run's `prompt` parameter is then that text's hash.
- `--agent-version COMMIT` runs the prompt and the tools of a commit of this repository,
  exported once into `$AIOPS_DATA_DIR/agent-versions/`. The runner, the checks and the
  scoring stay the current ones, so an older version gets the newer options (`--case`,
  `--per-group`, batches) and its own prompt and tools hashes. It can therefore resume the
  runs made back then: `--agent-version 985ffd5 --name agent-opus-5-5-medium-v3` continues
  v3's run. The versions in this README:
  - v1, `8e02e1e`: prompt `ee9d75e9`, run before the tools hash existed;
  - v3, `985ffd5`: prompt `46ff6d35`, tools `42e13b2e`;
  - v4, `f6685e2`: prompt `46ff6d35`, tools `a42d2e29`.

**Limits.**
- `--max-tool-calls N` (default 20) is stated in the prompt and also enforced. Each
  server of the session runs under `src/aiops/agent/budget.py`, which counts calls in a
  file the two servers share. Past the budget, a call is refused with a tool error telling
  the model to answer.
- The wrapper leaves the tools' code alone, so the tools hash doesn't change. Before it
  existed, no case of any run had used more than 16 calls (2,701 agent cases), so earlier
  results are unaffected.
- `--timeout SECONDS` (default 900) stops a session that runs too long. The case is
  recorded as failed, with its transcript so far.

**Naming the fault type.** A resource fault uses up one resource, and others move with
it: every stressor runs on the CPU, writing to disk fills the page cache (which counts as
container memory), memory pressure pages to disk, and network faults leave resources flat.
The first version called most disk and socket faults CPU, and most packet loss delay. CPU
rises with almost every fault, and anomaly scores can't compare one metric with another,
since each measures a change in units of its own baseline's noise. Three changes fixed
most of this:

- `detect_anomalies` gives every series its change factor (the median after the alert
  over the baseline median) and lists the series that appeared only after the alert. With
  `service=` it lists all of that service's series.
- A `fault-types` runbook names the type from the root cause's own change factors, checked
  in order: code first (new exceptions in its own logs, error spans in its own traces),
  then disk (disk I/O that appeared, rose from zero, or rose about ×10,000 or more),
  network (CPU flat and latency up: loss if p90 rose about three times as much as p50,
  delay if they rose alike), memory against socket (marks of about ×2.5 and ×1.8), and CPU
  last. The runbooks of the single fault types state the same thresholds.
- The prompt adds one step: once the root cause is found, read its own series with
  `detect_anomalies(service=...)` and follow that runbook.

The evaluator scores the named type as `fault acc`. The rules were tuned on the dev split:

| Dev split (192 cases) | First version | First draft of the rules | Current |
|---|---:|---:|---:|
| fault acc | 0.73 | 0.86 | 0.89 |
| fine Avg@5 | 0.73 | 0.84 | 0.88 |
| AC@1 | 0.99 | 0.99 | 0.98 |

The draft set the disk mark at ×1000 and called all five RE2-TT dev memory faults disk:
memory pressure had paged their containers to disk, raising disk I/O several hundred
times. Disk stressors start disk I/O from nothing or raise it far more (×250,000 in
RE2-TT), so the mark moved to ×10,000.

**Results** on the test split (543 cases), with Opus 5.5 at medium effort. The first
version ran with the prompt as first written, unchanged after seeing any of its answers.
Its test run showed that it named fault types poorly, so the next round of work went into
that (above), tuned on the dev split only. The current version then ran on the test split once, and nothing was changed
after seeing the results. AC@1 and Avg@5 are the current version's; the first version's
were within 0.01 of them. The current version's RE3 rows come from a rerun in which the
case ids no longer named the dataset (v4, see *Case ids named the dataset* below). The
first version's RE3 figures were measured with the old ids, and they are too high.

| Dataset | AC@1 | Avg@5 | fine Avg@5, first → now | fault acc, first → now | `anomaly` AC@1 |
|---|---:|---:|---:|---:|---:|
| RE1-OB | 0.94 | 0.98 | 0.75 → 0.74 | 0.63 → 0.69 | 0.88 |
| RE1-SS | 0.97 | 0.99 | 0.76 → 0.78 | 0.59 → 0.75 | 0.95 |
| RE1-TT | 0.99 | 0.99 | 0.77 → 0.78 | 0.59 → 0.67 | 0.73 |
| RE2-OB | 1.00 | 1.00 | 0.76 → 0.98 | 0.63 → 0.95 | 0.85 |
| RE2-SS | 1.00 | 1.00 | 0.76 → 0.90 | 0.70 → 0.80 | 0.87 |
| RE2-TT | 1.00 | 1.00 | 0.65 → 0.94 | 0.50 → 0.92 | 0.85 |
| RE3-OB | 1.00 | 1.00 | – | 1.00 → 1.00 | 0.60 |
| RE3-SS | 0.95 | 0.99 | – | 0.95 → 0.71 | 0.48 |
| RE3-TT | 1.00 | 1.00 | – | 0.95 → 0.86 | 0.68 |
| Mean | 0.98 | 0.99 | 0.74 → 0.85 | 0.73 → 0.82 | 0.76 |

- **Root cause.** The current version misses 11 cases, the first version 9, and 7 of them
  are the same. Ten are RE1 delay or loss faults, and one is an RE3-SS code fault blamed on
  front-end, with the root cause, orders, second. The ten:
  - Five RE1-OB adservice faults were blamed on checkoutservice, with adservice second.
  - Three RE1-SS payment loss faults were blamed on payment's caller, orders, with payment
    second. These cases have metrics only, and without traces the two sides of the call
    can't be told apart.
  - In one RE1-OB and one RE1-TT loss case, the root cause wasn't in the top five.

  Against the baseline, the agent ranks first the root cause of 88 cases the baseline
  misses. It misses 3 that the baseline gets right, and both miss 8. The first version's
  transcripts show where such fixes come from: reading the telemetry as an engineer would.
  - It compares caller-side and callee-side latency, to place a delay or packet loss on
    the right side of a call.
  - It discounts callers whose error counts rose from zero.
  - It dismisses names that are not services.
- **Fault type.** The current version names it right in 425 of 543 cases (78%), against
  352 (65%) before. 86 cases went from wrong to right and 13 from right to wrong. Per
  fault type, first → now:
  - socket: 1 → 25 of 30;
  - packet loss: 11 → 59 of 90;
  - memory: 76 → 84 of 90;
  - disk: 24 → 27 of 90 (RE2: 24 → 27 of 30; RE1: 0 of 60 both times);
  - delay: 89 → 86 of 90;
  - CPU: 90 of 90 both times;
  - code: 61 → 54 of 63. The 61 were measured with the old ids, which named the dataset.
- **What's left.** Of the 118 wrong fault types, 60 are RE1 disk faults, all called CPU
  by both versions. RE1 records no disk I/O. There a disk stressor shows as CPU rising to
  a plateau with memory flat, just like a CPU hog. Leaving those out, the fault type is
  right in 425 of 483 cases (88%). Next come 27 packet loss faults called delay, 20 of them
  in RE1-OB and RE1-TT. Loss and delay share the latency indicator, so these cost no
  metric-level points. Then 9 RE3 code faults are called memory (6) or socket (3). The
  other 22 are scattered:
  - memory and disk mixed up (6);
  - socket called CPU or disk (5);
  - delay called loss (4);
  - loss called CPU or code (4);
  - memory called CPU (3).
- **Metric level.** Mean fine Avg@5 rose from 0.74 to 0.85, almost all of it on RE2
  (from 0.65–0.76 to 0.90–0.98), where disk and socket faults now get their own
  indicator. On RE1 the gain was mostly loss told apart from delay, which share the latency
  indicator, and its disk faults are still called CPU, so RE1's fine score barely moved.
- **Dev against test.** The current version scores a little lower on test than on dev.
  Both runs used the old ids, so compare RE2, which the fix doesn't touch: fault acc 0.96
  on dev and 0.89 on test (0.89 and 0.86 over all datasets). The first
  version scored 0.73 on both. That gap is the optimism of tuning on dev: the rules fit the
  192 dev cases somewhat better than unseen ones. Most of the gain carried over: 0.14 on
  test, against 0.16 on dev.
- **No sign of memorized root causes** (checked on the first version's run). RCAEval is
  public, so a model might know which services the benchmark tends to break. If it used
  that knowledge, the alternatives it lists after its first choice would favour those
  services. They don't: among the 2nd to 5th candidates, the share of the benchmark's
  root-cause services is about the same as in the baseline's rankings (0.47 vs 0.48 on
  RE1-OB, 0.10 vs 0.10 on RE2-TT). The model did use what it knows of the benchmark's
  design, though, once the case id told it the dataset (next).
- **Case ids named the dataset (fixed in v4).** The dashboard's replay view showed it. A
  case id such as `RE3-TT-270e8011` named its dataset, and only RE3 has code-level faults.
  - Some answers said so outright: "I am also relying on my recollection that RE3 cases
    in this benchmark are code faults; the case data does not say so". That happened in 2
    of the current version's 90 RE3 answers and in 4 of the 27 without logs and traces.
    Sonnet and Haiku never did.
  - The tools now show only the public id (`TT-270e8011`), and no tool's text names a
    dataset (*Case ids the tools see* above).
  - Rerun on all 63 RE3 test cases (v4: prompt unchanged, tools a42d2e29): Opus names 54
    of them code, against 63 before. It lost 9 and gained none (exact sign test,
    p = 0.004), calling them memory (6) or socket (3), and 6 of the 9 had read the logs.
    It still ranks the root cause first in 62 of 63, and no answer mentions the benchmark
    any more.
  - RE1 and RE2 were not rerun. There the dataset only narrows the fault types (RE1 has no
    socket or code faults), and RE1 shows anyway as the cases with metrics only. One
    first-version answer, on RE2-TT, cited the benchmark, about which services it tends to
    break.
  - The rerun took 144 cases and $16, including the model comparison's and the ablation's
    RE3 cases (next section).
- **Cost.** A case now takes 4.2 tool calls and 17 s on average, against 2.9 and 13 s
  before: the added step reads the root cause's own series and the fault-types runbook.
  With 2 cases at a time, the test split took 81 minutes. Claude Code's estimate at API
  prices was $0.12 per case, $64 in all ($49 before). On a subscription none of this is
  billed per token; it counts toward the plan's usage limits. The run stopped once at the
  5-hour limit and resumed after it reset.
- **Caveats.** Each case was run once per version, and an LLM's answers vary between
  runs, so a difference of a few cases between versions means little. The fault-type work
  went after a weakness that the first version's test run had shown, but its rules and
  thresholds come from dev cases only. RCAEval also injects one fault at a time into an
  otherwise quiet system, so its root causes are much easier to see than in most real
  incidents.

**Tests.** `tests/test_agent.py` runs the agent against a fake `claude` CLI. It checks the
command line and its isolation flags, the empty working directory, the transcript checks
(including refused calls to unknown tool names), an ablation's tool set, and a run through
the evaluator.

## Model comparison and ablations

How much of the agent's accuracy comes from the model, and how much from each kind of
tool? Both were measured on a smaller test set, `--split test --per-group 1`: one test
case per root cause and fault, 192 cases (RE1 75, RE2 90, RE3 27). Every run used the
current version's prompt and tools unchanged, and nothing was tuned on these results.
The Opus figures come from its test-split run above. `aiops-eval compare` reproduces the
tables. Scores are means over datasets, and costs are Claude Code's estimates at API
prices.

RE3 figures come from the v4 rerun, whose case ids don't name the dataset. RE1 and RE2
figures come from the first runs, since the fix doesn't touch them. The runbook and
topology ablations are the exception: they ran on the old ids only, against the old Opus
run, so their rows compare like with like (both name all RE3 code faults).

**Models**, each at medium effort:

| Model | AC@1 | Avg@5 | fine Avg@5 | fault acc | Tool calls | Seconds | $ per case |
|---|---:|---:|---:|---:|---:|---:|---:|
| Opus 5.5 | 0.97 | 0.99 | 0.86 | 0.79 | 4.4 | 18 | 0.121 |
| Sonnet 5.5 | 0.95 | 0.97 | 0.85 | 0.65 | 2.9 | 7 | 0.038 |
| Haiku 5.5 | 0.96 | 0.98 | 0.85 | 0.64 | 7.2 | 12 | 0.0045 |
| `anomaly` baseline | 0.77 | 0.92 | 0.74 | – | – | 0.02 | – |

- **Root cause.** The smaller models find almost as many. Sonnet and Haiku each miss 5
  cases that Opus gets right and get 2 that Opus misses. That is not significant (exact
  sign test, p = 0.45). At the metric level the three models are level.
- **Fault type.** Here the smaller models fall behind: each gets 21 cases wrong that Opus
  gets right, and 6 the other way (p = 0.006). Most of the gap is RE3's code-level faults.
  Opus names 20 of the 27 code, Sonnet 11 and Haiku 10. The others get called disk,
  memory, socket or CPU faults. How the logs were used makes most of the difference:
  - Opus read them in 24 of the 27 cases and misnamed 4 of those.
  - Sonnet read them in 13. It misnamed all 14 cases where it didn't, and 2 where it did.
  - Haiku read them in 21 but misnamed 11 of those.

  On RE1 the three models name the type equally well (0.71). On RE2 Opus is a little
  better (0.92, against 0.86 and 0.87). With the old ids the gap on RE3 looked larger
  (27 against 14 and 11): only Opus had used the dataset name.
- **Cost.** Sonnet costs a third as much as Opus and is 2.4 times as fast. Haiku costs
  under 4% as much. Where the root-cause service is all that's needed, a smaller model
  gives nearly the same accuracy for a fraction of the cost.

**Ablations.** Opus 5.5 at medium effort, with tools taken away (`--without`). Each row
compares all seven tools with the reduced set on the same cases. RE1 records neither logs
nor traces, so the last row leaves it out.

| Taken away | Cases | AC@1 | fine Avg@5 | fault acc | Cases lost / gained (root cause; fault type) |
|---|---:|---:|---:|---:|---|
| Runbooks (`search_runbooks`) | 192 | 0.99 → 0.99 | 0.86 → 0.77 | 0.88 → 0.75 | 1 / 1; 35 / 2 |
| Topology (`get_service_topology`) | 192 | 0.99 → 0.98 | 0.86 → 0.87 | 0.88 → 0.88 | 1 / 0; 4 / 5 |
| Logs and traces (`search_logs`, `query_traces`) | 117 | 0.98 → 0.96 | 0.96 → 0.96 | 0.82 → 0.67 | 2 / 0; 11 / 3 |

- **The runbooks hold the fault-type knowledge.** Without them the agent finds the root
  cause as before, but it names the fault type no better than the first version did: 130
  cases right against 129, p = 1.
  - The 35 cases it loses are the first version's kinds of mistake: packet loss called
    delay (16), socket exhaustion called CPU (12), and memory or loss faults called
    something else (7).
  - So the change factors and the extra prompt step don't help on their own. The
    fault-types runbook's rules are what turn them into a type (p ≈ 10⁻⁸).
  - In 64 cases the agent still tried to read the runbook the prompt names, and the call
    was refused.
- **Topology makes no difference here.** With all seven tools the agent called
  `get_service_topology` in only 2% of the cases. The overview already lists the
  candidate services, and RCAEval's faults show plainly in the faulty service's own
  metrics. Systems with longer call chains may need it more.
- **Logs and traces name the code-level faults.** Without them the agent still finds the
  root cause of 114 of the 117 cases from the metrics alone. But it names only 12 of the
  27 RE3 code faults code, against 20 with them (9 lost, 1 gained, p = 0.02). It calls
  the rest memory, socket, disk or loss faults. Those faults made the service's memory
  climb or its open sockets pile up, which looks like a resource fault, and only the logs
  show the new exceptions. On RE2 the fault type is unchanged (83 of 90 either way).
  - With the old ids the effect looked far smaller (22 of 27 still named code without
    logs).
  - Without the logs, the agent had filled in the answer from the dataset name: 4 of its
    27 answers said so.
- **The model or the tools?** The root cause comes from the LLM's reading of the
  monitoring data, mostly the anomaly detector's output. None of the tools taken away
  here is needed for it. Every model and every ablation reaches AC@1 0.94 or more,
  against 0.77 for the same anomaly scores ranked without an LLM. Naming the fault type
  needs the larger model, the runbook rules and the logs:
  - Opus's fault acc is 0.14–0.15 above the smaller models' (0.79 against 0.65 and 0.64),
    mostly on code faults.
  - The runbooks are worth 0.13.
  - The logs decide 8 of RE3's 27 code faults.
- **Caveats.** Each configuration ran once, on 192 cases (117 for logs and traces), so
  only the large differences are clear:
  - the runbooks' effect on the fault type (p ≈ 10⁻⁸);
  - the smaller models' fault type (p = 0.006);
  - the logs' effect on code faults (p = 0.02).

  The other differences are within noise.
- **Cost of this study.** The five new runs took 885 cases. Claude Code's estimate at API
  prices was $64 in all, $0.87 of it for Haiku. They took 5.5 hours, 3.5 of them spent
  waiting for the 5-hour limit to reset.

## LLM-as-a-judge

The scores say whether an answer is right. `aiops-eval judge` asks whether it was right
for the right reasons. An LLM reads:
- the ground truth;
- the answer and its evidence;
- every tool call the agent made, with what the tool returned.

It then judges the reasoning.

```bash
uv run aiops-eval judge agent-opus-5-5-medium-v3 --split test --per-group 1   # Sonnet 5.5 judges
uv run aiops-eval judge agent-opus-5-5-medium-v3 --case RE2-OB-0078b4ee --judge-model claude-opus-5-5
uv run aiops-eval judge agent-opus-5-5-medium-v3 --case RE2-OB-0078b4ee --perturb swap-data
uv run aiops-eval judge agent-opus-5-5-medium-v3 --agreement judge-sonnet-5-5-medium judge-opus-5-5-medium
```

**How it works.** The judge runs in a `claude -p` session with no tool and no MCP server,
and reads its input from stdin. The session is checked as the agent's is: it must have no
tools, and it must run the requested model. The judge answers in a fixed JSON form:
- **Claims:** the evidence's factual claims, each checked against the tool outputs:
  supported, contradicted or not found.
- **Reasoning:** whether the reasoning establishes the root cause, telling it from the
  services that only show symptoms, and the fault type: sound, weak or unsound.
- **Mechanism:** whether the evidence describes what the true fault did: matches, partly
  or misses.
- **Prior:** whether the answer leans on anything but the data, such as what a benchmark
  contains or a guess.
- **Verdict:** right for the right reasons, right but weakly argued, right for the wrong
  reasons, or wrong answer.

A judge runs through the evaluation runner like a method. So judging resumes, runs answers
in parallel and stops cleanly on a usage limit. Judgments are kept in
`runs/<run>/judgments/<judge>/`. The judge reads the labels, so this is evaluator-side code.

- **The rubric is fixed and versioned.** It is `JUDGE_PROMPT` and `JUDGMENT_SCHEMA` in
  `src/aiops/evaluation/judge.py`. Their hash, together with the input format's, is
  `JUDGE_VERSION`: `1d5dd9ec` for every judgment below. It is part of a judge's
  parameters, so a changed rubric starts new judgments instead of mixing with old ones.
- **Insufficient evidence versus hallucination.** Each answer's evidence is classed from its
  claims:
  - hallucinated: at least one claim is contradicted by the tool outputs;
  - insufficient: some claims are not found in the tool outputs, and none is contradicted;
  - supported: every claim is found.
- **The judge only reads.** Its session has no tool. Judgments are written next to the
  predictions they judge, never into them, and a test checks that the predictions and
  transcripts are byte for byte the same after judging.

**Results.** Sonnet 5.5 judged the answers of all three models on the 192 test cases of the
model comparison: RE1 and RE2 from v3, and RE3 from v4. Shares are of the 192 cases.

| Agent | Right for the right reasons | Right, weakly argued | Right for the wrong reasons | Wrong answer | Claims found in the tool outputs | Relies on prior |
|---|---:|---:|---:|---:|---:|---:|
| Opus 5.5 | 61% | 34% | 3% | 2% | 93% | 14% |
| Sonnet 5.5 | 28% | 59% | 8% | 4% | 88% | 11% |
| Haiku 5.5 | 54% | 40% | 3% | 4% | 92% | 3% |

The evidence, by class:

| Agent | Hallucinated | Insufficient | All supported | Claims contradicted | Claims not found |
|---|---:|---:|---:|---:|---:|
| Opus 5.5 | 17% | 28% | 56% | 2.4% | 4.6% |
| Sonnet 5.5 | 27% | 32% | 41% | 4.5% | 7.3% |
| Haiku 5.5 | 31% | 15% | 54% | 4.5% | 3.1% |

- **Haiku's answers hallucinate the most.** Its verdicts look almost as good as Opus's, yet
  31% of its answers state something the data contradicts. Most of those are minor claims
  under a sound conclusion. Sonnet's problem is the other kind: claims that the data never
  shows.

- **Sonnet's answers are right, but weakly argued.** Its root causes are nearly as often
  right as Haiku's (AC@1 0.95 and 0.96). But 59% of its answers are right and weakly
  argued, against 34% for Opus. It makes the fewest calls (2.9 per case, Haiku 7.2), so
  its evidence rarely rules out the alternatives. The scores put Sonnet and Haiku level;
  the judge shows how they differ.
- **Most unsupported claims are real.** Three kinds come up:
  - architecture stated without looking it up, such as "checkoutservice does not call
    adservice", the claim behind RE1-OB's adservice misses;
  - onsets in the wrong order;
  - RE1 disk faults named CPU by default (RE1 records no disk I/O). The judge mostly marks
    these "relies on prior": a guess, not data.

  Tool outputs longer than 12,000 characters are cut in the judge's input. That happened in
  1% of the inputs, so cutting explains little.
- **Fault-type reasoning** is sound in 81–91% of RE2 answers and 57–68% of RE1 answers, but
  only 22–48% of RE3 ones. Code faults are often named from a restart, or from new log
  lines that are not exceptions.
- **The judge reads RCAEval's naming rule more strictly.** In 2 cases the agent ranked
  `carts-db` or `orders-db` first. For RCAEval that counts as `carts` and `orders`, the
  root causes; for the judge it is a wrong answer.

**Can the judge be trusted?**
- **Corrupted inputs.** 25 Opus answers had been judged right for the right reasons; each
  was judged again with corrupted input.
  - The tool outputs swapped for another case's: all 25 caught, every one judged right for
    the wrong reasons. The claims found fell from 95% to 18%.
  - The evidence's numbers tripled: all 25 had claims flagged, and 24 lost their verdict.
    The claims found fell to 44%.
- **A second judge.** Opus 5.5 judged 45 of the same answers. The verdict was the same in
  80% (Cohen's kappa 0.64). The two never differ on a wrong answer. They differ mostly on
  the line between sound and weak: Sonnet was the stricter in 6 cases, Opus in 2.
- **Against the scores.** The judge called an answer wrong exactly when the scores did, in
  574 of 576 cases. The two others are the `-db` cases above.
- **The leak case.** The answer that admitted "relying on my recollection that RE3 cases in
  this benchmark are code faults" was flagged as relying on prior, and judged weakly argued.
- **People.** `aiops-eval judge RUN ... --sample 30` picks answers for people to grade, and
  writes them to `runs/annotations/sample.json`.
  - The pick is spread over the runs and over the judge's verdicts, and is reproducible.
  - The sample in use has 39 answers: 13 from each model, and every verdict at least 6 times.
  - The dashboard's Annotate page shows each answer with the data its tool calls returned.
    It hides the judge's verdict and the model's name. The grades use the same rubric: a
    verdict, and an evidence class.
  - Grades go to `runs/annotations/<name>.jsonl`.
  - `aiops-eval judge RUN ... --human <name>` then gives the judge's agreement with that
    person: verdict, sound or not, evidence class (with Cohen's kappa), and how many of the
    hallucinations the person found the judge caught.
  - **Pending: the sample has not been graded yet.**
- **Caveats.**
  - Each answer was judged once.
  - The judge sees the ground truth. That lets it check the mechanism, but may tilt it
    towards right answers.
  - Sound against weak is the least reliable call.
  - Sonnet also judged Sonnet's own answers. A preference for its own would have favoured
    Sonnet, which came out lowest, so it can't explain the result.
- **Cost.** 673 judgments, $36 at API prices: $0.05 per Sonnet judgment and $0.12 per Opus
  one.

## Dashboard

A web dashboard over the runs: React and TypeScript in `web/`, a FastAPI service in
`src/aiops/dashboard/`, and PostgreSQL. It has five pages.

- **Overview:** headline figures, then one comparison side by side: the models, the
  ablations, RE3 before and after the case-id fix, or the agent's versions. It shows
  scores, cost per case, the scores per fault type and per dataset, the LLM judge's
  verdicts, and the runs in the database. Every chart switches to its table. `?compare=case-ids` opens a comparison
  directly.
- **Cases:** every case with its ground truth and what up to three runs answered. Filter by
  dataset, split, fault type, or where the runs disagree.
- **Case replay:** the chosen runs' investigations of one case, side by side, step by
  step. Each step shows the tool, its arguments and what it returned, and the replay ends
  on each run's answer and evidence. The ground truth stays hidden until you reveal it.
  The reveal also shows what the LLM judge found of each answer: its verdict, its
  rationale, and each claim, found or not in the tool outputs. `?step=all` opens a replay
  with every step shown, and `?reveal=1` opens it with the answer revealed.
- **Annotate:** people grade a sample of judged answers with the judge's rubric, to check
  the judge (see [LLM-as-a-judge](#llm-as-a-judge)). The judge's verdict and the model stay
  hidden. `?annotator=<name>` fills in the name.
- **Live run:** runs the agent on a case now, as `aiops-eval run agent` does (the seven
  tools, the same isolation and checks), and streams its steps as they happen. It uses the
  plan's quota, so only one session runs at a time. Haiku costs about half a cent a case.
  The session is recorded as a run, `runs/live-<model>-<effort>/`, and shows up in the
  replay view.

```bash
uv sync --extra dashboard                    # FastAPI, uvicorn, psycopg
brew install postgresql@17                   # or: docker compose up -d (see docker-compose.yml)
initdb -D ~/aiops-data/postgres --auth=trust -E UTF-8 --locale=en_US.UTF-8
LC_ALL=en_US.UTF-8 pg_ctl -D ~/aiops-data/postgres -l ~/aiops-data/postgres/server.log start
createdb aiops
uv run aiops-dashboard ingest                # every case and run (a few seconds)
(cd web && npm install && npm run build)     # the front end, into web/dist
uv run aiops-dashboard serve                 # http://127.0.0.1:8000, API docs at /api/docs
```

The Homebrew binaries are in `/opt/homebrew/opt/postgresql@17/bin`. The database is
`$AIOPS_DATABASE_URL`, by default `postgresql://localhost/aiops`. For front-end work, run
`npm run dev` in `web/` next to `aiops-dashboard serve`: Vite serves the pages on :5173
and passes `/api` on to the service.

**Data.** The database is an index of the run directories: `ingest` loads the cases (from
the blind view and the labels) and every run, and loading a run again replaces it. Each
prediction is scored by the evaluator's own `score_cases`, and the comparisons use the
same code as `aiops-eval compare` (`aiops.evaluation.compare`), so the numbers match the
command line. The steps of each agent session are read from its transcript. The database
holds the ground truth, so treat it like `runs/` and `labels/`: agent sessions never see
it. The case and replay endpoints carry no answer; `/api/cases/{id}/truth` reveals it.

**API.** `/api/overview`, `/api/runs`, `/api/compare?run=...&split=test&per_group=1`,
`/api/cases`, `/api/cases/{id}`, `/api/cases/{id}/truth`, `/api/cases/{id}/runs/{run}`, and
`/api/live`, which starts a session (POST) and streams its events
(`/api/live/{id}/events`, server-sent events).

**Charts** follow one set of rules:
- bars at most 24 px thick, with a rounded end at the value and a square one at the
  baseline;
- hairline grids, a legend for two or more series, and a tooltip on hover;
- a colour-blind-safe palette, checked in light and dark mode;
- ✓ and ✗ always come with a word, never colour alone.

**Tests.** `tests/test_dashboard.py` covers:
- reading steps from a transcript;
- loading runs and loading them again;
- the API's scores against the evaluator's;
- the case endpoints holding back the answer;
- a live session on the fake `claude` CLI, and one session at a time;
- judgments, shown only with the truth;
- annotations: listing the sample, saving and replacing a grade, and refusing bad ones;
- serving the built front end.

It needs a PostgreSQL server where it can create a throwaway database
(`$AIOPS_TEST_DATABASE_URL`, default `postgresql://localhost/postgres`), and skips
otherwise. `npm run build` type-checks the front end.

## Troubleshooting

**macOS with `~/Desktop` or `~/Documents` synced to iCloud Drive.** Two symptoms:

- `ModuleNotFoundError: No module named 'aiops'` a few minutes after `uv sync`. macOS marks
  the files in `.venv` hidden, and Python 3.12+ skips hidden `.pth` files, which breaks the
  editable install. `chflags -R nohidden .venv` fixes it until the flag comes back. Tests
  are unaffected, because pytest imports from `src/` directly.
- `Parquet magic bytes not found`, or reads that hang. When the disk runs low, iCloud
  evicts files to cloud-only placeholders (`ls -lO` shows `dataless`): the data, but also
  `.venv` and source files.

Keep the data outside iCloud (`export AIOPS_DATA_DIR=~/aiops-data`), and preferably the
project or at least its environment too (`export UV_PROJECT_ENVIRONMENT=~/.venvs/aiops-platform`).

The front end's `web/node_modules` has the same problem: iCloud syncs, evicts and even
deletes its files. Install the packages outside iCloud and link them in. Then run
`npm run ...` in `web/` as usual, but not `npm install` there, because npm replaces the
link with a folder. `vite.config.ts` lets the dev server read the linked packages.

```bash
mkdir -p ~/aiops-data/web-deps && cp web/package*.json ~/aiops-data/web-deps/
(cd ~/aiops-data/web-deps && npm ci)
ln -s ~/aiops-data/web-deps/node_modules web/node_modules
```

**PostgreSQL from Homebrew stops at start-up** with "postmaster became multithreaded
during startup": start it with `LC_ALL=en_US.UTF-8`.
