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

**Method comparison:** statistics, a fixed pipeline and the agent; each module taken away
in turn; models, prompt versions and repeated runs; and runbook search by keywords or
embeddings in ChromaDB ([below](#method-comparison)).

**Synthetic distractors:** cases with a planted anomaly that is not the root cause, to see
which methods it misleads ([below](#synthetic-distractors)).

**Diagnostic reports:** a stage after the investigation that checks the agent's evidence
and writes an incident report with remediation, graded for actionability
([below](#diagnostic-reports)).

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
uv run aiops-data distractors --to ~/aiops-data/distractors --split test --per-group 1
uv run aiops-monitoring-server            # MCP servers (stdio); see Phase 2 below
uv run aiops-knowledge-server
uv run aiops-eval run anomaly             # score the no-LLM baseline on every case
uv run aiops-eval failures anomaly --split test   # where a run goes wrong, and why
uv run aiops-eval mlflow                  # sync the runs into MLflow (--extra mlops)
uv run pytest
```

**Continuous integration.** GitHub Actions (`.github/workflows/ci.yml`) runs on every pull
request and on main, with two jobs:
- **Python tests:** the tests, with a PostgreSQL service for the dashboard's.
- **Dashboard build:** the front end, from a clean `npm ci`, type-checked and built.

The tests run on synthetic data. RCAEval's data is not in the repository, so the tests that
need it skip themselves (4 entries). The agent runs on a Claude Code login, so CI checks
the code, not the benchmark's numbers.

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
| | `search_runbooks` | Search over 10 runbooks (BM25 by default, or embeddings in ChromaDB: see *Runbook search* below): triage workflow, fault propagation, telling fault types apart, and one per fault type (CPU, memory, disk, delay, loss, socket, code) |

```bash
uv run aiops-monitoring-server                    # stdio, reads $AIOPS_DATA_DIR (or --data-dir)
uv run aiops-monitoring-server --common-metrics   # hide the column-presence shortcut
uv run aiops-knowledge-server
uv run --extra rag aiops-knowledge-server --ranking hybrid   # runbooks ranked by BM25 + embeddings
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

**Runbook search.** `search_runbooks` ranks the runbooks one of three ways
(`aiops-knowledge-server --ranking`, or the agent's `--runbook-ranking`):
- `bm25`, the default: keywords, over each runbook's title, keywords, summary and body.
- `vector`: embeddings in [ChromaDB](https://www.trychroma.com/), in
  `src/aiops/knowledge/vectors.py`.
  - Each runbook is cut into its summary and its `##` sections, about 50 chunks in all.
    The embedding model, ChromaDB's default all-MiniLM-L6-v2, reads at most 256 tokens,
    so a whole runbook would be cut short.
  - The model runs locally with ONNX: no API key, and no network once it has been
    downloaded (to `~/.cache/chroma`, checked against its SHA-256).
  - Each server process builds an in-memory collection on its first search, in about a
    second. Concurrent agent sessions therefore share no database file.
  - A runbook scores as its best chunk (cosine similarity), and the result names that
    section. ChromaDB's anonymous telemetry is switched off.
- `hybrid`: the BM25 and vector rankings fused by reciprocal rank (k = 60).

In every ranking, a query that is a runbook id returns that runbook first. Results have
the same form in all three, so they compare (see *Runbook search: keywords or embeddings*
below). ChromaDB is an optional dependency: `uv sync --extra rag`.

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
uv run aiops-eval compare anomaly cpu --split test --per-group 1 --ci   # with 95% intervals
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
root cause and fault once. `--per-fault N` then keeps the first N cases of each fault of a
dataset, a sample balanced by fault (the judge's, below). `--limit N` keeps the first N
cases of each dataset.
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
- `A+B` joins two runs, B's cases replacing A's. For example, `agent-opus-5-5-medium-v3+agent-opus-5-5-medium-v4`
  takes RE3 from v4's rerun and the rest from v3.
- `A,B,C` names repeats of one configuration. Each is scored, and a table gives the mean
  and the range of each score over them.
- `--ci` adds 95% bootstrap intervals of AC@1, AC@3, MRR, fault and joint accuracy. Cases
  are resampled within each dataset, 2000 times. It also gives each run's difference from
  the first run on the same resampled cases (a paired bootstrap). A difference whose
  interval excludes 0 is one this sample can tell apart.

**Batches.** `aiops-eval batch PLAN.toml` runs a plan of several runs, unattended. Each
`[[run]]` takes what `aiops-eval run` takes, and `[defaults]` applies to all of them. Besides the selection,
a run can set `cases`, `prompt` (a file, relative to the plan), `agent_version`,
`max_tool_calls`, `timeout`, `retries` and `runbook_ranking`. The runs go in order:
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
- `smoke.toml`: a check that costs about five cents;
- `method-comparison.toml`, `prompt-ladder-dev.toml`, `prompt-ladder-test.toml`,
  `runbook-ranking-dev.toml` and `runbook-ranking-test.toml`: the method comparison (see
  *Method comparison* below). The prompts are in `benchmarks/prompts/`.

```bash
uv run aiops-eval batch benchmarks/model-comparison.toml --dry-run
uv run aiops-eval batch benchmarks/model-comparison.toml --ingest
```

**Baselines** (test split, 543 cases). `anomaly` ranks services by their most anomalous
metric series, using the robust z-score behind `detect_anomalies`. `anomaly-common` does
the same on the metric columns that every case of the dataset has. Two more, for the method
comparison below:
- `cpu` does the same on CPU series only.
- `trace-latency` ranks services by how much the time spent in their own spans grew after
  the alert. It uses each service's 90th-percentile self time after the alert over the one
  before; a span's self time is its duration minus its child spans'.
  - A client span counts for the service it calls: its own time is the network and the
    queueing in front of the callee, where a delay or loss injected into the callee shows.
    This was chosen on the dev split, where it lifted AC@1 from 0.42 to 0.56.
  - It needs traces, so it ranks Online Boutique and Train Ticket cases of RE2 and RE3 only.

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
`tests/test_methods.py` covers the `cpu` and `trace-latency` baselines (self time, client
spans, services without spans of their own), the fixed pipeline against a fake `claude`,
joined and repeated runs, the bootstrap, and the per-fault selection.
`tests/test_vectors.py` covers the runbook chunks, the vector and hybrid rankings (with a
small stand-in embedding, so no model is downloaded), the server and agent options, and
the replay of a run's searches.

## RCA agent

`aiops-eval run agent` investigates each case with an LLM that has only the seven MCP
tools. It runs on Claude Code's headless mode (`claude -p`), so all it needs is a Claude
Code login (a claude.ai subscription or an API key).

The project roadmap named LangChain and LangGraph for this agent. Both reach Claude
through the API, and this project has a subscription but no API key, so Claude Code's
headless mode runs the agent loop instead. The model decides which tool to call next, and
the MCP servers are the same either way. The roadmap's ChromaDB is in the Knowledge server
(*Runbook search*, above).

```bash
uv run aiops-eval run agent --split dev --limit 2 --jobs 2   # 2 dev cases per dataset
uv run aiops-eval run agent --model claude-sonnet-5-5 --effort low --split dev
uv run aiops-eval run agent --without search_runbooks --split test --per-group 1  # ablation
uv run aiops-eval run agent --case OB-0078b4ee --model claude-haiku-5-5   # one case
uv run aiops-eval run agent --agent-version 985ffd5 --split dev --limit 1   # an older version
uv run --extra rag aiops-eval run agent --runbook-ranking hybrid --split dev --limit 1
uv run aiops-eval run pipeline --split dev --limit 1   # the tools in a fixed order, one LLM call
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

**Runbook ranking.** `--runbook-ranking vector|hybrid` starts the Knowledge server with
that ranking (see *Runbook search*). The run's name and parameters record it
(`agent-haiku-5-5-medium-hybrid`). Without it, they are those of the BM25 agent.

**The fixed pipeline.** `aiops-eval run pipeline` is the method comparison's step between
the baselines and the agent (`src/aiops/agent/pipeline.py`). Code calls the same tools in a
fixed order that follows the agent's instructions:
1. the overview;
2. `detect_anomalies` over the system, then for each of the three candidate services it
   ranks highest;
3. `search_logs` over the system and for the highest of those services that has logs;
4. `query_traces` over the system;
5. the topology;
6. the `fault-types` runbook.

The model then reads every output at once, in a session without tools (checked like the
judge's), and answers in the agent's schema. The transcript holds the pipeline's calls as
if a model had made them, so the judge and the dashboard read it like an agent's. A tool
that crashes is a failed call, as the MCP server reports one to the agent.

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
tool? (The *Method comparison* below takes this further: other methods, more ablations,
the judge's grades, prompt versions and repeated runs.) Both were measured on a smaller test set, `--split test --per-group 1`: one test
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

These are the judge's counts. A person found more contradictions (*Against a person*,
below), so they are a floor.

- **Haiku's answers hallucinate the most.** Its verdicts look almost as good as Opus's, yet
  31% of its answers state something the data contradicts. Most of those are minor claims
  under a sound conclusion. Sonnet's problem is the other kind: claims that the data never
  shows.

- **Sonnet's answers are right, but weakly argued.** Its root causes are nearly as often
  right as Haiku's (AC@1 0.95 and 0.96). But 59% of its answers are right and weakly
  argued, against 34% for Opus. It makes the fewest calls (2.9 per case, Haiku 7.2), so
  its evidence rarely rules out the alternatives. The scores put Sonnet and Haiku level;
  the judge shows how they differ. A person's grades of a small sample don't confirm this
  (*Against a person*, below).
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
    person: verdict, sound or not, evidence class (with Cohen's kappa and 95% intervals), and
    how many of the hallucinations the person found the judge caught. It also gives each
    run's share right for the right reasons, by the judge and by the person, and lists the
    answers where their verdicts differ.
- **Against a person.** One person, the project's author, graded all 39 answers with the
  rubric. They could not see the judge's verdicts or which model answered. Intervals are 95%,
  resampling the answers.

  | Judge against the person | Same | Cohen's kappa |
  |---|---:|---:|
  | Verdict (4 classes) | 64% [49%, 79%] | 0.51 [0.30, 0.69] |
  | Right for the right reasons, or not | 82% [69%, 92%] | 0.64 [0.39, 0.85] |
  | Evidence class | 36% | 0.11 |

  - **Wrong answers: full agreement** (6 of 6).
  - **Sound or not: fair agreement.** The finer verdict agrees less: the person and the
    judge agree less than the two judges did with each other (kappa 0.51 against 0.64).
  - **They differ mostly on weak against wrong reasons, and the fault type decides it.**
    - 33 answers have the right root cause; 11 of them name the wrong fault type.
    - On those 11, the person called 9 right for the wrong reasons: a wrong type is a
      mechanism that misses. The judge called only 6 so, and 5 merely weakly argued.
    - When the fault type was right, the person was the more generous: 17 of 22 sound,
      against the judge's 14.
  - **The judge misses most contradictions.**
    - The person found a claim the data contradicts in 23 of the 39 answers, the judge in 9.
    - The judge caught 7 of the person's 23 (30%), and 7 of its own 9 were confirmed (78%).
    - Of the person's notes on these answers, 11 point to an onset order the data
      contradicts: the answer calls its service the first to change when another changed
      before it. The judge reads these as overstatements.
    - So the judge's hallucination shares above are conservative: it flags a contradiction
      when it is plain, and a stricter reader finds about 2.5 times as many.
  - **The models' order is not confirmed.**
    - The person called 7 of the 13 Haiku answers sound, 5 of the Opus ones and 7 of the
      Sonnet ones. The judge called 5, 5 and 4.
    - The sample is small, and it was picked to spread the judge's verdicts, so it can't
      rank the models.
    - But nothing in it shows Sonnet's answers to be the most weakly argued.
  - **Limits of this check.**
    - It rests on one person.
    - 39 answers, chosen by the judge's verdicts, so the shares here are not the runs'
      shares.
    - The person saw the ground truth, as the judge does.
    - Two answers with a wrong fault type were graded right for the right reasons. The
      grades are kept as given.
- **Caveats.**
  - Each answer was judged once.
  - The judge sees the ground truth. That lets it check the mechanism, but may tilt it
    towards right answers.
  - The least reliable calls are sound against weak, between the two judges, and weak
    against wrong reasons, between the judge and the person.
  - Sonnet also judged Sonnet's own answers. A preference for its own would have favoured
    Sonnet, which came out lowest, so it can't explain the result.
- **Cost.** 673 judgments, $36 at API prices: $0.05 per Sonnet judgment and $0.12 per Opus
  one.

## Method comparison

Does each part of the agent earn its place, or would something simpler do? Three experiments
answer that, and a fourth looks at the runbook search:
- **A** compares RCA methods, from statistics to the full agent.
- **B** takes the agent's modules away one at a time.
- **C** compares models and prompt versions.
- The fourth asks whether ranking the runbooks by embeddings (ChromaDB) matters.

**How they ran.**
- **Cases.** A and B use the test split's RE2 and RE3 cases, one per root cause and fault:
  117 cases. Every one has logs, and those of Online Boutique and Train Ticket have
  traces. RE1 records metrics only, so most of these comparisons don't apply to it. C uses
  all 192 cases of the model comparison above.
- **Code.** Every new run ran from a frozen copy of the code with v4's tools (`a42d2e29`).
  Rows of the earlier ablations take RE2 from those runs and RE3 from v4 reruns, whose
  case ids don't name the dataset.
- **Intervals** are paired bootstrap intervals (`compare --ci`). A difference is clear
  only when its interval leaves out 0.
- **Judge.** The judge (Sonnet, above) graded a sample of 60 of these answers per row,
  balanced by fault: `--per-group 1 --per-fault 2`, six of each resource fault and 24 code
  faults. "Sound" is the share right for the right reasons, and "prior" the share that
  leaned on knowledge from outside the data.
- **No tuning on test.** Three choices were made on the dev split and left alone after:
  the trace baseline's client-span rule, the prompt versions, and the symptom-search
  prompt.

The plans are `benchmarks/method-comparison.toml`, `prompt-ladder-*.toml` and
`runbook-ranking-*.toml`.

### A. Methods: why an agent?

A1 and A2 use no LLM. A3 calls the agent's tools in a fixed order, and the model then
answers once (*The fixed pipeline*, above). A4 is the agent with the five monitoring tools
only, choosing its own calls. A5 is the full agent. The full agent has no reflection step
or in-loop check of its evidence: the judge checks evidence after the fact, and C tests a
reflection prompt.

| Method | AC@1 | fault acc | fault acc vs A5 | judge: sound | calls | s/case | $/case |
|---|---:|---:|---|---:|---:|---:|---:|
| A1 `cpu` | 0.61 | – | – | – | – | 0.01 | – |
| A1 `anomaly` (all metrics) | 0.73 | – | – | – | – | 0.03 | – |
| A2 `trace-latency` (78 traced cases) | 0.53 | – | – | – | – | 5.5 | – |
| A3 fixed pipeline (Opus) | 1.00 | 0.93 | +0.11 [+0.03, +0.19] | 0.82 | 9.7 | 15 | 0.17 |
| A4 monitoring tools only (Opus) | 0.98 | 0.61 | −0.21 [−0.30, −0.13] | 0.32 | 3.6 | 18 | 0.11 |
| A5 full agent (Opus) | 0.98 | 0.82 | – | 0.63 | 4.9 | 20 | 0.13 |

- **An LLM finds the root cause; the statistics don't.**
  - The baselines rank the faulty service first in 61–73% of the cases. Every LLM method
    gets 98–100% (`anomaly` −0.25 [−0.35, −0.16] against A5).
  - On the 78 traced cases, the trace baseline gets 0.53, the metric one 0.74, and the
    LLM methods 1.00.
  - What the LLM adds is reading the telemetry as an engineer would: comparing onsets,
    discounting callers that only show symptoms, and dismissing names that aren't
    services (*Results*, above).
- **The fixed pipeline names the fault type better than the agent.** It gets 26 of the 27
  code faults against 20, because it always reads the logs.
  - The agent skipped them in 3 of the 27 RE3 cases and named code in none of those.
  - The gain is in Sock Shop, which has no traces, so only the logs show a code fault
    (RE3-SS: 0.56 → 1.00). On the 78 traced cases it is +0.06 [−0.01, +0.14].
  - The pipeline is worse on packet loss (0.73 against 0.87).
  - It costs more: every output goes to the model, 9.7 calls' worth, at $0.17 a case
    against the agent's $0.13.
  - Two caveats. Its steps follow the agent's instructions and what the ablations found
    about the logs, and those ablations ran on these test cases, so its design is not
    independent of them. And RCAEval's incidents are single injected faults, which
    reward a fixed checklist.
  - What the agent's freedom buys is the choice of calls. With all the evidence gathered
    every time, a fixed procedure does as well or better here.
- **The knowledge tools are worth 0.21 of fault accuracy** (A4 against A5) and nothing of
  root-cause accuracy. B shows where.

### B. Ablations: one module at a time

Opus 5.5 at medium effort, 117 cases. Each row takes one kind of tool away (`--without`),
leaving the prompt unchanged.

| Taken away | AC@1 | fine Avg@5 | fault acc | fault acc vs all tools | judge: sound | prior |
|---|---:|---:|---:|---|---:|---:|
| Nothing (all seven tools) | 0.98 | 0.96 | 0.82 | – | 0.63 | 0.12 |
| Metrics (`detect_anomalies`, `query_metrics`) | 0.96 | 0.41 | 0.64 | −0.19 [−0.27, −0.10] | 0.17 | 0.52 |
| Logs and traces | 0.96 | 0.96 | 0.67 | −0.16 [−0.25, −0.06] | 0.30 | 0.17 |
| Runbooks (`search_runbooks`) | 1.00 | 0.77 | 0.62 | −0.20 [−0.30, −0.11] | 0.35 | 0.30 |
| Topology (`get_service_topology`) | 1.00 | 0.96 | 0.90 | +0.07 [+0.01, +0.16] | 0.63 | 0.02 |
| Both knowledge tools (A4) | 0.98 | 0.78 | 0.61 | −0.21 [−0.30, −0.13] | 0.32 | 0.30 |

Fault accuracy per fault type (15 cases each, 27 code):

| Taken away | cpu | memory | disk | delay | loss | socket | code |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nothing | 1.00 | 0.87 | 0.93 | 0.93 | 0.87 | 0.93 | 0.74 |
| Metrics | 0.67 | 0.07 | 0.07 | 0.93 | 0.60 | 0.00 | 0.89 |
| Logs and traces | 1.00 | 0.93 | 0.93 | 0.87 | 0.87 | 0.93 | 0.44 |
| Runbooks | 1.00 | 0.67 | 0.93 | 1.00 | 0.07 | 0.13 | 0.63 |
| Topology | 1.00 | 0.93 | 0.93 | 0.93 | 0.73 | 0.93 | 0.89 |

Root-cause accuracy hardly moves: every row gets 0.96 or more. Each module is worth
something else, on particular faults:
- **Metrics name the resource faults.**
  - Without them the agent names almost no memory, disk or socket fault (1 of 15, 1 of 15,
    0 of 15). The metric-level score falls from 0.96 to 0.41.
  - It still finds the service, from the logs and traces.
  - The judge shows how the answers got made: 30% are right for the wrong reasons, and
    52% lean on prior knowledge rather than data. On RE1, which has nothing but metrics,
    the agent would have nothing to go on (not run).
- **Logs name the code faults.** Code faults fall from 0.74 to 0.44.
  - On RE3 alone (27 cases), taking the logs away drops fault accuracy from 0.73 to
    0.48, and taking traces away too drops it to 0.41. So the logs carry most of it.
- **Runbooks tell look-alike faults apart.**
  - Without them, packet loss is called delay (loss 0.07), and socket exhaustion CPU
    (socket 0.13).
  - Root-cause accuracy stays at 1.00, but sound answers fall from 0.63 to 0.35, and
    prior knowledge rises from 0.12 to 0.30. Accuracy alone would miss that.
  - This is the "worth beyond accuracy" an ablation can show: the runbooks change the
    quality of the reasoning, not whether the service is found.
- **Topology changes nothing measurable here.**
  - The +0.07 is within what one run varies (see *Run-to-run variation* below). It comes
    from RE3, where this run happened to read the logs in 26 of 27 cases and the full
    run in 24.
  - The judge's grades are the same as with all tools.
  - RCAEval's faults show in the faulty service's own telemetry, so the call graph is
    rarely needed. A system with longer call chains might need it.
- **Two modules are tested elsewhere:**
  - **Reflection.** The agent has no such module. C tests a reflection prompt, and
    *Synthetic distractors* tests it where it should matter most. It helps in neither.
  - **Actionability.** The answers carry no remediation. *Diagnostic reports* grades the
    reports' remediation, with and without the runbooks: the runbooks don't change it.

### Runbook search: keywords or embeddings

The roadmap's RAG step is the runbook search: does ChromaDB do better than BM25? With
the built-in prompt the question can't arise.
- Every one of Opus v3's 709 `search_runbooks` calls read `fault-types` by name, as the
  prompt says. So did 383 of Haiku's 384 on dev.
- A lookup by id gives the same runbook whatever the ranking.
- So this experiment changes one line of the prompt (`benchmarks/prompts/symptom-search.txt`):
  the agent describes the root cause's own changes to `search_runbooks` and follows the
  runbooks it gets back.

It ran with each ranking, on Haiku 5.5, on dev first and then on the 192 test cases.

**The agent's accuracy** (test):

| Runbooks found by | AC@1 | fault acc | vs reading `fault-types` by name |
|---|---:|---:|---|
| Name (built-in prompt) | 0.96 | 0.63 | – |
| Symptoms, BM25 | 0.96 | 0.59 | −0.04 [−0.10, +0.03] |
| Symptoms, vector | 0.95 | 0.60 | −0.03 [−0.10, +0.03] |
| Symptoms, hybrid | 0.95 | 0.59 | −0.05 [−0.10, +0.01] |

**The search alone.** `aiops-eval runbooks` replays each run's own queries (about 220 per
run, lookups by id left out) through all three rankings. It scores where the runbook of
the case's true fault type lands; the embedding model runs locally, so this costs nothing.

| Ranking | hit@1 | hit@3 | MRR |
|---|---:|---:|---:|
| BM25 | 0.24–0.28 | 0.53–0.57 | 0.45–0.47 |
| Vector (ChromaDB) | 0.36–0.39 | 0.66–0.69 | 0.55–0.56 |
| Hybrid | 0.30–0.34 | 0.63–0.66 | 0.51–0.54 |

The ranges are over the three runs' sets of queries. Dev gave the same picture.
- **Embeddings search better.** The vector ranking puts the right runbook first 11–13
  points more often than BM25: symptoms are paraphrases ("connections pile up"), not the
  runbooks' keywords. The hybrid ranking sits between the two, since fusing in BM25's
  ranking pulls it down.
- **The agent doesn't gain from it.** Searching by symptoms, with any ranking, names the
  fault type about as well as reading the curated `fault-types` procedure by name, or a
  little worse.
  - The agent's query states what it already believes ("CPU saturation: container cpu up
    strongly…"), so the search mostly confirms the agent's belief rather than correcting
    it.
  - Code faults are rarely found (hit@1 0.10–0.24), since the queries seldom mention new
    errors in the logs. CPU faults are found best: 0.90–0.93 by vector, against 0.33–0.53
    by BM25.
  - With ten runbooks, a decision procedure read every time beats retrieval.
- The Knowledge server keeps BM25 as its default, and the built-in prompt its lookup.
  The vector ranking is the better choice for free-text queries.

### C. Models and prompt versions

**Models**, on the 192 cases of the model comparison, each with the same prompt, tools,
cases and tool-call budget (20). The model ids are those the sessions report:
`claude-opus-5-5`, `claude-sonnet-5-5` and `claude-haiku-5-5`. Claude Code updated itself
between runs, from 2.1.332 to 2.1.334.
- Fable 5.2 was asked for, but on this account Claude Code ran Opus 5.5 instead. The
  session check caught it, so the fourth configuration is Opus 5.5 at high effort.
- The judge columns are on the 60-case sample (RE2 and RE3).

| Model | AC@1 | AC@3 | MRR | fault acc | fault acc vs Opus medium | judge: sound | hallucinated | s/case | $/case |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Opus 5.5, high | 0.99 | 1.00 | 0.99 | 0.88 | +0.10 [+0.04, +0.16] | 0.75 | 0.05 | 22 | 0.14 |
| Opus 5.5, medium | 0.97 | 1.00 | 0.98 | 0.79 | – | 0.63 | 0.12 | 19 | 0.12 |
| Sonnet 5.5, medium | 0.95 | 0.98 | 0.96 | 0.65 | −0.13 [−0.20, −0.05] | 0.22 | 0.25 | 7 | 0.04 |
| Haiku 5.5, medium | 0.96 | 1.00 | 0.97 | 0.63 | −0.15 [−0.23, −0.08] | 0.50 | 0.22 | 13 | 0.005 |

- **Root cause is level:** the differences are within noise.
- **High effort helps Opus name the fault type:** +0.10, mostly on RE3's code faults
  (RE3-SS 0.56 → 0.89, RE3-TT 0.62 → 1.00), for 17% more cost. Its answers are also the
  soundest, with the fewest hallucinations.
- **Sonnet is often right for weak reasons:** only 22% of its answers are sound. It makes
  the fewest calls (2.9 per case), and its evidence is thin.

**Prompt versions**, on Haiku 5.5: it is cheap enough to run each version three times.
They ran on the 192 test cases after one run on dev, and were not changed in between.
- **V1** (`benchmarks/prompts/v1-direct.txt`): the task and the answer, no how-to.
- **V2**, the built-in prompt (`46ff6d35`): how to investigate, evidence first, and the
  `fault-types` runbook.
- **V3** (`v3-reflection.txt`): V2 plus a check before answering. It names the strongest
  other candidate and what rules it out, looks for evidence against the first choice, and
  checks every claim against the tool outputs.
- **V4** (`v4-cited.txt`): V3, with the evidence as numbered claims, each citing the tool
  calls it comes from (`[call 3]`).

AC@1 and fault acc are the mean [lowest, highest] over three runs. The difference from
V2, and the judge's grades, are from each version's first run.

| Version | AC@1 | fault acc | fault acc vs V2 | judge: sound | hallucinated | s/case |
|---|---:|---:|---|---:|---:|---:|
| V1 direct | 0.96 [0.96, 0.97] | 0.54 [0.52, 0.56] | −0.10 [−0.15, −0.04] | 0.43 | 0.32 | 13 |
| V2 evidence first | 0.96 [0.96, 0.98] | 0.63 [0.63, 0.64] | – | 0.50 | 0.22 | 13 |
| V3 + reflection | 0.96 [0.95, 0.97] | 0.63 [0.62, 0.65] | +0.00 [−0.05, +0.05] | 0.53 | 0.27 | 15 |
| V4 + cited claims | 0.96 [0.95, 0.97] | 0.62 [0.61, 0.63] | −0.01 [−0.07, +0.05] | 0.55 | 0.30 | 18 |

- **Telling the agent how to investigate is worth 0.10 of fault accuracy** (V1 → V2), in
  all three runs. The judge finds fewer hallucinations too. Dev gave the same order
  (0.51, 0.63, 0.62, 0.65).
- **Reflection and citations change what the agent does, not its results.**
  - On dev, V3 weighed and dismissed an alternative in 102 of 192 answers, against 60 for
    V2. V4 wrote cited claims in 188 of 192.
  - Neither moves accuracy outside ±0.05, and the judge's grades stay within the ±0.12 of
    a 60-case sample.
  - V4's citations did not lower the hallucination rate. Its evidence is 60% longer, so
    there are more claims for one to be contradicted.
  - Both cost time: 15 and 18 s a case, against 13.

**Run-to-run variation.**
- Each version's three runs agree within 0.03 on every mean score.
- Case by case, though, two runs of the same prompt disagree on the fault type in 7–18%
  of the cases.
- On RE3's 27 cases, fault accuracy moved by up to 0.11 between identical runs (V1: 0.30,
  0.33, 0.41; V3: 0.33, 0.44, 0.33).
- The bootstrap intervals cover the choice of cases, not this. So a difference that rests
  on a few RE3 cases of a single run, such as the topology ablation's +0.07, is not
  evidence.

### Caveats and cost

- **Each Opus configuration ran once.** Haiku's repeats suggest means move by up to 0.03
  between runs, and single cases far more.
- **The judge's grades are on 60 cases per row**, so their intervals are about ±0.12.
  The judge was checked against perturbations and a second judge, not yet against people
  (see *LLM-as-a-judge*).
- **RE1 is not in A and B**, since it has metrics only.
- **Cost.** The study took 635 Opus cases ($97), 4,198 Haiku cases ($20) and 624
  judgments ($40): about $157 at API prices (Claude Code's estimates), all within the
  plan's limits. The 5-hour limit stopped the work four times, and the batches waited
  each one out.

## Synthetic distractors

RCAEval's incidents are clean: one fault, and little else going on. Real ones come with noise:
a batch job eating CPU on another service, a slow leak, a component that starts logging
errors for its own reasons. Does a planted anomaly that is *not* the root cause lead the
methods astray?

**How they are made** (`aiops-data distractors`, in `src/aiops/data/distractors.py`):
- **Copies.** It copies chosen cases into a separate data directory and plants one
  anomaly in each.
- **The bystander.** The anomaly goes on a *bystander*: a real service of the system other
  than the root cause. When possible, it is one that neither depends on the root cause nor
  is depended on by it, so its anomaly cannot be a symptom of the fault.
- **The fault is left as it is**, so the ground truth stays the same.
- **Four kinds,** taken in turn within each dataset:

  | Kind | What is planted on the bystander | When |
  |---|---|---|
  | `cpu-spike` | CPU rises and stays up (a noisy neighbour) | 10–60 s after the alert |
  | `memory-leak` | Memory climbs steadily to the end of the window | from 10–60 s after the alert |
  | `early-onset` | Like `cpu-spike`, so the first service to change is not the root cause | 30–90 s *before* the alert |
  | `error-logs` | A new error every 1–4 s (cases with logs only) | from 10–60 s after the alert |

- **Sized like the fault.** Each distractor is as large as the fault: its factor is the
  largest change of the root cause's own metrics, kept within 3–20x for CPU and 2–10x for
  memory (median 16x).
  - The injected faults are strong, so a small distractor would be dismissed on size
    alone.
  - One this large can only be told from the fault by how it behaves: what it affects,
    when it starts, and which mechanism it follows.
- **Isolation.** The generator is evaluator-side code, since it reads the labels to choose
  the bystander and size the distractor. The copies are an ordinary blind view, with the
  same case ids and labels. What was planted where stays in `labels/distractors.json`, and
  the agent sees an ordinary case.
- **Disk.** Unchanged files are hardlinks: 192 cases take 191 MB.

`compare --distractors` adds three columns:
- `fooled`: the share of cases where the bystander's service is ranked first;
- `distractor top 3`: where it is ranked in the top three;
- `mentioned`: where the answer's evidence names it.

On the original cases, the same table is the control: how often a method ranks that
service first when nothing was planted there.

**Results** on the 192 test cases of the model comparison, each paired with its original
(`benchmarks/distractors.toml`). The agent runs used v4's tools, as the runs on the
originals did.

| Method | AC@1 | with distractors | difference | fooled | distractor in top 3 | evidence names it |
|---|---:|---:|---|---:|---:|---:|
| `cpu` | 0.62 | 0.41 | −0.21 [−0.27, −0.15] | 0.42 | 0.64 | – |
| `anomaly` | 0.77 | 0.63 | −0.13 [−0.19, −0.08] | 0.16 | 0.68 | – |
| Haiku 5.5, V2 (built-in prompt) | 0.96 | 0.82 | −0.14 [−0.20, −0.08] | 0.16 | 0.65 | 0.79 |
| Haiku 5.5, V3 (reflection) | 0.97 | 0.82 | −0.15 [−0.21, −0.09] | 0.15 | 0.67 | 0.78 |
| Opus 5.5, medium | 0.97 | 0.91 | −0.07 [−0.12, −0.02] | 0.08 | 0.74 | 0.69 |

On the originals, no method ranks the would-be bystander first in more than 1% of cases.
Here is the share fooled, per kind of distractor:

| Method | cpu-spike (67) | early-onset (48) | error-logs (30) | memory-leak (47) |
|---|---:|---:|---:|---:|
| `cpu` | 0.70 | 0.67 | 0.00 | 0.02 |
| `anomaly` | 0.21 | 0.19 | 0.03 | 0.13 |
| Haiku, V2 | 0.18 | 0.38 | 0.00 | 0.00 |
| Haiku, V3 | 0.15 | 0.40 | 0.00 | 0.00 |
| Opus | 0.13 | 0.12 | 0.00 | 0.02 |

- **Every method loses accuracy. The agent's lead depends on the model.**
  - Haiku loses as much as the `anomaly` baseline: both are fooled in 16% of the cases,
    though on different ones (9 of 30 in common).
  - Opus loses half as much.
- **The agents see the distractor.** Their evidence names it in 69–79% of the cases, and
  most of the time they set it aside.
- **The early onset is Haiku's weak spot.**
  - 38% of these distractors fooled Haiku. It leans on "which service changed first", the
    rule this distractor breaks.
  - Opus was fooled by 12%: it also asks whether the change explains the callers'
    symptoms.
- **Opus is fooled where metrics are all there is.**
  - On RE1 it was fooled in 11 of 75 cases (15%), against 2 of 90 on RE2. In RE2, logs and
    traces show that the bystander's CPU affects nothing.
  - With metrics alone, a CPU plateau the size of a CPU fault looks like one.
  - Its 16 fooled cases are nearly all (15) among Haiku's 30: they are the hard ones.
- **Error logs and memory climbs fool no agent (0–2%).** The agents check whether a
  service's errors or memory explain the callers' symptoms, and here they explain nothing.
  The `anomaly` baseline takes 13% of the memory climbs.
- **The reflection prompt doesn't help** (*C. Models and prompt versions*, above). V3 is
  fooled as often as V2, and in 25 of its 29 cases on the same ones.
- **The fault type suffers less.** Opus's fault accuracy goes from 0.79 to 0.75 (−0.03
  [−0.08, +0.01]): a fooled answer misses the service, not the fault's reading.
- **Cost:** Opus 192 cases at $0.14 each, and Haiku 2 × 192 at half a cent. That is about
  $29 at API prices.

## Diagnostic reports

An answer, a ranked list with an evidence summary, is not what an on-call engineer needs at
2 a.m. `aiops-eval report` adds a stage after the investigation that turns the answer into
an incident report. The code is in `src/aiops/agent/report.py`.

**The reporter.**
- **What it sees.** It sees what the agent saw: its tool calls with what they returned,
  its notes, and its answer. It never sees the ground truth. It runs in a `claude -p`
  session without tools, checked like the judge's, on Sonnet 5.5 by default.
- **It verifies the evidence.** It breaks the agent's evidence into claims and checks each
  against the tool outputs: supported, contradicted or not found. The report rests on the
  supported claims.
- **It writes the report:**
  - a summary;
  - the root cause and fault type, with a confidence and the reason for it;
  - a timeline of onsets;
  - the services affected;
  - the evidence, each claim with its check and the calls it comes from;
  - the candidates ruled out, and why;
  - remediation steps, in the order contain, find the cause, fix, each with its risk;
  - how to verify the fix.
- **The runbook.** It also gets the runbook of the fault type the agent named, unless
  `--no-runbook`. Each fault's runbook now ends in a *Remediation* section, written for the
  fault type and not for any case.
- **Where reports go.** They are kept in `runs/<run>/reports/<reporter>/`, apart from the
  run's answers, which they never change.
- **The dashboard.** The case replay shows a run's reports after its answer.

```bash
uv run aiops-eval report agent-opus-5-5-medium-v4 --case TT-270e8011            # write
uv run aiops-eval report agent-opus-5-5-medium-v4 --case TT-270e8011 --grade    # and grade
uv run aiops-eval report agent-opus-5-5-medium-v4 --show TT-270e8011            # as Markdown
```

**Grading actionability** (`--grade`, `src/aiops/evaluation/report_judge.py`). A grader,
also Sonnet and also tool-free, reads the ground truth with the report. It grades:
- **remediation fit:** whether the steps address the true root cause and its fault's
  mechanism (`fits`), only the service (`partly`), or another service or fault (`misses`);
- **specificity;**
- **safety:** whether a step could make things worse without need;
- **verification:** whether it names signals to watch;
- **actionability**, from 1 to 5: 5 when an engineer could follow the steps now and they
  would resolve the incident.

**Results.** The full agent's answers were reported (Opus 5.5 at medium effort), on the
judge's 60-case sample (RE2 and RE3, balanced by fault). Each case got two reports, one
with the runbook and one without, and both were graded. A report costs $0.11 at API
prices, a grade $0.01. Seven of about 127 report sessions tried to call a tool that doesn't
exist (the session has none) and were retried: the check fails any session that calls a
tool.

| Reports | fits | partly | misses | specific | risky | verification concrete | actionability |
|---|---:|---:|---:|---:|---:|---:|---:|
| With the runbook | 0.83 | 0.13 | 0.03 | 1.00 | 0.00 | 1.00 | 3.82 |
| Without it | 0.83 | 0.13 | 0.03 | 1.00 | 0.00 | 1.00 | 3.82 |

- **The runbooks' remediation adds nothing here.** A case's two reports get the same grade
  in 52 of the 60 cases; 4 do better with the runbook and 4 worse (difference 0.00 [−0.08,
  +0.10]).
  - The model already knows the standard remediation for CPU, memory, disk, network,
    socket and code faults.
  - The runbooks' value is in naming the fault type (*B. Ablations*, above), not in what
    to do about it.
  - The idea that runbooks might matter for actionability rather than accuracy doesn't
    hold for these faults.
- **A report is as good as its diagnosis.** Actionability averages 3.98 when the agent
  named the fault type right (51 cases), and 2.89 when it didn't (9). Steps for the wrong
  fault target the right service but the wrong mechanism.
- **The confidence means something.**
  - All 21 reports marked high had both the root cause and the fault type right.
  - Every error was among the 39 marked medium (root cause 0.97, fault type 0.77). None
    was marked low.
  - So a high-confidence report is safe to act on, and a medium one asks for a second
    look.
  - The reporter also names what the investigation left out. In TT-270e8011 it noted that
    neither logs nor traces were read, "so a code fault is not excluded", and the fault
    was a code fault.
- **The reporter's check of the evidence and the judge's agree only loosely.**
  - Both flag about one report in ten as resting on a contradicted claim (10% and 12%),
    but not the same ones: the same verdict in 85% of the reports, Cohen's kappa 0.22.
    Both flag 2, the reporter alone 4, and the judge alone 5.
  - Of the reporter's 507 claim checks, 93% are supported, 1.2% contradicted and 5.7% not
    found.
  - Plain contradictions are caught. Finer ones, such as a number read off the wrong
    series, slip past one checker or the other.

## Failure analysis

The scores say how often a method is wrong. `aiops-eval failures` says where it goes wrong,
and why. The code is in `src/aiops/evaluation/failures.py`. It is evaluator-side: it reads
the labels, and the cases' data to see which signals were recorded.

**Each case gets one outcome:**

| Outcome | Meaning |
|---|---|
| `no answer` | The session failed (an error, a usage limit). |
| `near miss` | The true root cause is ranked second or third. |
| `far miss` | It is ranked lower. |
| `not named` | It is not in the ranking. |
| `wrong fault type` | The root cause is right, the fault type is not. |
| `right` | The root cause is right, and the fault type too when the method names one. |

**What lies behind the outcome:**
- **A missed root cause.** How the service ranked first relates to the true one in the
  topology:
  - a *caller*, which shows the fault as a symptom: the cause mistaken for its effect;
  - a *dependency* of the root cause;
  - or *unrelated*.

  It also records whether the answer's evidence names the true root cause.
- **A wrong fault type.** It records the pair (true type, type named), and whether the
  case holds the signal that tells the true type. That signal is the root cause's own
  `cpu`, `mem`, `diskio` or `socket` series, its `latency-50` and `latency-90` for delay
  and loss, and logs for a code fault. It also records whether the agent read any logs.
- **Right for the wrong reasons**, when a judge graded the run, and why: relies on prior,
  contradicted claims, mechanism misses.

```bash
uv run aiops-eval failures agent-opus-5-5-medium-v3+agent-opus-5-5-medium-v4 \
    agent-sonnet-5-5-medium-v3+agent-sonnet-5-5-medium-v4 agent-haiku-5-5-medium-v4 \
    anomaly cpu --split test --per-group 1 --csv failures.csv
```

**Results** on the 192 test cases of the model comparison. Shares are pooled over the
datasets, not means over them. A baseline names no fault type, so its `right` counts the
root cause alone.

| Method | right | wrong fault type | near miss | far miss | not named |
|---|---:|---:|---:|---:|---:|
| Opus 5.5 | 0.80 | 0.18 | 0.02 | 0.00 | 0.01 |
| Sonnet 5.5 | 0.72 | 0.24 | 0.02 | 0.00 | 0.02 |
| Haiku 5.5 | 0.71 | 0.26 | 0.03 | 0.00 | 0.01 |
| `anomaly` | 0.82 | – | 0.15 | 0.04 | 0.00 |
| `cpu` | 0.62 | – | 0.14 | 0.18 | 0.06 |

- **The agents' errors are in the fault type, not the service.** They miss the root cause
  in 2–4% of the cases, and name the wrong fault type in 18–26%.
- **Many fault-type errors can't be fixed from the data.**
  - RE1 records no disk series, and a disk stressor shows up as a CPU rise.
  - Opus named all 15 RE1 disk faults CPU; Sonnet and Haiku named 14 of them CPU.
  - That is 15 of Opus's 34 fault-type errors. Without them, its fault type is right in
    89% of the cases with the right root cause, instead of 82%.
  - No model or prompt can tell these apart. The honest answer would be "cpu or disk".
- **Loss read as delay is the commonest reasoning error.**
  - Each model named 7–10 loss faults as delay.
  - In every one of these cases, the root cause's latency-50 and latency-90 series were
    recorded, and the runbook's p90/p50 rule tells the two apart.
- **On code faults, the weaker models don't read the logs.**

  | Model | Code faults named wrong | Of those, no logs read |
  |---|---:|---:|
  | Sonnet | 14 of 24 | 12 |
  | Haiku | 16 of 25 | 5 |
  | Opus | 6 of 26 | 2 |

- **When an agent misses the root cause, it has seen it.**
  - Opus missed 4. In 3 of them it ranked a caller first, the symptom over its cause.
  - All 4 answers name the true root cause in their evidence.
  - Of the `anomaly` baseline's 35 misses, 51% rank a caller first, 11% a dependency, and
    37% an unrelated service.
- **RE1, with metrics only, holds half of the agents' errors** (51%).
- **Two cases defeat every method.** Both are RE1 loss faults:
  - OB-4fa7411c, productcatalogservice;
  - SS-49749367, payment, where four of the five rank its caller orders first.
- **Right for the wrong reasons is mostly the wrong fault type.** The judge found the
  mechanism missing in 94–100% of these answers (Opus and Sonnet; it judged only RE3 of
  Haiku's v4).

`aiops-eval mlflow` logs each run's shares as `failures/...` metrics and attaches its
`failures.csv`.

## Experiment tracking

Every run is already recorded in its directory: `run.json` holds the method and its
parameters, and `predictions.jsonl` holds the answers. `aiops-eval mlflow` copies them into
[MLflow](https://mlflow.org), one MLflow run per run, for browsing and comparing in its UI.
The run directories stay the record, and MLflow is a view of them.
The code is in `src/aiops/evaluation/tracking.py`, and MLflow is an optional dependency.

```bash
uv sync --extra mlops
uv run aiops-eval mlflow                     # every run directory
uv run aiops-eval mlflow agent-opus-5-5-medium-v3+agent-opus-5-5-medium-v4   # a joined run
uv run mlflow ui --backend-store-uri sqlite:///$HOME/aiops-data/mlflow/mlflow.db --port 5001
```

**What each MLflow run holds**
- **Params:** the method and its parameters: model, effort, tool budget, and the prompt
  and tools versions.
- **Metrics:** the scores and costs that `aiops-eval compare` prints, over the run's
  cases. MLflow doesn't allow `@` in names, so `AC@1` is logged as `AC_1`.
  - Over each split too (`test/AC_1`, `test/fault_acc`, ...). Use these to compare runs
    that cover different cases: the baselines ran on all 735 cases, most agent runs on
    the test split.
  - Per dataset (`RE2-OB/AC_1`, ...).
  - Each judge's shares, when the run was judged (`judge-sonnet-5-5-medium/hallucinated`,
    ...), and each reporter's grades (`report-sonnet-5-5-medium/actionability`, ...).
  - Where the run goes wrong (`failures/near_miss`, `failures/wrong_fault_type`, ...; see
    *Failure analysis*).
- **Artifacts:** `run.json`, `scores.json`, `case_scores.csv`, and `failures.csv`, the
  outcome of each case.
- **Tags:** the run's name (`aiops.run`), and a fingerprint of the files it was made from.

**How syncing works**
- **Store.** By default it is a SQLite file in the data directory
  (`<data>/mlflow/mlflow.db`, artifacts next to it). `--tracking-uri` or
  `$MLFLOW_TRACKING_URI` point elsewhere.
- **Syncing again** skips every run whose files are unchanged, and replaces a changed one
  rather than adding a second copy. A replaced run's local artifacts are removed.
- **Speed.** All 48 runs take about 7 seconds and 10 MB.
- **Isolation.** It is evaluator-side code, since the scores read the labels.
- **Joined runs.** `A+B` joins runs as `compare` does, B's cases replacing A's. A case's
  judgments and grades come from the part its answer comes from.
  - So a join only reads well when the parts cover different cases.
  - Haiku's `v4` covers every dataset, so `agent-haiku-5-5-medium-v3+agent-haiku-5-5-medium-v4`
    is all v4. Only v4's RE3 answers were judged, and the judge's numbers for Haiku above
    come from v3's RE1 and RE2 answers and v4's RE3 ones.
  - Compare those per part, not joined.

## Dashboard

A web dashboard over the runs: React and TypeScript in `web/`, a FastAPI service in
`src/aiops/dashboard/`, and PostgreSQL. It has six pages, and incident tickets
([Tickets](#tickets), below).

- **Overview:** headline figures for the current version (Opus 5.5, RE3 from the rerun
  with public ids, as in the tables above), then one comparison side by side: the models,
  the ablations, RE3 before and after the case-id fix, or the agent's versions. It shows
  scores, cost per case, the scores per fault type and per dataset, the LLM judge's
  verdicts, and the runs in the database. Every chart switches to its table. `?compare=case-ids` opens a comparison
  directly.
- **Cases:** every case with its ground truth and what up to three runs answered. Filter by
  dataset, split, fault type, or where the runs disagree.
- **Case replay:** the chosen runs' investigations of one case, side by side, step by
  step. Each step shows the tool, its arguments and what it returned, and the replay ends
  on each run's answer and evidence. The ground truth stays hidden until you reveal it.
  The reveal also shows what the LLM judge found of each answer: its verdict, its
  rationale, and each claim, found or not in the tool outputs. When the replay reaches the
  answer, the run's incident reports follow (see [Diagnostic reports](#diagnostic-reports)):
  remediation, verification, the evidence as the reporter checked it, and the timeline.
  They come from the investigation alone, so they show before the reveal. `?step=all` opens
  a replay with every step shown, and `?reveal=1` opens it with the answer revealed.
- **Annotate:** people grade a sample of judged answers with the judge's rubric, to check
  the judge (see [LLM-as-a-judge](#llm-as-a-judge)). The judge's verdict and the model stay
  hidden. `?annotator=<name>` fills in the name.
- **Live run:** runs the agent on a case now, as `aiops-eval run agent` does (the seven
  tools, the same isolation and checks), and streams its steps as they happen. It uses the
  plan's quota, so only one session runs at a time. Haiku costs about half a cent a case.
  The session is recorded as a run, `runs/live-<model>-<effort>/`, and shows up in the
  replay view. A finished session's answer can be opened as a ticket.
- **Chat:** a conversation with the agent about one incident.
  - The first message names the incident by its public id. It starts as the evaluation's
    task, and can be edited.
  - The agent investigates with the seven tools, then answers: the root cause, the fault
    type and the evidence, with a reply in plain words. The ground truth can be revealed
    after the answer.
  - Follow-up questions ("why not its caller?", "how do we fix it?") are new turns of the
    same session, so the agent still has the tool outputs it read. It can call the tools
    again, with a fresh budget for each answer.
  - `?captions` adds a line that says what is on screen, for a recording without sound.
  - Details in *Chat sessions* below.
- **Tickets:** the incident tickets opened from the answers (see [Tickets](#tickets)).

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
command line. Runs join as `A+B` there too, B's cases replacing A's, and a joined run's
judgments come from the part each answer comes from. The steps of each agent session are
read from its transcript. The database
holds the ground truth, so treat it like `runs/` and `labels/`: agent sessions never see
it. The case and replay endpoints carry no answer; `/api/cases/{id}/truth` reveals it.

**API.** `/api/overview`, `/api/runs`, `/api/compare?run=...&split=test&per_group=1`,
`/api/judgments?run=...`, `/api/cases`, `/api/cases/{id}`, `/api/cases/{id}/truth`, `/api/cases/{id}/runs/{run}`,
`/api/live`, which starts a session (POST) and streams its events
(`/api/live/{id}/events`, server-sent events), `/api/chat`, which opens a chat (POST),
takes its messages (`/api/chat/{id}/messages`) and streams its events
(`/api/chat/{id}/events`), `/api/tickets` (below), and `/api/config`,
which says whether the server is a read-only demo ([Deploying](#deploying-a-read-only-demo)).

**Chat sessions.** A chat is one `claude -p --input-format stream-json` process
(`src/aiops/dashboard/chat.py`). The engineer's messages go to its stdin, one turn each.
- The conversation stays in that process. With `--no-session-persistence`, nothing goes to
  Claude Code's session store.
- Its flags are the run's: the seven tools, no built-in ones, `--restricted`, an empty
  working directory and the tool-call budget. Each turn is checked as a run's session is:
  its tools, its model and the calls it made. A turn that breaks the isolation ends the
  chat.
- The system prompt is the agent's, with one change: it says that this is a conversation
  and that the engineer may ask follow-ups, where the run's prompt says that nobody will
  answer.
- Every answer has the run's answer schema plus `reply`. So each turn restates the
  current root cause and fault type, and the page shows them when they change.
- Chats are not scored: the system prompt differs from the evaluated one. Each chat's
  transcript is kept in `runs/chats/<id>.jsonl`.
- One chat is open at a time, since chats run on the account's plan. A new chat closes
  the old one, and an idle chat closes after 15 minutes.
- An Opus answer takes about 20 seconds, and a follow-up about 10.

### Tickets

An answer is where an incident starts, not where it ends. A ticket turns one run's answer
to one case into work an on-call engineer follows to the end. The code is in
`src/aiops/dashboard/tickets.py`, and the pages are *Tickets* and a ticket's own page.

**Opening a ticket**
- **From the dashboard:** with *Open a ticket* under an answer in the case replay, or under
  a live session's answer.
- **From the command line**, on every answer of a run that has no ticket yet:
  `aiops-dashboard tickets RUN [--case ID ...] [--assignee NAME]`.
- **One ticket per answer.**

**What a ticket holds**
- **The diagnosis, copied when the ticket was opened:** the ranked root causes, the fault
  type, the evidence, and the incident report when the answer has one.
  - Loading a run again replaces the run's rows, and never touches its tickets: the
    tickets have no foreign key to the run.
  - Like the case pages, a ticket shows what the investigation found, never the ground
    truth. To compare, its case link opens the replay on its run, where the answer stays
    hidden until revealed.
- **A checklist:** the report's remediation steps (with their risk) and verification
  steps. People check them off and add their own.
- **A timeline:** every change, comment and step checked, with who made it and when.
- **Severity,** proposed from the report's impact and changeable by people:
  - `sev2` when a user-facing entry point (`frontend`, `front-end`, `ts-ui-dashboard`)
    or three or more services show symptoms;
  - `sev3` otherwise, and when there is no report;
  - `sev4` when the report lists no impact;
  - `sev1` is left to people.

**Statuses.** A ticket goes `open` → `investigating` → `mitigated` → `resolved` → `closed`:

| From | It can become |
|---|---|
| open | investigating, mitigated, resolved, closed |
| investigating | mitigated, resolved, open |
| mitigated | resolved, investigating |
| resolved | closed, open (reopened) |
| closed | open (reopened) |

The service refuses any other move.
- **Closing a ticket that wasn't resolved** needs a reason, such as a duplicate or a false
  alarm.
- **A refused change leaves the ticket as it was,** even when other fields came with it.
- **Resolving** stamps the time, and reopening clears it.

**People.** There are no accounts: it is a local tool. Every change carries the name of
whoever made it, which the browser remembers. Assignees are names too.

**API.**
- `GET /api/tickets`, filtered by `status`, `severity`, `assignee` (empty for unassigned),
  `service`, `case_id`, `run`, and `q`, which searches titles, summaries, services, cases
  and `#id`. It returns the counts per status too.
- `POST /api/tickets` opens one.
- `GET /api/tickets/{id}` returns it with its checklist, its timeline and the statuses it
  can move to.
- `PATCH /api/tickets/{id}` changes the status, assignee, severity or title, with a note.
- `POST /api/tickets/{id}/comments` adds a comment.
- `PATCH /api/tickets/{id}/steps/{seq}` checks or unchecks a step, and
  `POST /api/tickets/{id}/steps` adds one.
- Refused moves answer 409, unknown tickets 404, and bad names or fields 422.

`aiops-dashboard serve` creates the tickets' tables on a database ingested before they
existed.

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

`tests/test_tickets.py` covers:
- opening a ticket from an answer with a report, and from one without;
- one ticket per answer;
- no ground truth in a ticket;
- every status move, the refused ones, and a refused change rolled back whole;
- the timeline;
- checklists and comments;
- filters and search;
- tickets surviving a new ingest;
- the command line.

`tests/test_chat.py` covers chats on a fake `claude` that reads stream-json from stdin:
- the session's flags and isolation;
- the first message naming the incident;
- follow-ups with a budget of their own;
- the transcript;
- a turn that breaks the isolation ending the chat;
- one chat at a time;
- idle chats closing;
- chats being off in the demo.

`tests/test_demo.py` covers the read-only demo: every change refused, reads still served,
live runs, chats and annotations off, a read-only connection refusing writes, and `--demo` from
the flag or `$AIOPS_DEMO`.

They need a PostgreSQL server where they can create a throwaway database
(`$AIOPS_TEST_DATABASE_URL`, default `postgresql://localhost/postgres`), and skip
otherwise. `npm run build` type-checks the front end.

### Deploying a read-only demo

`aiops-dashboard serve --demo` (or `AIOPS_DEMO=1`) serves the dashboard read-only, for a
public deployment:
- Only GET requests are answered. Every other request gets 403, and the database
  connections start each transaction READ ONLY, so nothing can write.
- Live runs and chats are off: they would run on the account's plan. Annotations are off
  too.
- The pages hide the controls that would change anything and say it's a demo. The
  Tickets pages say their tickets are examples.

The pages read only the database, so a demo needs no benchmark data: one image and a
PostgreSQL database. The `Dockerfile` builds the front end with Node, then serves it with
the FastAPI app. The image starts in demo mode and listens on `$PORT` (default 8000):

```bash
docker build -t aiops-dashboard .
docker run --rm -p 8080:8000 \
  -e AIOPS_DATABASE_URL="postgresql://$(whoami)@host.docker.internal/aiops" aiops-dashboard
```

**Hosting.** One free setup: a [Neon](https://neon.tech) database (Postgres 17) and a
[Render](https://render.com) web service, in the same region (here US West, Oregon): every
page makes several queries, so the service should be next to its database.

1. **Load the database.** Create a Neon project and copy its direct connection string
   (the host without `-pooler`). It holds a password: keep it out of the repo. Then copy
   the local database into it:

   ```bash
   export LC_ALL=en_US.UTF-8 NEON_URL='postgresql://...neon.tech/neondb?sslmode=require'
   pg_dump -Fc --no-owner --no-acl -d aiops -f ~/aiops-data/aiops.dump
   pg_restore --no-owner --no-acl -d "$NEON_URL" ~/aiops-data/aiops.dump
   psql "$NEON_URL" -Atc "SELECT count(*) FROM runs"    # as many runs as locally
   ```

   About 240 MB, most of it the replays' steps. To update it later, ingest locally, dump
   again, and restore with `--clean --if-exists`.
2. **Deploy.** In Render, create a Blueprint from this repository: `render.yaml` defines
   the service (Docker, free plan, health checks on `/api/config`). Enter the Neon
   connection string as `AIOPS_DATABASE_URL` when asked. Each push to `main` deploys
   again.

The health check reads no database, so the database can sleep between visits. A free
Render service also sleeps after 15 idle minutes, and the first visit after that waits
about a minute for it to start.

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
