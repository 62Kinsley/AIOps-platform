"""``aiops-eval``: run an RCA method over the blind view and score it the way RCAEval does.

    aiops-eval run anomaly                              # every built dataset, every case
    aiops-eval run anomaly -d RE2-OB --split dev --limit 5
    aiops-eval score anomaly --split test --by-fault    # re-score a finished run
    aiops-eval compare anomaly anomaly-common --split test --per-group 1
    aiops-eval batch benchmarks/model-comparison.toml --dry-run   # a plan of runs
    aiops-eval judge agent-opus-5-5-medium-v3 --split test --per-group 1   # LLM-as-a-judge
    aiops-eval report agent-opus-5-5-medium-v4 --case TT-270e8011 --grade  # incident reports
    aiops-eval failures agent-opus-5-5-medium-v4 anomaly --split test   # where runs go wrong
    aiops-eval mlflow                                   # sync every run into MLflow

A run lives in <data dir>/runs/<name>/ (name: --name, default the method):
run.json and predictions.jsonl, which are label-free, and after scoring
scores.json and case_scores.csv, which hold the ground truth.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from aiops.agent.claude_code import DEFAULT_MODEL, FULL_NAMES, ClaudeCodeAgent
from aiops.agent.pipeline import FixedPipeline
from aiops.data.catalog import DATASETS, DataLayout, normalize_dataset
from aiops.data.dataset import MANIFEST_FILE
from aiops.evaluation.baselines import AnomalyRanking, TraceLatencyRanking
from aiops.evaluation.compare import CI_METRICS, SCORE_COLUMNS, bootstrap, case_costs, compare
from aiops.evaluation.runner import (PREDICTIONS_FILE, RUN_FILE, Method, StopRun,
                                     load_predictions, run_method)
from aiops.evaluation.scoring import (FAULT_ACC, JOINT_ACC, NOT_RUN, SCORES_FILE, SPLITS,
                                      add_missing, macro_mean, resolve_cases, score_cases,
                                      select_cases, summarize, write_scores)

METHODS: dict[str, Callable[[DataLayout, argparse.Namespace], Method]] = {
    "anomaly": lambda layout, args: AnomalyRanking(layout),
    "anomaly-common": lambda layout, args: AnomalyRanking(layout, common_metrics_only=True),
    "cpu": lambda layout, args: AnomalyRanking(layout, kinds=("cpu",)),
    "trace-latency": lambda layout, args: TraceLatencyRanking(layout),
    "agent": lambda layout, args: _agent(layout, args),
    "pipeline": lambda layout, args: FixedPipeline(
        layout, model=args.model, effort=args.effort,
        timeout_s=getattr(args, "timeout", None) or 900.0),
}
AGENT_ONLY = ("without", "prompt", "agent_version", "timeout", "max_tool_calls",
              "runbook_ranking")
# the agent options that other methods take too
SHARED_OPTIONS = {"pipeline": ("timeout",)}
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
STOPPED = 3  # exit status of a run that stopped early (e.g. on a usage limit)
SUMMARY_COLUMNS = ["cases", "AC@1", "AC@3", "AC@5", "Avg@5", "MRR", "fine Avg@5", FAULT_ACC,
                   JOINT_ACC, "random AC@1"]
FAULT_COLUMNS = ["cases", "AC@1", "AC@3", "MRR", "fine Avg@5", FAULT_ACC, JOINT_ACC]
# --by: pooled tables, every dataset's cases of a group together
GROUPS = {"system": ("system",), "fault-type": ("fault_type",),
          "service": ("system", "root_cause_service")}
# compare: scores (means over datasets), then cost per case and failed cases
COMPARE_NAMES = {"tool_calls": "calls", "refused_calls": "refused", "seconds": "s/case",
                 "cost_usd": "$/case"}
COMPARE_COLUMNS = SCORE_COLUMNS + list(COMPARE_NAMES.values()) + ["errors"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aiops-eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="data directory (default: $AIOPS_DATA_DIR or ./data)")
    parser.add_argument("--runs-dir", type=Path, default=None,
                        help="where runs live (default: <data dir>/runs)")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a method on blind cases, then score it")
    run.add_argument("method", choices=sorted(METHODS))
    _selection_args(run)
    run.add_argument("--name", help="run name (default: the method name)")
    run.add_argument("--fresh", action="store_true", help="discard the run's earlier predictions")
    run.add_argument("--jobs", type=int, default=1, help="cases to run at once (default: 1)")
    run.add_argument("--model", default=DEFAULT_MODEL,
                     help="agent and pipeline: model (default: %(default)s)")
    run.add_argument("--effort", default="medium", choices=EFFORTS,
                     help="agent and pipeline: effort level (default: %(default)s)")
    run.add_argument("--without", nargs="+", metavar="TOOL", choices=list(FULL_NAMES),
                     help="agent: tools to take away, for an ablation (default: none)")
    run.add_argument("--prompt", type=Path, metavar="FILE",
                     help="agent: another system prompt ({max_tool_calls} is filled in)")
    run.add_argument("--agent-version", metavar="COMMIT",
                     help="agent: the prompt and tools of this git commit (default: this code's)")
    run.add_argument("--max-tool-calls", type=int, metavar="N",
                     help="agent: tool calls per case, enforced (default: 20)")
    run.add_argument("--timeout", type=float, metavar="SECONDS",
                     help="agent and pipeline: time limit per case (default: 900)")
    run.add_argument("--runbook-ranking", choices=["bm25", "vector", "hybrid"],
                     help="agent: how search_runbooks ranks the runbooks: keywords (bm25, the "
                          "default), embeddings in ChromaDB (vector), or both (hybrid)")
    run.add_argument("--retries", type=int, default=0, metavar="N",
                     help="run failed cases again, up to N more times (default: 0)")

    score = sub.add_parser("score", help="score an existing run")
    score.add_argument("run", help="run name, e.g. anomaly")
    _selection_args(score)

    batch = sub.add_parser("batch", help="run a plan of several runs, waiting out usage limits")
    batch.add_argument("plan", type=Path, help="a TOML (or JSON) plan, see aiops.evaluation.batch")
    batch.add_argument("--dry-run", action="store_true",
                       help="show what would run, and an estimate of its cost, and stop")
    batch.add_argument("--ingest", action="store_true",
                       help="load each finished run into the dashboard database")

    judge = sub.add_parser("judge", help="LLM-as-a-judge: were the answers right for the right "
                                         "reasons?")
    judge.add_argument("runs", nargs="+", metavar="RUN", help="agent runs to judge")
    _selection_args(judge)
    judge.add_argument("--judge-model", default="claude-sonnet-5-5",
                       help="the judge's model (default: %(default)s)")
    judge.add_argument("--judge-effort", default="medium", choices=EFFORTS)
    judge.add_argument("--perturb", choices=["swap-data", "tamper-numbers"],
                       help="judge corrupted inputs, to check the judge itself")
    judge.add_argument("--jobs", type=int, default=2, help="judgments at once (default: 2)")
    judge.add_argument("--agreement", nargs=2, metavar="JUDGE",
                       help="compare two judges' verdicts on the cases both judged, and stop")
    judge.add_argument("--sample", type=int, metavar="N",
                       help="write a sample of about N judged answers for people to annotate "
                            "(runs/annotations/sample.json), and stop")
    judge.add_argument("--human", metavar="ANNOTATOR",
                       help="compare the judge with a person's annotations "
                            "(runs/annotations/ANNOTATOR.jsonl), and stop")

    report = sub.add_parser("report", help="incident reports of a run's answers: evidence "
                                           "checked, remediation, verification")
    report.add_argument("runs", nargs="+", metavar="RUN", help="agent runs")
    _selection_args(report)
    report.add_argument("--reporter-model", default="claude-sonnet-5-5",
                        help="the reporter's model (default: %(default)s)")
    report.add_argument("--reporter-effort", default="medium", choices=EFFORTS)
    report.add_argument("--no-runbook", action="store_true",
                        help="write the reports without the fault's runbook (its remediation)")
    report.add_argument("--jobs", type=int, default=2, help="reports at once (default: 2)")
    report.add_argument("--grade", action="store_true",
                        help="then grade the reports' actionability against the ground truth")
    report.add_argument("--show", metavar="CASE", help="print one case's report and stop")

    runbooks = sub.add_parser("runbooks", help="replay a run's runbook searches with each "
                                               "ranking: is the fault's runbook found?")
    runbooks.add_argument("runs", nargs="+", metavar="RUN", help="agent runs")
    _selection_args(runbooks)

    compare = sub.add_parser("compare", help="score runs side by side on the cases they all have")
    compare.add_argument("runs", nargs="+", metavar="RUN",
                         help="run names, e.g. anomaly; A+B joins two runs, B's cases replacing "
                              "A's; A,B,C are repeats of one configuration")
    _selection_args(compare)
    compare.add_argument("--per-dataset", action="store_true",
                         help="also show AC@1, fine Avg@5 and fault acc per dataset")
    compare.add_argument("--distractors", action="store_true",
                         help="also show how often each run ranked the planted distractor first "
                              "(a data directory of aiops-data distractors)")
    compare.add_argument("--ci", action="store_true",
                         help="also show 95%% bootstrap intervals, and each run's difference from "
                              "the first run")

    failures = sub.add_parser("failures", help="where runs go wrong, and why: outcomes, misses "
                                               "against the topology, fault-type confusions")
    failures.add_argument("runs", nargs="+", metavar="RUN",
                          help="run names; A+B joins two runs, B's cases replacing A's")
    _selection_args(failures)
    failures.add_argument("--judge", default="judge-sonnet-5-5-medium",
                          help="whose judgments break down the right answers (default: "
                               "%(default)s; shown for runs it judged)")
    failures.add_argument("--csv", type=Path, metavar="PATH",
                          help="also write every case's row, with its run, to PATH")
    failures.add_argument("--show", type=int, default=10, metavar="N",
                          help="list at most N of the cases every run misses (default: 10)")

    mlflow = sub.add_parser("mlflow", help="sync the recorded runs into MLflow (needs the mlops "
                                           "extra)")
    mlflow.add_argument("runs", nargs="*", metavar="RUN",
                        help="default: every run directory; A+B logs a joined run")
    mlflow.add_argument("--tracking-uri",
                        help="default: $MLFLOW_TRACKING_URI, else sqlite:///<data>/mlflow/mlflow.db")
    mlflow.add_argument("--experiment", default="aiops-rca",
                        help="the MLflow experiment (default: %(default)s)")

    args = parser.parse_args(argv)
    layout = DataLayout(args.data_dir) if args.data_dir else DataLayout.default()
    runs_dir = args.runs_dir or layout.root / "runs"
    try:
        return {"run": _run, "score": _score, "compare": _compare, "batch": _batch,
                "judge": _judge, "runbooks": _runbooks, "report": _reports,
                "failures": _failures, "mlflow": _mlflow}[args.command](args, layout, runs_dir)
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _failures(args, layout: DataLayout, runs_dir: Path) -> int:
    """Where each run goes wrong, on the selected cases that every run has predicted."""
    from aiops.data.dataset import public_case_id
    from aiops.evaluation.failures import (MISSES, OUTCOMES, RELATIONS, confusion,
                                           failure_table, hard_cases)
    from aiops.evaluation.judge import VERDICTS, load_joined_judgments

    runs = {name: load_run(runs_dir, name) for name in dict.fromkeys(args.runs)}
    chosen = _selected(args, layout, _run_datasets(args.dataset, list(runs.values())))
    wanted = {case_id for ids in chosen.values() for case_id in ids}
    common = wanted.intersection(*(set(p["case_id"]) for p in runs.values()))
    if not common:
        print("no selected case is in every run")
        return 1
    print(f"{len(common)} cases ({args.split} split), the ones every run has; shares are of "
          "all these cases, pooled over datasets\n")
    tables = {name: failure_table(p[p["case_id"].isin(common)].reset_index(drop=True), layout)
              for name, p in runs.items()}

    def share(mask) -> float:
        return float(mask.mean()) if len(mask) else math.nan

    print("outcome of each case")
    print(_table(pd.DataFrame([{"run": n, "cases": len(t), **{o: share(t["outcome"] == o)
                                                               for o in OUTCOMES}}
                               for n, t in tables.items()]), ["run", "cases"], OUTCOMES))

    print("\nroot cause missed: what was ranked first instead (shares of the misses), and "
          "whether the evidence names the true root cause")
    rows = []
    for name, t in tables.items():
        misses = t[t["outcome"].isin(MISSES)]
        named = misses["mentioned"].dropna()
        rows.append({"run": name, "misses": len(misses),
                     **{r: share(misses["relation"] == r) for r in RELATIONS},
                     "evidence names it": share(named.astype(bool)) if len(named) else math.nan})
    print(_table(pd.DataFrame(rows), ["run", "misses"], RELATIONS + ["evidence names it"]))

    for name, t in tables.items():
        if t["fault_named"].isna().all():
            continue  # a method that names no fault type
        right_cause = t[t["outcome"].isin(["right", "wrong fault type"])]
        print(f"\n{name}: fault type, on the {len(right_cause)} cases with the right root cause")
        rows = []
        for fault, g in right_cause.groupby("fault_type"):
            wrong = g[g["outcome"] == "wrong fault type"]
            named = wrong["fault_named"].value_counts()
            no_logs = int((wrong["read_logs"] == False).sum())  # noqa: E712
            rows.append({"true type": fault, "cases": len(g), "wrong": len(wrong),
                         "signal missing": int((wrong["signal"] == "missing").sum()),
                         "no logs read": no_logs if fault == "code" else "-",
                         "named instead": ", ".join(f"{k} {v}" for k, v in named.items()) or "-"})
        print(_table(pd.DataFrame(rows), ["true type", "cases", "wrong", "signal missing",
                                          "no logs read", "named instead"], []))
        print("  (signal: the root cause's own series of that kind, latency-50/90 for delay "
              "and loss, logs for code)")
        print(confusion(t).to_string())

    rows = []
    for name, t in tables.items():
        judged = load_joined_judgments(runs_dir, name, args.judge)
        judged = judged[judged["error"].isna() & judged["case_id"].isin(common)]
        right = judged[judged["verdict"] != "wrong_answer"]
        wrong = right[right["verdict"] == VERDICTS[2]]
        if len(right):
            rows.append({"run": name, "judged right": len(right),
                         **{v: share(right["verdict"] == v) for v in VERDICTS[:3]},
                         "of those: prior": share(wrong["relies_on_prior"] == True),  # noqa: E712
                         "contradicted": share(wrong["contradicted"] > 0),
                         "mechanism misses": share(wrong["mechanism"] == "misses")})
    if rows:
        print(f"\nright answers, by {args.judge} (the cases it judged); then the reasons "
              "behind right for the wrong reasons")
        print(_table(pd.DataFrame(rows), ["run", "judged right"],
                     VERDICTS[:3] + ["of those: prior", "contradicted", "mechanism misses"]))

    if len(tables) > 1:
        hard = hard_cases(tables)
        print(f"\nroot cause missed by every run: {len(hard)} cases"
              + (f" (the first {args.show})" if len(hard) > args.show else ""))
        if len(hard):
            hard = hard.head(args.show).assign(case_id=lambda f: f["case_id"].map(public_case_id))
            print(hard.to_string(index=False))
    if args.csv:
        frame = pd.concat([t.assign(run=n) for n, t in tables.items()], ignore_index=True)
        frame.to_csv(args.csv, index=False)
        print(f"\n{len(frame)} rows -> {args.csv}")
    return 0


def _mlflow(args, layout: DataLayout, runs_dir: Path) -> int:
    """Sync runs into MLflow: one MLflow run per run, replaced when its files change."""
    import os

    try:
        from aiops.evaluation.tracking import default_tracking_uri, run_names, sync
    except ImportError as error:
        print(f"error: {error}; install MLflow with: uv sync --extra mlops", file=sys.stderr)
        return 1
    uri = args.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or default_tracking_uri(layout)
    names = args.runs or run_names(runs_dir)
    print(f"{len(names)} runs -> experiment {args.experiment} at {uri}", flush=True)
    results = sync(layout, runs_dir, names, tracking_uri=uri, experiment=args.experiment)
    for name, what in results:
        print(f"  {name}: {what}")
    counts = pd.Series([w.split(":")[0] for _, w in results]).value_counts()
    print(", ".join(f"{n} {what}" for what, n in counts.items()))
    print(f"browse them: mlflow ui --backend-store-uri {uri}")
    return 1 if any(w.startswith("failed") for _, w in results) else 0


def _selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-d", "--dataset", nargs="+", metavar="DATASET",
                        help="default: every built dataset (run) or every dataset of the runs")
    parser.add_argument("--split", choices=SPLITS, default="all",
                        help="dev: one case per (root cause, fault) to tune on; test: the rest")
    parser.add_argument("--per-group", type=int, metavar="N",
                        help="at most N cases per (root-cause service, fault), in id order")
    parser.add_argument("--per-fault", type=int, metavar="N",
                        help="then at most N cases per fault of each dataset, in id order")
    parser.add_argument("--limit", type=int, metavar="N",
                        help="at most N cases per dataset, in id order")
    parser.add_argument("--case", nargs="+", metavar="ID",
                        help="just these cases (full ids, or public ones such as OB-0078b4ee)")
    parser.add_argument("--by-fault", action="store_true",
                        help="also show scores per dataset and fault")
    parser.add_argument("--by", nargs="+", choices=list(GROUPS), default=[],
                        help="also show scores per system, fault type or root-cause service, "
                             "all datasets pooled")


def _selected(args, layout: DataLayout, datasets: list[str]) -> dict[str, list[str]]:
    """The case ids that the selection options pick, per dataset."""
    if getattr(args, "case", None):
        if args.dataset or args.per_group or args.limit or getattr(args, "per_fault", None):
            raise ValueError("--case names the cases: leave out -d, --per-group, --per-fault "
                             "and --limit")
        return resolve_cases(layout, args.case, args.split)
    return {d: select_cases(layout, d, args.split, args.limit, args.per_group,
                            getattr(args, "per_fault", None)) for d in datasets}


def _agent(layout: DataLayout, args) -> ClaudeCodeAgent:
    code = None
    if getattr(args, "agent_version", None):
        from aiops.agent.versions import checkout

        code = checkout(args.agent_version, layout.root / "agent-versions")
    prompt = getattr(args, "prompt", None)
    return ClaudeCodeAgent(
        layout, model=args.model, effort=args.effort, without=args.without or (),
        prompt_template=Path(prompt).read_text() if prompt else None, code=code,
        max_tool_calls=getattr(args, "max_tool_calls", None) or 20,
        timeout_s=getattr(args, "timeout", None) or 900.0,
        runbook_ranking=getattr(args, "runbook_ranking", None) or "bm25")


def _run(args, layout: DataLayout, runs_dir: Path) -> int:
    return run_selection(args, layout, runs_dir)[0]


def run_selection(args, layout: DataLayout, runs_dir: Path) -> tuple[int, str | None]:
    """``aiops-eval run``: returns the exit status, and why the run stopped early (the
    usage-limit message, say) or None when it ran to the end."""
    if args.method != "agent":
        given = [f"--{k.replace('_', '-')}" for k in AGENT_ONLY if getattr(args, k, None)
                 and k not in SHARED_OPTIONS.get(args.method, ())]
        if given:
            raise ValueError(f"{', '.join(given)} applies to the agent only")
    cases = _selected(args, layout, _datasets(args.dataset, layout))
    total = sum(len(ids) for ids in cases.values())
    method = METHODS[args.method](layout, args)
    run_dir = runs_dir / (args.name or method.name)
    if hasattr(method, "transcript_dir"):
        method.transcript_dir = run_dir / "transcripts"
    print(f"{method.name} on {total} cases ({args.split} split) -> {run_dir}", flush=True)
    ran = []
    every = max(1, total // 10)

    def progress(case_id: str, error: str | None) -> None:
        ran.append(case_id)
        if error:
            print(f"  {case_id}: {error}", file=sys.stderr, flush=True)
        elif len(ran) % every == 0:
            print(f"  {len(ran)} cases done, {time.perf_counter() - started:.0f} s", flush=True)

    started = time.perf_counter()
    stopped = None
    wanted = {case_id for ids in cases.values() for case_id in ids}
    try:
        predictions = run_method(method, cases, layout, run_dir, fresh=args.fresh, jobs=args.jobs,
                                 progress=progress)
        for attempt in range(getattr(args, "retries", 0) or 0):
            failed = predictions[predictions["case_id"].isin(wanted) & predictions["error"].notna()]
            if failed.empty:
                break
            print(f"retry {attempt + 1}: running the {len(failed)} failed cases again", flush=True)
            predictions = run_method(method, cases, layout, run_dir, jobs=args.jobs,
                                     progress=progress)
    except StopRun as stop:
        stopped = stop
        has_any = (run_dir / PREDICTIONS_FILE).is_file()
        predictions = load_predictions(run_dir) if has_any else pd.DataFrame(columns=["case_id"])
    print(f"ran {len(ran)} cases in {time.perf_counter() - started:.1f} s"
          + (f" ({total - len(ran)} done earlier)" if total > len(ran) and not stopped else ""))
    if stopped is not None:
        print(f"run stopped: {stopped}\nFinished cases are kept; run the same command again "
              "later to continue.", file=sys.stderr)
    status = _report(predictions[predictions["case_id"].isin(wanted)], layout, run_dir, args,
                     cases)
    return (STOPPED, str(stopped)) if stopped is not None else (status, None)


def _batch(args, layout: DataLayout, runs_dir: Path) -> int:
    from aiops.evaluation.batch import load_plan, run_args, run_batch, write_summary

    plan = load_plan(args.plan)
    plan.ingest = plan.ingest or args.ingest
    specs = [run_args(run) for run in plan.runs]
    names = [_run_name(spec, layout) for spec in specs]
    if args.dry_run:
        return _batch_preview(specs, names, layout, runs_dir)
    started = datetime.now(timezone.utc)
    status, outcomes = run_batch(
        plan, lambda spec: run_selection(spec, layout, runs_dir),
        failed=lambda spec: _batch_row(spec, layout, runs_dir)["errors"],
        after_run=_ingester(layout, runs_dir) if plan.ingest else None)
    rows = [_batch_row(spec, layout, runs_dir) for spec in specs]
    print()
    print(_table(pd.DataFrame(rows), ["run"], BATCH_COLUMNS))
    summary = write_summary(runs_dir, plan, outcomes, rows, started, status)
    print(f"batch summary -> {summary}")
    return status


BATCH_COLUMNS = ["selected", "done", "errors", "not run", "AC@1", FAULT_ACC, JOINT_ACC,
                 "$/case"]


def _run_name(spec, layout: DataLayout) -> str:
    return spec.name or METHODS[spec.method](layout, spec).name


def _batch_row(spec, layout: DataLayout, runs_dir: Path) -> dict:
    """One run of a batch: its selected cases, how many it has predicted, how many failed,
    and its scores on them (means over datasets)."""
    name = _run_name(spec, layout)
    chosen = _selected(spec, layout, _datasets(spec.dataset, layout))
    wanted = {c for ids in chosen.values() for c in ids}
    row = {"run": name, "selected": len(wanted), "done": 0, "errors": 0, "not run": len(wanted),
           "AC@1": math.nan, FAULT_ACC: math.nan, JOINT_ACC: math.nan, "$/case": math.nan}
    if not (runs_dir / name / PREDICTIONS_FILE).is_file():
        return row
    predictions = load_predictions(runs_dir / name)
    predictions = predictions[predictions["case_id"].isin(wanted)]
    if predictions.empty:
        return row
    cases = score_cases(add_missing(predictions, chosen), layout)  # not run: a miss
    mean = macro_mean(summarize(cases))
    costs = case_costs(predictions)
    row.update(done=int((cases["status"] == "ok").sum()),
               errors=int((cases["status"] == "failed").sum()),
               **{"not run": int((cases["status"] == NOT_RUN).sum()), "AC@1": mean["AC@1"],
                  FAULT_ACC: mean[FAULT_ACC], JOINT_ACC: mean[JOINT_ACC],
                  "$/case": float(costs["cost_usd"].mean())})
    return row


def _batch_preview(specs, names: list[str], layout: DataLayout, runs_dir: Path) -> int:
    """What a batch would run: per run, the cases still to do and what they may cost at
    the API prices of earlier runs of the same model and effort."""
    rows, total = [], 0.0
    for spec, name in zip(specs, names):
        row = _batch_row(spec, layout, runs_dir)
        todo = row["selected"] - row["done"]
        per_case = _cost_per_case(spec, runs_dir) if spec.method in LLM_METHODS else 0.0
        estimate = todo * per_case if per_case == per_case else math.nan
        total += 0.0 if estimate != estimate else estimate
        rows.append({"run": name, "method": spec.method,
                     "model": spec.model.removeprefix("claude-") if spec.method in LLM_METHODS
                     else "",
                     "selected": row["selected"], "done": row["done"], "to run": todo,
                     "$ estimate": estimate})
    print(_table(pd.DataFrame(rows), ["run", "method", "model"],
                 ["selected", "done", "to run", "$ estimate"]))
    print(f"about ${total:.2f} at API prices (Claude Code's estimates of earlier runs of the same "
          "model and effort); nothing was run")
    return 0


LLM_METHODS = ("agent", "pipeline")


def _cost_per_case(spec, runs_dir: Path) -> float:
    """The mean cost per case of earlier runs of the same method, model and effort, NaN if
    none."""
    costs = []
    for meta_path in runs_dir.glob(f"*/{RUN_FILE}"):
        params = json.loads(meta_path.read_text()).get("params", {})
        if (params.get("model") == spec.model and params.get("effort") == spec.effort
                and ("pipeline" in params) == (spec.method == "pipeline")):
            predictions = load_predictions(meta_path.parent)
            costs += [c for c in case_costs(predictions)["cost_usd"] if c == c]
    return sum(costs) / len(costs) if costs else math.nan


def _ingester(layout: DataLayout, runs_dir: Path):
    """After each run: load it into the dashboard database (a warning if that fails)."""
    def ingest(spec) -> None:
        try:
            from aiops.dashboard.db import connect
            from aiops.dashboard.ingest import ingest_run

            with connect() as conn:
                ingest_run(conn, layout, runs_dir / _run_name(spec, layout))
        except Exception as error:  # the run is kept; `aiops-dashboard ingest` loads it later
            print(f"warning: not loaded into the dashboard database: {error}", file=sys.stderr)
    return ingest


JUDGE_COLUMNS = {"selected": "selected", "judged": "judged",
                 "right_for_right_reasons": "right, sound", "right_for_weak_reasons": "right, weak",
                 "right_for_wrong_reasons": "right, wrong reasons", "wrong_answer": "wrong",
                 "claims supported": "claims ok", "hallucinated": "hallucinated",
                 "insufficient": "insufficient", "relies on prior": "prior",
                 "verdict agrees": "agrees", "$/judgment": "$/judgment"}


def _judge(args, layout: DataLayout, runs_dir: Path) -> int:
    """Judge the selected answers of each run, then print what the judge found."""
    from aiops.evaluation.judge import (ANNOTATIONS_DIR, JUDGMENTS_DIR, SAMPLE_FILE, Judge,
                                        agreement_by_run, agreement_intervals, annotation_sample,
                                        cohen_kappa, human_agreement, load_annotations,
                                        load_judgments, summarize_judgments)

    judge_name = (f"judge-{args.judge_model.removeprefix('claude-')}"
                  + (f"-{args.judge_effort}" if args.judge_effort else ""))
    if args.sample:
        chosen = {}
        for name in args.runs:
            j = load_judgments(runs_dir / name, judge_name)
            wanted = {c for ids in _selected(args, layout, _run_datasets(
                args.dataset, [load_predictions(runs_dir / name)])).values() for c in ids}
            chosen[name] = j[j["case_id"].isin(wanted)]
        sample = annotation_sample(chosen, args.sample)
        out = runs_dir / ANNOTATIONS_DIR / SAMPLE_FILE
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"judge": judge_name,
                                   "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                   "cases": sample}, indent=2) + "\n")
        print(f"{len(sample)} answers to annotate -> {out}\nAnnotate them in the dashboard "
              "(Annotate page), then: aiops-eval judge ... --human <your name>")
        return 0
    if args.human:
        path = runs_dir / ANNOTATIONS_DIR / f"{args.human}.jsonl"
        human = load_annotations(path)
        judged = pd.concat([load_judgments(runs_dir / name, judge_name).assign(run=name)
                            for name in args.runs], ignore_index=True)
        result = human_agreement(judged[judged["error"].isna()], human)
        if not result["answers"]:
            print(f"no answer both judged by {judge_name} and annotated in {path}")
            return 1
        sample_path = runs_dir / ANNOTATIONS_DIR / SAMPLE_FILE
        if sample_path.is_file():
            sample = json.loads(sample_path.read_text())["cases"]
            done = set(zip(human["run"], human["case_id"]))
            missing = sum((c["run"], c["case_id"]) not in done for c in sample)
            if missing:
                print(f"note: {missing} of the sample's {len(sample)} answers are not annotated yet")
        pairs = result["pairs"]
        intervals = agreement_intervals(pairs)
        print(f"{judge_name} against {args.human}, {result['answers']} answers "
              "(95% intervals, resampling the answers):")
        for key in ("verdict", "sound", "evidence"):
            line = (f"  {key}: same in {result[key + ' agreement']:.0%}, "
                    f"Cohen's kappa {result[key + ' kappa']:.2f}")
            if key + " kappa" in intervals:
                (alo, ahi), (klo, khi) = intervals[key + " agreement"], intervals[key + " kappa"]
                line += f" (agreement [{alo:.0%}, {ahi:.0%}], kappa [{klo:.2f}, {khi:.2f}])"
            print(line)
        print(f"  hallucinations: the judge caught {result['hallucination recall']:.0%} of those "
              f"the annotator found; {result['hallucination precision']:.0%} of the judge's were "
              "confirmed")
        print(pd.crosstab(pairs["verdict_judge"].rename("judge"),
                          pairs["verdict_human"].rename(args.human)).to_string())
        print("\nper run: the share each called right for the right reasons")
        print(agreement_by_run(pairs).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        differ = pairs[pairs["verdict_judge"] != pairs["verdict_human"]]
        if len(differ):
            from aiops.data.dataset import public_case_id

            print(f"\nwhere the verdicts differ ({len(differ)}):")
            for row in differ.sort_values(["run", "case_id"]).to_dict("records"):
                print(f"- {public_case_id(row['case_id'])} ({row['run']}): judge "
                      f"{row['verdict_judge']}, {args.human} {row['verdict_human']}")
                if isinstance(row.get("notes"), str) and row["notes"].strip():
                    print(f"    {args.human}: {row['notes'].strip()}")
                if isinstance(row.get("rationale"), str):
                    print(f"    judge: {row['rationale']}")
        return 0
    if args.agreement:
        for name in args.runs:
            a, b = (load_judgments(runs_dir / name, j) for j in args.agreement)
            both = a[a["error"].isna()].merge(b[b["error"].isna()], on="case_id",
                                               suffixes=("_a", "_b"))
            if both.empty:
                print(f"{name}: no case judged by both")
                continue
            same = float((both["verdict_a"] == both["verdict_b"]).mean())
            kappa = cohen_kappa(both["verdict_a"], both["verdict_b"])
            print(f"{name}: {len(both)} cases judged by both; same verdict in {same:.0%}, "
                  f"Cohen's kappa {kappa:.2f}")
            print(pd.crosstab(both["verdict_a"].rename(args.agreement[0]),
                              both["verdict_b"].rename(args.agreement[1])).to_string())
        return 0
    rows, status = [], 0
    for name in args.runs:
        run_dir = runs_dir / name
        judge = Judge(layout, run_dir, model=args.judge_model, effort=args.judge_effort,
                      perturb=args.perturb)
        chosen = _selected(args, layout, _run_datasets(args.dataset, [load_predictions(run_dir)]))
        selected = sum(len(ids) for ids in chosen.values())
        todo = {d: judge.judgeable(ids) for d, ids in chosen.items()}
        out_dir = run_dir / JUDGMENTS_DIR / judge.name
        total = sum(len(ids) for ids in todo.values())
        print(f"{judge.name} on {total} answers of {name} ({selected} selected) -> {out_dir}",
              flush=True)
        failed = []
        try:
            run_method(judge, todo, layout, out_dir, jobs=args.jobs,
                       progress=lambda case_id, error: failed.append(case_id) if error else None)
        except StopRun as stop:
            print(f"judging stopped: {stop}\nFinished judgments are kept; run the same command "
                  "again later to continue.", file=sys.stderr)
            status = STOPPED
        if failed:
            print(f"  {len(failed)} judgments failed; run again to retry them", file=sys.stderr)
        wanted = {c for ids in chosen.values() for c in ids}
        if (out_dir / PREDICTIONS_FILE).is_file():
            judgments = load_judgments(run_dir, judge.name)
            judgments = judgments[judgments["case_id"].isin(wanted)]
        else:
            judgments = pd.DataFrame(columns=["case_id", "error", "verdict", "answer_right",
                                              "relies_on_prior", "claims", "unsupported",
                                              "contradicted", "not_found", "cost_usd"])
        rows.append({"run": name, **summarize_judgments(judgments, selected)})
        if status == STOPPED:
            break
    print()
    print("shares of the selected cases; claims ok: the share of the evidence's claims the "
          "judge found in the tool outputs; agrees: the judge's right/wrong against the scores")
    frame = pd.DataFrame(rows).rename(columns=JUDGE_COLUMNS)
    print(_table(frame, ["run"], list(JUDGE_COLUMNS.values())))
    return status


REPORT_COLUMNS = ["selected", "reported", "low confidence", "claims contradicted",
                  "claims not found", "graded", "fits", "partly", "misses", "specific", "risky",
                  "verification concrete", "actionability"]


def _reports(args, layout: DataLayout, runs_dir: Path) -> int:
    """Write (and grade) the incident reports of each run's selected answers."""
    from aiops.agent.report import REPORTS_DIR, Reporter, load_reports, markdown
    from aiops.data.dataset import public_case_id
    from aiops.evaluation.report_judge import ReportGrader, load_grades, summarize_grades

    reporter_name = (f"report-{args.reporter_model.removeprefix('claude-')}-{args.reporter_effort}"
                     + ("-no-runbook" if args.no_runbook else ""))
    if args.show:
        for name in args.runs:
            reports = load_reports(runs_dir / name, reporter_name)
            found = {public_case_id(c): (c, r) for c, r in reports.items()}
            found |= {c: (c, r) for c, r in reports.items()}  # by full or public id
            if args.show not in found:
                print(f"{name}: no {reporter_name} report of {args.show}")
                continue
            case_id, report = found[args.show]
            print(markdown(report, public_case_id(case_id)))
        return 0
    rows, status = [], 0
    for name in args.runs:
        run_dir = runs_dir / name
        reporter = Reporter(layout, run_dir, model=args.reporter_model,
                            effort=args.reporter_effort, runbook=not args.no_runbook)
        chosen = _selected(args, layout, _run_datasets(args.dataset, [load_predictions(run_dir)]))
        wanted = [c for ids in chosen.values() for c in ids]
        todo = {d: reporter.reportable(ids) for d, ids in chosen.items()}
        print(f"{reporter.name} on {sum(map(len, todo.values()))} answers of {name}", flush=True)
        try:
            run_method(reporter, todo, layout, run_dir / REPORTS_DIR / reporter.name,
                       jobs=args.jobs)
            if args.grade:
                grader = ReportGrader(layout, run_dir, reporter.name)
                run_method(grader, {d: grader.gradable(ids) for d, ids in chosen.items()},
                           layout, grader.out_dir, jobs=args.jobs)
        except StopRun as stop:
            print(f"stopped: {stop}\nFinished reports are kept; run the same command again "
                  "later to continue.", file=sys.stderr)
            status = STOPPED
        reports = {c: r for c, r in load_reports(run_dir, reporter.name).items() if c in set(wanted)}
        claims = [e["check"] for r in reports.values() for e in r["evidence"]]
        row = {"run": name, "selected": len(wanted), "reported": len(reports),
               "low confidence": (sum(r["root_cause"]["confidence"] == "low"
                                      for r in reports.values()) / len(reports)) if reports
               else math.nan,
               "claims contradicted": claims.count("contradicted") / len(claims) if claims
               else math.nan,
               "claims not found": claims.count("not_found") / len(claims) if claims else math.nan}
        grades = load_grades(run_dir, reporter.name, "grader-sonnet-5-5-medium")
        row.update(summarize_grades(grades[grades["case_id"].isin(set(wanted))]))
        rows.append(row)
        if status == STOPPED:
            break
    print(f"\n{reporter_name}: shares of the reports; claims are the reporter's checks of the "
          "investigator's evidence; fits ... actionability are the grader's (ground truth)")
    print(_table(pd.DataFrame(rows), ["run"], REPORT_COLUMNS))
    return status


def _runbooks(args, layout: DataLayout, runs_dir: Path) -> int:
    """Each run's search_runbooks queries, ranked again by bm25, vector and hybrid."""
    from aiops.evaluation.retrieval import is_lookup, replay, run_queries, summarize_replay

    for name in args.runs:
        run_dir = runs_dir / name
        chosen = _selected(args, layout, _run_datasets(args.dataset, [load_predictions(run_dir)]))
        queries = run_queries(run_dir, [c for ids in chosen.values() for c in ids])
        lookups = int(is_lookup(queries["query"]).sum())
        print(f"{name}: {len(queries)} searches in {queries['case_id'].nunique()} cases; "
              f"{lookups} of them name a runbook id and are left out")
        replayed = replay(queries, layout)
        if replayed.empty:
            continue
        print(_table(summarize_replay(replayed), ["ranking"],
                     ["queries", "cases", "hit@1", "hit@3", "MRR"]))
        if args.by_fault:
            hits = (replayed.assign(hit=replayed["rank"] == 1)
                    .pivot_table(index="ranking", columns="fault_type", values="hit",
                                 aggfunc="mean").reset_index())
            faults = [c for c in hits.columns if c != "ranking"]
            print("hit@1 per fault type")
            print(_table(hits, ["ranking"], faults))
        print()
    return 0


def _score(args, layout: DataLayout, runs_dir: Path) -> int:
    run_dir = runs_dir / args.run
    predictions = load_predictions(run_dir)
    chosen = _selected(args, layout, _run_datasets(args.dataset, [predictions]))
    wanted = {case_id for ids in chosen.values() for case_id in ids}
    return _report(predictions[predictions["case_id"].isin(wanted)], layout, run_dir, args,
                   chosen)


def _compare(args, layout: DataLayout, runs_dir: Path) -> int:
    """Score several runs on the selected cases that every one of them has predicted. A run
    given as ``A,B,C`` is one configuration run three times: each is scored, and the repeats
    table shows the mean and range of each score over them."""
    groups = {spec: spec.split(",") for spec in dict.fromkeys(args.runs)}
    runs = {name: load_run(runs_dir, name) for parts in groups.values() for name in parts}
    chosen = _selected(args, layout, _run_datasets(args.dataset, list(runs.values())))
    wanted = {case_id for ids in chosen.values() for case_id in ids}
    common = wanted.intersection(*(set(p["case_id"]) for p in runs.values()))
    if not common:
        print("no selected case is in every run")
        return 1
    picked = [f"{args.split} split"] + [f"at most {n} {what}" for n, what in (
        (args.per_group, "per root cause and fault"), (args.per_fault, "per fault"),
        (args.limit, "per dataset")) if n]
    print(f"{len(common)} cases ({', '.join(picked)})"
          + (f", the {len(common)} of {len(wanted)} selected that every run has"
             if len(common) < len(wanted) else ""))
    print("scores are means over datasets; calls and refused calls are per case\n")
    scored = {}
    for name, predictions in runs.items():
        predictions = predictions[predictions["case_id"].isin(common)]
        scored[name] = score_cases(predictions, layout).merge(case_costs(predictions),
                                                              on="case_id", how="left")
    result = compare(scored)
    summary = pd.DataFrame(result["summary"]).rename(columns=COMPARE_NAMES)
    print(_table(summary, ["run"], COMPARE_COLUMNS))
    repeated = {spec: parts for spec, parts in groups.items() if len(parts) > 1}
    if repeated:
        print("\nacross repeats: mean [lowest, highest] of each run's score")
        rows = summary.set_index("run")
        table = pd.DataFrame([{"run": parts[0], "runs": len(parts), **{
            m: _spread(rows.loc[parts, m]) for m in SCORE_COLUMNS + ["s/case", "$/case"]}}
            for parts in repeated.values()])
        print(_table(table, ["run", "runs"] + SCORE_COLUMNS + ["s/case", "$/case"], []))
    if args.distractors:
        _print_distraction(runs, scored, layout, common)
    if args.ci:
        _print_ci(bootstrap(scored))
    if args.per_dataset:
        for metric, rows in result["per_dataset"].items():
            print(f"\n{metric} per dataset")
            print(_table(pd.DataFrame(rows), ["run"], result["datasets"] + ["mean"]))
    if args.by_fault:
        labels = {f: f"{f} ({n})" for f, n in result["fault_cases"].items()}
        for metric, rows in result["by_fault"].items():
            print(f"\n{metric} per fault type (cases), all datasets pooled")
            print(_table(pd.DataFrame(rows).rename(columns=labels), ["run"], list(labels.values())))
    return 0


def _print_distraction(runs: dict, scored: dict, layout: DataLayout, common: set) -> None:
    from aiops.data.distractors import load_distractors
    from aiops.evaluation.distraction import distraction, summarize_distraction

    planted = load_distractors(layout)
    rows, kinds = [], {}
    for name, predictions in runs.items():
        cases = distraction(predictions[predictions["case_id"].isin(common)], planted)
        if cases.empty:
            continue
        summary = summarize_distraction(cases, scored[name])
        rows.append({"run": name, "cases": summary["cases"], "fooled": summary["fooled"],
                     "distractor top 3": summary["distractor top 3"],
                     "mentioned": summary["mentioned"]})
        kinds[name] = summary["by_kind"]
    if not rows:
        print("\nno selected case has a distractor")
        return
    print("\ndistractors: shares of the cases; fooled = the distractor's service ranked first")
    print(_table(pd.DataFrame(rows), ["run"], ["cases", "fooled", "distractor top 3",
                                               "mentioned"]))
    names = sorted({k for by in kinds.values() for k in by})
    print("\nper kind of distractor: AC@1 / fooled (cases)")
    table = pd.DataFrame([{"run": run, **{
        f"{k} ({by[k]['cases']})": f"{by[k]['AC@1']:.2f} / {by[k]['fooled']:.2f}" if k in by
        else "-" for k in names}} for run, by in kinds.items()])
    print(_table(table, ["run"] + [c for c in table.columns if c != "run"], []))


def _spread(values: pd.Series) -> str:
    values = values.astype(float)
    if values.isna().all():
        return "-"
    return f"{values.mean():.2f} [{values.min():.2f}, {values.max():.2f}]"


def load_run(runs_dir: Path, name: str) -> pd.DataFrame:
    """A run's predictions; ``A+B`` joins runs, a later run's cases replacing an earlier's
    (``agent-opus-5-5-medium-v3+agent-opus-5-5-medium-v4``: v4's RE3 cases over v3's)."""
    parts = [load_predictions(runs_dir / part) for part in name.split("+")]
    joined = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    return joined.drop_duplicates("case_id", keep="last").reset_index(drop=True)


def _print_ci(rows: list[dict]) -> None:
    """The bootstrap table: score [interval], then the difference from the first run."""
    def cell(row: dict, key: str) -> str:
        value = row.get(key, math.nan)
        if value != value:
            return "-"
        return f"{value:+.2f} [{row[key + ' lo']:+.2f}, {row[key + ' hi']:+.2f}]" \
            if key.endswith("diff") else f"{value:.2f} [{row[key + ' lo']:.2f}, {row[key + ' hi']:.2f}]"

    print("\n95% bootstrap intervals (cases resampled within each dataset; 2000 samples)")
    frame = pd.DataFrame([{"run": r["run"], **{m: cell(r, m) for m in CI_METRICS}} for r in rows])
    print(_table(frame, ["run"] + list(CI_METRICS), []))
    if len(rows) > 1:
        print(f"\ndifference from {rows[0]['run']}, paired (same resampled cases)")
        frame = pd.DataFrame([{"run": r["run"], **{m: cell(r, f"{m} diff") for m in CI_METRICS}}
                              for r in rows[1:]])
        print(_table(frame, ["run"] + list(CI_METRICS), []))


def _report(predictions: pd.DataFrame, layout: DataLayout, run_dir: Path, args,
            selected: dict[str, list[str]]) -> int:
    """Print the scores of the selected cases (dataset -> ids), ``predictions`` being the
    run's predictions of them: a selected case without one counts as a miss (not run).
    The files in the run directory always cover every case the run has predicted."""
    if predictions.empty:
        print("no predictions to score")
        return 1
    write_scores(run_dir, score_cases(load_predictions(run_dir), layout))
    cases = score_cases(add_missing(predictions, selected), layout)
    summary = summarize(cases)
    print(_table(summary, ["dataset"], SUMMARY_COLUMNS, footer=macro_mean(summary)))
    if args.by_fault:
        print()
        print(_table(summarize(cases, by=("dataset", "fault")), ["dataset", "fault"], FAULT_COLUMNS))
    for group in getattr(args, "by", None) or []:
        keys = list(GROUPS[group])
        print(f"\nper {group}, all datasets pooled")
        print(_table(summarize(cases, by=keys), keys, FAULT_COLUMNS))
    failed = int((cases["status"] == "failed").sum())
    not_run = int((cases["status"] == NOT_RUN).sum())
    if failed or not_run:
        print(f"{failed} cases failed and {not_run} were not run; they count as misses. "
              "Run again to retry them.")
    print(f"scores -> {run_dir / SCORES_FILE}")
    return 0


def _datasets(names: list[str] | None, layout: DataLayout) -> list[str]:
    if names:
        return [normalize_dataset(name) for name in names]
    built = [d for d in DATASETS if (layout.blind / d / MANIFEST_FILE).is_file()]
    if not built:
        raise FileNotFoundError(f"no blind view under {layout.blind}; run `aiops-data build` first")
    return built


def _run_datasets(names: list[str] | None, runs: list[pd.DataFrame]) -> list[str]:
    """The datasets asked for, or by default every dataset that one of the runs has."""
    if names:
        return [normalize_dataset(name) for name in names]
    return [d for d in DATASETS if any((run["dataset"] == d).any() for run in runs)]


def _table(frame: pd.DataFrame, keys: list[str], columns: list[str],
           footer: dict | None = None) -> str:
    header = keys + columns
    rows = [[str(row[k]) for k in keys] + [_fmt(row[c]) for c in columns]
            for row in frame.to_dict("records")]
    if footer is not None:
        rows.append(["mean"] + [""] * (len(keys) - 1) + [_fmt(footer[c]) for c in columns])
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(header)]

    def line(cells: list[str]) -> str:
        return "  ".join(c.ljust(w) if i < len(keys) else c.rjust(w)
                         for i, (c, w) in enumerate(zip(cells, widths))).rstrip()

    return "\n".join([line(header)] + [line(row) for row in rows])


def _fmt(value) -> str:
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return str(value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.2f}"


if __name__ == "__main__":
    sys.exit(main())
