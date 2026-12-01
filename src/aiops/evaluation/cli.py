"""``aiops-eval``: run an RCA method over the blind view and score it the way RCAEval does.

    aiops-eval run anomaly                              # every built dataset, every case
    aiops-eval run anomaly -d RE2-OB --split dev --limit 5
    aiops-eval score anomaly --split test --by-fault    # re-score a finished run
    aiops-eval compare anomaly anomaly-common --split test --per-group 1
    aiops-eval batch benchmarks/model-comparison.toml --dry-run   # a plan of runs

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
from aiops.data.catalog import DATASETS, DataLayout, normalize_dataset
from aiops.data.dataset import MANIFEST_FILE
from aiops.evaluation.baselines import AnomalyRanking
from aiops.evaluation.compare import SCORE_COLUMNS, case_costs, compare
from aiops.evaluation.runner import (PREDICTIONS_FILE, RUN_FILE, Method, StopRun,
                                     load_predictions, run_method)
from aiops.evaluation.scoring import (FAULT_ACC, SCORES_FILE, SPLITS, macro_mean,
                                      resolve_cases, score_cases, select_cases, summarize,
                                      write_scores)

METHODS: dict[str, Callable[[DataLayout, argparse.Namespace], Method]] = {
    "anomaly": lambda layout, args: AnomalyRanking(layout),
    "anomaly-common": lambda layout, args: AnomalyRanking(layout, common_metrics_only=True),
    "agent": lambda layout, args: _agent(layout, args),
}
AGENT_ONLY = ("without", "prompt", "agent_version", "timeout", "max_tool_calls")
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
STOPPED = 3  # exit status of a run that stopped early (e.g. on a usage limit)
SUMMARY_COLUMNS = ["cases", "AC@1", "AC@3", "AC@5", "Avg@5", "fine Avg@5", FAULT_ACC,
                   "random AC@1"]
FAULT_COLUMNS = ["cases", "AC@1", "AC@3", "Avg@5", "fine Avg@5", FAULT_ACC]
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
    run.add_argument("--model", default=DEFAULT_MODEL, help="agent: model (default: %(default)s)")
    run.add_argument("--effort", default="medium", choices=EFFORTS,
                     help="agent: effort level (default: %(default)s)")
    run.add_argument("--without", nargs="+", metavar="TOOL", choices=list(FULL_NAMES),
                     help="agent: tools to take away, for an ablation (default: none)")
    run.add_argument("--prompt", type=Path, metavar="FILE",
                     help="agent: another system prompt ({max_tool_calls} is filled in)")
    run.add_argument("--agent-version", metavar="COMMIT",
                     help="agent: the prompt and tools of this git commit (default: this code's)")
    run.add_argument("--max-tool-calls", type=int, metavar="N",
                     help="agent: tool calls per case, enforced (default: 20)")
    run.add_argument("--timeout", type=float, metavar="SECONDS",
                     help="agent: time limit per case (default: 900)")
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

    compare = sub.add_parser("compare", help="score runs side by side on the cases they all have")
    compare.add_argument("runs", nargs="+", metavar="RUN", help="run names, e.g. anomaly")
    _selection_args(compare)
    compare.add_argument("--per-dataset", action="store_true",
                         help="also show AC@1, fine Avg@5 and fault acc per dataset")

    args = parser.parse_args(argv)
    layout = DataLayout(args.data_dir) if args.data_dir else DataLayout.default()
    runs_dir = args.runs_dir or layout.root / "runs"
    try:
        return {"run": _run, "score": _score, "compare": _compare, "batch": _batch}[args.command](
            args, layout, runs_dir)
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-d", "--dataset", nargs="+", metavar="DATASET",
                        help="default: every built dataset (run) or every dataset of the runs")
    parser.add_argument("--split", choices=SPLITS, default="all",
                        help="dev: one case per (root cause, fault) to tune on; test: the rest")
    parser.add_argument("--per-group", type=int, metavar="N",
                        help="at most N cases per (root-cause service, fault), in id order")
    parser.add_argument("--limit", type=int, metavar="N",
                        help="at most N cases per dataset, in id order")
    parser.add_argument("--case", nargs="+", metavar="ID",
                        help="just these cases (full ids, or public ones such as OB-0078b4ee)")
    parser.add_argument("--by-fault", action="store_true", help="also show scores per fault type")


def _selected(args, layout: DataLayout, datasets: list[str]) -> dict[str, list[str]]:
    """The case ids that the selection options pick, per dataset."""
    if getattr(args, "case", None):
        if args.dataset or args.per_group or args.limit:
            raise ValueError("--case names the cases: leave out -d, --per-group and --limit")
        return resolve_cases(layout, args.case, args.split)
    return {d: select_cases(layout, d, args.split, args.limit, args.per_group) for d in datasets}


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
        timeout_s=getattr(args, "timeout", None) or 900.0)


def _run(args, layout: DataLayout, runs_dir: Path) -> int:
    return run_selection(args, layout, runs_dir)[0]


def run_selection(args, layout: DataLayout, runs_dir: Path) -> tuple[int, str | None]:
    """``aiops-eval run``: returns the exit status, and why the run stopped early (the
    usage-limit message, say) or None when it ran to the end."""
    if args.method != "agent":
        given = [f"--{k.replace('_', '-')}" for k in AGENT_ONLY if getattr(args, k, None)]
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
    status = _report(predictions[predictions["case_id"].isin(wanted)], layout, run_dir, args)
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


BATCH_COLUMNS = ["selected", "done", "errors", "AC@1", FAULT_ACC, "$/case"]


def _run_name(spec, layout: DataLayout) -> str:
    return spec.name or METHODS[spec.method](layout, spec).name


def _batch_row(spec, layout: DataLayout, runs_dir: Path) -> dict:
    """One run of a batch: its selected cases, how many it has predicted, how many failed,
    and its scores on them (means over datasets)."""
    name = _run_name(spec, layout)
    wanted = {c for ids in _selected(spec, layout, _datasets(spec.dataset, layout)).values()
              for c in ids}
    row = {"run": name, "selected": len(wanted), "done": 0, "errors": 0, "AC@1": math.nan,
           FAULT_ACC: math.nan, "$/case": math.nan}
    if not (runs_dir / name / PREDICTIONS_FILE).is_file():
        return row
    predictions = load_predictions(runs_dir / name)
    predictions = predictions[predictions["case_id"].isin(wanted)]
    if predictions.empty:
        return row
    mean = macro_mean(summarize(score_cases(predictions, layout)))
    costs = case_costs(predictions)
    row.update(done=int(predictions["error"].isna().sum()),
               errors=int(predictions["error"].notna().sum()), **{"AC@1": mean["AC@1"]},
               **{FAULT_ACC: mean[FAULT_ACC], "$/case": float(costs["cost_usd"].mean())})
    return row


def _batch_preview(specs, names: list[str], layout: DataLayout, runs_dir: Path) -> int:
    """What a batch would run: per run, the cases still to do and what they may cost at
    the API prices of earlier runs of the same model and effort."""
    rows, total = [], 0.0
    for spec, name in zip(specs, names):
        row = _batch_row(spec, layout, runs_dir)
        todo = row["selected"] - row["done"]
        per_case = _cost_per_case(spec, runs_dir) if spec.method == "agent" else 0.0
        estimate = todo * per_case if per_case == per_case else math.nan
        total += 0.0 if estimate != estimate else estimate
        rows.append({"run": name, "method": spec.method,
                     "model": spec.model.removeprefix("claude-") if spec.method == "agent" else "",
                     "selected": row["selected"], "done": row["done"], "to run": todo,
                     "$ estimate": estimate})
    print(_table(pd.DataFrame(rows), ["run", "method", "model"],
                 ["selected", "done", "to run", "$ estimate"]))
    print(f"about ${total:.2f} at API prices (Claude Code's estimates of earlier runs of the same "
          "model and effort); nothing was run")
    return 0


def _cost_per_case(spec, runs_dir: Path) -> float:
    """The mean cost per case of earlier runs of the same model and effort, NaN if none."""
    costs = []
    for meta_path in runs_dir.glob(f"*/{RUN_FILE}"):
        params = json.loads(meta_path.read_text()).get("params", {})
        if params.get("model") == spec.model and params.get("effort") == spec.effort:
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


def _score(args, layout: DataLayout, runs_dir: Path) -> int:
    run_dir = runs_dir / args.run
    predictions = load_predictions(run_dir)
    chosen = _selected(args, layout, _run_datasets(args.dataset, [predictions]))
    wanted = {case_id for ids in chosen.values() for case_id in ids}
    return _report(predictions[predictions["case_id"].isin(wanted)], layout, run_dir, args)


def _compare(args, layout: DataLayout, runs_dir: Path) -> int:
    """Score several runs on the selected cases that every one of them has predicted."""
    runs = {name: load_predictions(runs_dir / name) for name in dict.fromkeys(args.runs)}
    chosen = _selected(args, layout, _run_datasets(args.dataset, list(runs.values())))
    wanted = {case_id for ids in chosen.values() for case_id in ids}
    common = wanted.intersection(*(set(p["case_id"]) for p in runs.values()))
    if not common:
        print("no selected case is in every run")
        return 1
    picked = [f"{args.split} split"] + [f"at most {n} {what}" for n, what in (
        (args.per_group, "per root cause and fault"), (args.limit, "per dataset")) if n]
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


def _report(predictions: pd.DataFrame, layout: DataLayout, run_dir: Path, args) -> int:
    """Print the scores of ``predictions`` (the selection asked for); the files in the
    run directory always cover every case the run has predicted."""
    if predictions.empty:
        print("no predictions to score")
        return 1
    scored = score_cases(load_predictions(run_dir), layout)
    write_scores(run_dir, scored)
    cases = scored[scored["case_id"].isin(predictions["case_id"])]
    if args.split != "all":
        cases = cases[cases["split"] == args.split]
    if cases.empty:
        print(f"no predictions in the {args.split} split")
        return 1
    summary = summarize(cases)
    print(_table(summary, ["dataset"], SUMMARY_COLUMNS, footer=macro_mean(summary)))
    if args.by_fault:
        print()
        print(_table(summarize(cases, by=("dataset", "fault")), ["dataset", "fault"], FAULT_COLUMNS))
    errors = int(cases["error"].notna().sum())
    if errors:
        print(f"{errors} cases failed and count as misses; run again to retry them")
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
