"""``aiops-eval``: run an RCA method over the blind view and score it the way RCAEval does.

    aiops-eval run anomaly                              # every built dataset, every case
    aiops-eval run anomaly -d RE2-OB --split dev --limit 5
    aiops-eval score anomaly --split test --by-fault    # re-score a finished run
    aiops-eval compare anomaly anomaly-common --split test --per-group 1

A run lives in <data dir>/runs/<name>/ (name: --name, default the method):
run.json and predictions.jsonl, which are label-free, and after scoring
scores.json and case_scores.csv, which hold the ground truth.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from aiops.agent.claude_code import DEFAULT_MODEL, FULL_NAMES, ClaudeCodeAgent
from aiops.data.catalog import DATASETS, DataLayout, normalize_dataset
from aiops.data.dataset import MANIFEST_FILE
from aiops.evaluation.baselines import AnomalyRanking
from aiops.evaluation.runner import (PREDICTIONS_FILE, Method, StopRun, load_predictions,
                                     run_method)
from aiops.evaluation.scoring import (FAULT_ACC, FAULT_TYPES, SCORES_FILE, SPLITS, macro_mean,
                                      score_cases, select_cases, summarize, write_scores)

METHODS: dict[str, Callable[[DataLayout, argparse.Namespace], Method]] = {
    "anomaly": lambda layout, args: AnomalyRanking(layout),
    "anomaly-common": lambda layout, args: AnomalyRanking(layout, common_metrics_only=True),
    "agent": lambda layout, args: ClaudeCodeAgent(layout, model=args.model, effort=args.effort,
                                                  without=args.without or ()),
}
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
STOPPED = 3  # exit status of a run that stopped early (e.g. on a usage limit)
SUMMARY_COLUMNS = ["cases", "AC@1", "AC@3", "AC@5", "Avg@5", "fine Avg@5", FAULT_ACC,
                   "random AC@1"]
FAULT_COLUMNS = ["cases", "AC@1", "AC@3", "Avg@5", "fine Avg@5", FAULT_ACC]
# compare: scores (means over datasets), then cost per case and failed cases
COMPARE_COLUMNS = ["AC@1", "Avg@5", "fine Avg@5", FAULT_ACC,
                   "calls", "refused", "s/case", "$/case", "errors"]
FAULT_ORDER = [*FAULT_TYPES.values(), "code"]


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

    score = sub.add_parser("score", help="score an existing run")
    score.add_argument("run", help="run name, e.g. anomaly")
    _selection_args(score)

    compare = sub.add_parser("compare", help="score runs side by side on the cases they all have")
    compare.add_argument("runs", nargs="+", metavar="RUN", help="run names, e.g. anomaly")
    _selection_args(compare)
    compare.add_argument("--per-dataset", action="store_true",
                         help="also show AC@1, fine Avg@5 and fault acc per dataset")

    args = parser.parse_args(argv)
    layout = DataLayout(args.data_dir) if args.data_dir else DataLayout.default()
    runs_dir = args.runs_dir or layout.root / "runs"
    try:
        return {"run": _run, "score": _score, "compare": _compare}[args.command](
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
    parser.add_argument("--by-fault", action="store_true", help="also show scores per fault type")


def _selected(args, layout: DataLayout, datasets: list[str]) -> dict[str, list[str]]:
    """The case ids that the selection options pick, per dataset."""
    return {d: select_cases(layout, d, args.split, args.limit, args.per_group) for d in datasets}


def _run(args, layout: DataLayout, runs_dir: Path) -> int:
    if args.without and args.method != "agent":
        raise ValueError("--without applies to the agent only")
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
    try:
        predictions = run_method(method, cases, layout, run_dir, fresh=args.fresh, jobs=args.jobs,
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
    wanted = {case_id for ids in cases.values() for case_id in ids}
    status = _report(predictions[predictions["case_id"].isin(wanted)], layout, run_dir, args)
    return STOPPED if stopped is not None else status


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
    rows, scored = [], {}
    for name, predictions in runs.items():
        predictions = predictions[predictions["case_id"].isin(common)]
        cases = scored[name] = score_cases(predictions, layout)
        mean = macro_mean(summarize(cases))
        info = [i if isinstance(i, dict) else {} for i in predictions["info"]]
        rows.append({"run": name, **{m: mean[m] for m in COMPARE_COLUMNS[:4]},
                     "calls": _mean(i.get("tool_calls") for i in info),
                     "refused": _mean(len(i["unknown_tool_calls"]) for i in info
                                      if "unknown_tool_calls" in i),
                     "s/case": float(predictions["seconds"].mean()),
                     "$/case": _mean(i.get("cost_usd") for i in info),
                     "errors": int(predictions["error"].notna().sum())})
    print(_table(pd.DataFrame(rows), ["run"], COMPARE_COLUMNS))
    if args.per_dataset:
        for metric in ("AC@1", "fine Avg@5", FAULT_ACC):
            table = []
            for name, cases in scored.items():
                summary = summarize(cases)
                table.append({"run": name, **dict(zip(summary["dataset"], summary[metric])),
                              "mean": macro_mean(summary)[metric]})
            frame = pd.DataFrame(table)
            print(f"\n{metric} per dataset")
            print(_table(frame, ["run"], [d for d in DATASETS if d in frame] + ["mean"]))
    if args.by_fault:
        # the same cases in every run, so the same faults
        counts = next(iter(scored.values()))["fault_type"].value_counts()
        columns = {f: f"{f} ({counts[f]})" for f in FAULT_ORDER if f in counts}
        for metric in ("AC@1", FAULT_ACC):
            table = []
            for name, cases in scored.items():
                if metric == "AC@1":
                    right = cases["rank"] == 1
                elif cases["predicted_fault"].notna().any():
                    right = cases["predicted_fault"] == cases["fault_type"]
                else:  # a method that names no fault types
                    table.append({"run": name})
                    continue
                share = right.groupby(cases["fault_type"]).mean()
                table.append({"run": name, **{label: share[f] for f, label in columns.items()}})
            print(f"\n{metric} per fault type (cases), all datasets pooled")
            frame = pd.DataFrame(table, columns=["run", *columns.values()])
            print(_table(frame, ["run"], list(columns.values())))
    return 0


def _mean(values) -> float:
    """The mean of the values that are not None; NaN when there are none."""
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else math.nan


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
