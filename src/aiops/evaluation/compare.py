"""Several runs' scores side by side, on the same cases: ``aiops-eval compare`` and the dashboard.

Each run is given as scored cases: the rows of
:func:`~aiops.evaluation.scoring.score_cases`, plus the cost of each case
(:data:`COST_COLUMNS`, see :func:`case_costs`). Every run must cover the same
cases, so that its scores compare.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from aiops.data.catalog import DATASETS
from aiops.evaluation.scoring import FAULT_ACC, FAULT_TYPES, JOINT_ACC, macro_mean, summarize

# means over datasets
SCORE_COLUMNS = ["AC@1", "Avg@5", "MRR", "fine Avg@5", FAULT_ACC, JOINT_ACC]
COST_COLUMNS = ["seconds", "tool_calls", "refused_calls", "cost_usd"]  # per case
DATASET_METRICS = ("AC@1", "fine Avg@5", FAULT_ACC)
FAULT_METRICS = ("AC@1", FAULT_ACC)
FAULT_ORDER = [*FAULT_TYPES.values(), "code"]


def case_costs(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per case of a run's predictions: seconds, tool calls, refused calls and cost (USD,
    Claude Code's estimate); NaN where the method records none (the baselines)."""
    info = predictions["info"].map(lambda i: i if isinstance(i, dict) else {})

    def refused(i: dict) -> float:
        return float(len(i["unknown_tool_calls"])) if "unknown_tool_calls" in i else np.nan

    return pd.DataFrame({
        "case_id": predictions["case_id"].to_numpy(),
        "seconds": predictions["seconds"].astype(float).to_numpy(),
        "tool_calls": info.map(lambda i: i.get("tool_calls", np.nan)).astype(float).to_numpy(),
        "refused_calls": info.map(refused).astype(float).to_numpy(),
        "cost_usd": info.map(lambda i: np.nan if i.get("cost_usd") is None else i["cost_usd"])
        .astype(float).to_numpy(),
    })


def compare(runs: Mapping[str, pd.DataFrame]) -> dict:
    """Scores and costs of each run, per dataset and per fault type.

    Returns ``summary`` (a row per run: the means over datasets of
    :data:`SCORE_COLUMNS`, the mean cost per case and the failed cases),
    ``per_dataset`` (per metric of :data:`DATASET_METRICS`, a row per run) and
    ``by_fault`` (per metric of :data:`FAULT_METRICS`, a row per run, all datasets
    pooled, with ``fault_cases``, the number of cases of each fault type). Missing
    values are NaN.
    """
    summary, per_dataset = [], {m: [] for m in DATASET_METRICS}
    by_fault = {m: [] for m in FAULT_METRICS}
    first = next(iter(runs.values()))
    counts = first["fault_type"].value_counts()
    faults = [f for f in FAULT_ORDER if f in counts]
    datasets = [d for d in DATASETS if (first["dataset"] == d).any()]
    for name, cases in runs.items():
        datasets_summary = summarize(cases)
        mean = macro_mean(datasets_summary)
        summary.append({
            "run": name, "cases": len(cases), **{m: mean[m] for m in SCORE_COLUMNS},
            **{c: float(cases[c].mean()) for c in COST_COLUMNS},
            "errors": int(cases["error"].notna().sum())})
        values = datasets_summary.set_index("dataset")
        for metric in DATASET_METRICS:
            per_dataset[metric].append({"run": name, **{d: values.at[d, metric] for d in datasets},
                                        "mean": mean[metric]})
        names_faults = cases["predicted_fault"].notna().any()
        for metric in FAULT_METRICS:
            if metric == FAULT_ACC and not names_faults:  # a method that names no fault types
                by_fault[metric].append({"run": name, **{f: np.nan for f in faults}})
                continue
            right = (cases["rank"] == 1 if metric == "AC@1"
                     else cases["predicted_fault"] == cases["fault_type"])
            share = right.groupby(cases["fault_type"]).mean()
            by_fault[metric].append({"run": name, **{f: float(share[f]) for f in faults}})
    return {"summary": summary, "datasets": datasets, "per_dataset": per_dataset,
            "faults": faults, "fault_cases": {f: int(counts[f]) for f in faults},
            "by_fault": by_fault}
