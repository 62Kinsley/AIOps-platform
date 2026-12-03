"""Score RCA predictions against the ground truth, the way RCAEval does.

This is the evaluator side of :mod:`aiops.evaluation` and the only part of it
that reads labels; methods run through :mod:`aiops.evaluation.runner`, which
never does.

Metrics, as in RCAEval (``RCAEval/benchmark/evaluation.py``):

- AC@k: the share of cases whose root cause is among the method's top k;
- Avg@5: the mean of AC@1 ... AC@5;
- MRR (not in RCAEval): the mean of 1 / the root cause's rank, 0 when it isn't ranked.

Service level: a ranked name counts as the service before its first underscore,
with ``-db`` removed (``carts-db`` counts as ``carts``), and only a service's
first appearance counts (RCAEval ``scoring.py``: ``to_service``, ``service_ranks``).

Metric level ("fine"): the answer is the root-cause service plus the indicator of
its fault (cpu, mem, socket, diskio, or latency for delay and loss; latency for
RE1 disk faults). ``latency-90`` counts as ``latency`` and ``latency-50`` is not
scored, as RCAEval's preprocessing does. Code-level faults (RE3 f1-f5) have no
indicator: RCAEval scores them 0 at the metric level, here they are left out of it.

The chance reference ``random AC@1`` is what a uniformly random ranking of the
candidate services scores: 1 / the number of candidates, on average.

Fault type (not an RCAEval metric): a method may name the fault type it
suspects as ``info["fault"]``, one of :data:`FAULT_TYPES`' values or ``unknown``.
``fault acc`` is the share of cases where that is the injected fault's type; a
case without one (a failed case) is a miss. ``joint acc`` is the share of cases
where both are right: the root cause ranked first and the fault type named. Both
are blank for a method that names no fault types.

Failed cases are never left out. A case whose method raised has an ``error``.
A selected case the run has not predicted (one that never ran) is added by
:func:`add_missing`, with the error ``not run``. Both count as misses everywhere,
and summaries count them (``failed``, ``not run``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindDataset
from aiops.data.ground_truth import load_labels

TOP_K = (1, 3, 5)
AVG_K = 5
SPLITS = ("all", "dev", "test")
SCORES_FILE = "scores.json"
CASES_FILE = "case_scores.csv"
FAULT_ACC = "fault acc"
JOINT_ACC = "joint acc"
NOT_RUN = "not run"  # the error of a selected case that has no prediction
# what macro_mean averages over the rows of a summary
METRICS = ["AC@1", "AC@3", "AC@5", "Avg@5", "MRR", "fine AC@1", "fine Avg@5", FAULT_ACC,
           JOINT_ACC, "random AC@1"]
# the type of each injected fault, as methods name it; RE3's code faults f1-f5 are "code"
FAULT_TYPES = {"cpu": "cpu", "mem": "memory", "disk": "disk", "delay": "delay", "loss": "loss",
               "socket": "socket"}


def fault_type(fault: str) -> str:
    """``mem`` -> ``memory``, ``f3`` -> ``code``: the type of an injected fault."""
    return "code" if fault[:1] == "f" and fault[1:].isdigit() else FAULT_TYPES[fault]


def to_service(name: str) -> str:
    """``carts-db_cpu`` -> ``carts``: RCAEval's service of a ranked name."""
    return name.split("_")[0].replace("-db", "")


def service_ranking(names: Iterable[str]) -> list[str]:
    """Services in order of first appearance."""
    return list(dict.fromkeys(to_service(name) for name in names))


def indicator_ranking(names: Iterable[str]) -> list[tuple[str, str]]:
    """``(service, indicator)`` pairs of a metric-level ranking, as RCAEval scores them."""
    ranking = []
    for name in names:
        service, _, metric = name.partition("_")
        if metric == "latency-50":
            continue
        ranking.append((service, "latency" if metric == "latency-90" else metric or "unknown"))
    return ranking


def rank_of(answer, ranking: Sequence) -> float:
    """1-based position of ``answer`` in ``ranking``; NaN when it is not there."""
    try:
        return float(list(ranking).index(answer) + 1)
    except ValueError:
        return np.nan


# --------------------------------------------------------------------------- splits

def assign_splits(labels: pd.DataFrame) -> pd.Series:
    """``dev`` or ``test`` for every case of a label table (indexed by ``case_id``).

    In each (root-cause service, fault) group the case with the smallest id goes
    to dev, the others to test. Ids are salted hashes, so the pick is random but
    stable, and dev holds each root cause and fault of the dataset once: a fifth
    of RE1 (5 repetitions), a third of RE2 (3). Tune a method on dev; report test.
    """
    ordered = labels.sort_index()
    dev = ~ordered.duplicated(["root_cause_service", "fault"])
    split = pd.Series(np.where(dev, "dev", "test"), index=ordered.index, name="split")
    return split.reindex(labels.index)


def select_cases(layout: DataLayout, dataset: str, split: str = "all",
                 limit: int | None = None, per_group: int | None = None,
                 per_fault: int | None = None) -> list[str]:
    """Case ids of one dataset's split, in id order.

    ``per_group`` keeps the first N cases of each (root-cause service, fault) group, so
    that every root cause and fault weighs the same: with 1, ``all`` gives the dev split
    and ``test`` a subset of the test split built the same way. ``per_fault`` then keeps
    the first N cases of each fault (a sample balanced by fault, such as the judge's), and
    ``limit`` the first N cases.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {', '.join(SPLITS)}")
    labels = load_labels(layout.labels, dataset)
    if split != "all":
        labels = labels[assign_splits(labels) == split]
    labels = labels.sort_index()
    if per_group:
        labels = labels[labels.groupby(["root_cause_service", "fault"]).cumcount() < per_group]
    if per_fault:
        labels = labels[labels.groupby("fault").cumcount() < per_fault]
    ids = list(labels.index)
    return ids[:limit] if limit else ids


def resolve_cases(layout: DataLayout, case_ids: Iterable[str],
                  split: str = "all") -> dict[str, list[str]]:
    """Named cases, per dataset: full ids (``RE2-OB-0078b4ee``) or public ones
    (``OB-0078b4ee``). A case outside ``split`` is an error, so that naming a case can't
    slip a test case into tuning on dev."""
    from aiops.data.catalog import DATASETS, normalize_dataset

    chosen: dict[str, list[str]] = {}
    labels_of: dict[str, pd.DataFrame] = {}
    for case_id in case_ids:
        head, _, digest = str(case_id).strip().rpartition("-")
        digest = digest.lower()
        if head.upper() in {d.split("-")[1] for d in DATASETS}:
            names = [d for d in DATASETS if d.endswith(f"-{head.upper()}")]
        else:
            try:
                names = [normalize_dataset(head)]
            except ValueError:
                raise ValueError(f"{case_id!r} is not a case id") from None
        found = []
        for name in names:
            if name not in labels_of:
                try:
                    labels_of[name] = load_labels(layout.labels, name)
                except FileNotFoundError:
                    continue  # a dataset that isn't built
            if f"{name}-{digest}" in labels_of[name].index:
                found.append(name)
        if len(found) != 1:
            raise ValueError(f"no case {case_id!r}" if not found else f"{case_id!r} is ambiguous")
        name, full = found[0], f"{found[0]}-{digest}"
        if split != "all":
            actual = assign_splits(labels_of[name])[full]
            if actual != split:
                raise ValueError(f"{case_id} is in the {actual} split, not {split}")
        chosen.setdefault(name, []).append(full)
    return chosen


# --------------------------------------------------------------------------- scoring

def add_missing(predictions: pd.DataFrame, selected: dict[str, list[str]]) -> pd.DataFrame:
    """``predictions`` of the selected cases (dataset -> ids), plus a failed record (error
    ``not run``) for each selected case they lack, so that it counts as a miss."""
    wanted = {case_id: dataset for dataset, ids in selected.items() for case_id in ids}
    predictions = predictions[predictions["case_id"].isin(wanted)]
    missing = [{"case_id": case_id, "dataset": dataset, "services": [], "indicators": [],
                "seconds": np.nan, "error": NOT_RUN, "info": {}}
               for case_id, dataset in wanted.items()
               if case_id not in set(predictions["case_id"])]
    if not missing:
        return predictions
    return pd.concat([predictions, pd.DataFrame(missing)], ignore_index=True)


def score_cases(predictions: pd.DataFrame, layout: DataLayout) -> pd.DataFrame:
    """One row per case: its truth and split, where the method ranked the truth, and the
    verdicts (``top1``, ``top3``, ``top5``, ``rr``, ``fault_right``, ``joint_right``). A
    failed or not-run case has ``status`` failed or not run and is wrong on every count."""
    rows = []
    names_faults = predictions["info"].map(
        lambda i: isinstance(i, dict) and i.get("fault") is not None).any()
    for dataset, group in predictions.groupby("dataset", sort=False):
        labels = load_labels(layout.labels, dataset)
        splits = assign_splits(labels)
        blind = BlindDataset.open(dataset, layout)
        for record in group.itertuples(index=False):
            truth = labels.loc[record.case_id]
            service = to_service(truth["root_cause_service"])
            candidates = set(service_ranking(blind[record.case_id].candidate_services))
            indicator = None if pd.isna(truth["indicator"]) else truth["indicator"]
            services = service_ranking(record.services)
            info = record.info if isinstance(record.info, dict) else {}
            rank = rank_of(service, services)
            error = None if pd.isna(record.error) else record.error
            fault_right = info.get("fault") == fault_type(truth["fault"]) if names_faults else None
            rows.append({
                "case_id": record.case_id,
                "dataset": dataset,
                "system": blind[record.case_id].system,
                "split": splits[record.case_id],
                "status": "ok" if error is None else NOT_RUN if error == NOT_RUN else "failed",
                "root_cause_service": truth["root_cause_service"],
                "fault": truth["fault"],
                "fault_type": fault_type(truth["fault"]),
                "predicted_fault": info.get("fault"),
                "indicator": indicator,
                "rank": rank,
                "rank_fine": (rank_of((truth["root_cause_service"], indicator),
                                      indicator_ranking(record.indicators))
                              if indicator else np.nan),
                "top1": rank == 1, "top3": rank <= 3, "top5": rank <= 5,
                "rr": 0.0 if np.isnan(rank) else 1 / rank,
                "fault_right": fault_right,
                "joint_right": (rank == 1 and fault_right) if names_faults else None,
                "n_candidates": len(candidates),
                "chance_ac1": 1 / len(candidates) if service in candidates else 0.0,
                "error": error,
                "predicted_top3": " > ".join(services[:3]),
            })
    return pd.DataFrame(rows)


def accuracy(ranks: pd.Series, k: int) -> float:
    """AC@k of a series of ranks (NaN rank = a miss)."""
    return float((ranks <= k).mean()) if len(ranks) else np.nan


def average_accuracy(ranks: pd.Series, k: int = AVG_K) -> float:
    """Avg@k = (AC@1 + ... + AC@k) / k."""
    return float(np.mean([accuracy(ranks, j) for j in range(1, k + 1)])) if len(ranks) else np.nan


def mean_reciprocal_rank(ranks: pd.Series) -> float:
    """MRR = mean of 1 / rank, with 0 for a root cause the method didn't rank."""
    return float((1 / ranks).fillna(0).mean()) if len(ranks) else np.nan


def summarize(cases: pd.DataFrame, by: Sequence[str] = ("dataset",)) -> pd.DataFrame:
    """AC@1/3/5, Avg@5 and MRR (service level), fine AC@1 and Avg@5 (metric level), fault
    and joint accuracy, the chance reference, and the failed and not-run cases, per group
    (``dataset``, or e.g. ``system``, ``fault_type``, ``root_cause_service``)."""
    names_faults = "predicted_fault" in cases and cases["predicted_fault"].notna().any()
    rows = []
    for key, group in cases.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        fine = group.loc[group["indicator"].notna(), "rank_fine"]
        row = dict(zip(by, key), cases=len(group))
        for k in TOP_K:
            row[f"AC@{k}"] = accuracy(group["rank"], k)
        row["Avg@5"] = average_accuracy(group["rank"])
        row["MRR"] = mean_reciprocal_rank(group["rank"])
        row["fine AC@1"] = accuracy(fine, 1)
        row["fine Avg@5"] = average_accuracy(fine)
        if names_faults:
            fault_right = group["predicted_fault"] == group["fault_type"]
            row[FAULT_ACC] = float(fault_right.mean())
            row[JOINT_ACC] = float(((group["rank"] == 1) & fault_right).mean())
        else:  # a method that names no fault types
            row[FAULT_ACC] = row[JOINT_ACC] = np.nan
        row["random AC@1"] = float(group["chance_ac1"].mean())
        row["errors"] = int(group["error"].notna().sum())  # failed and not run
        row["not run"] = int((group["error"] == NOT_RUN).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def macro_mean(summary: pd.DataFrame) -> dict:
    """Every metric averaged over the rows of a summary (datasets weigh the same)."""
    metrics = [c for c in METRICS if c in summary.columns]
    return {"cases": int(summary["cases"].sum()), **summary[metrics].mean().to_dict(),
            "errors": int(summary["errors"].sum()),
            "not run": int(summary["not run"].sum()) if "not run" in summary else 0}


def write_scores(run_dir: str | Path, cases: pd.DataFrame) -> dict:
    """Write ``scores.json`` and ``case_scores.csv`` for every scored case of a run.

    ``scores.json`` has a summary per split (all, dev, test): per dataset, the
    mean over datasets, per (dataset, fault), and pooled per system, fault type and
    root-cause service. ``case_scores.csv`` has every case's verdicts. Both files
    hold ground truth: a scored run directory is label-bearing.
    """
    run_dir = Path(run_dir)
    scores = {}
    for split in SPLITS:
        part = cases if split == "all" else cases[cases["split"] == split]
        if part.empty:
            continue
        summary = summarize(part)
        scores[split] = {
            "datasets": _records(summary),
            "mean": {k: None if pd.isna(v) else v for k, v in macro_mean(summary).items()},
            "by_fault": _records(summarize(part, by=("dataset", "fault"))),
            "by_system": _records(summarize(part, by=("system",))),
            "by_fault_type": _records(summarize(part, by=("fault_type",))),
            "by_service": _records(summarize(part, by=("system", "root_cause_service"))),
        }
    (run_dir / SCORES_FILE).write_text(json.dumps(scores, indent=2) + "\n")
    cases.to_csv(run_dir / CASES_FILE, index=False)
    return scores


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records"))  # NaN -> null
