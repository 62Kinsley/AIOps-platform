"""Failure analysis: where a method goes wrong, and why.

Every case of a run gets one **outcome**:

- ``no answer``: the session failed (an error, a usage limit);
- ``near miss``: the true root cause is ranked second or third;
- ``far miss``: it is ranked lower than third;
- ``not named``: it is not in the ranking at all;
- ``wrong fault type``: the root cause is right, the fault type is not;
- ``right``: the root cause is right, and the fault type too when the method names one.

and, where it applies, what lies behind it:

- for a missed root cause, how the service ranked first relates to the true one in the
  topology: a **caller** (a dependent, which shows the fault as a symptom: the classic
  mistake of a cause for its effect), a **dependency** (a service the root cause calls),
  or **unrelated**; and whether the answer's evidence names the true root cause at all;
- for a wrong fault type, the pair (true -> named), and whether the case holds the signal
  that tells the true type: the root cause's ``cpu``, ``mem``, ``diskio`` or ``socket``
  series, its ``latency-50`` and ``latency-90`` for delay and loss, logs for a code fault;
- for an agent: whether it read any logs (``read_logs``: a code fault shows in the logs),
  and whether it ran out of tool calls (``over_budget``).

This is evaluator-side code: it reads the labels, and the cases' data to see which signals
were recorded. Nothing here is visible to the agent.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path

import pandas as pd

from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindDataset
from aiops.evaluation.scoring import score_cases, to_service

OUTCOMES = ["no answer", "near miss", "far miss", "not named", "wrong fault type", "right"]
MISSES = ("near miss", "far miss", "not named")
RELATIONS = ["caller", "dependency", "unrelated"]
# the series of the root cause that tell each fault type
SIGNALS = {"cpu": ("cpu",), "memory": ("mem",), "disk": ("diskio",), "socket": ("socket",),
           "delay": ("latency-50", "latency-90"), "loss": ("latency-50", "latency-90")}
FAILURE_COLUMNS = ["case_id", "dataset", "split", "root_cause_service", "fault_type", "outcome",
                   "rank", "top1", "relation", "mentioned", "fault_named", "signal",
                   "read_logs", "over_budget", "error"]


@lru_cache(maxsize=1)
def _knowledge():
    from aiops.knowledge.service import KnowledgeBase

    return KnowledgeBase()


@lru_cache(maxsize=4096)
def relation(system: str, root_cause: str, service: str) -> str:
    """How ``service`` relates to ``root_cause`` in the system's topology (within 6 hops)."""
    try:
        near = _knowledge().service_topology(system, root_cause, depth=6)
    except Exception:  # noqa: BLE001 (a root cause the topology doesn't know)
        return "unrelated"
    target = to_service(service)
    if any(to_service(d["service"]) == target for d in near.get("dependents") or []):
        return "caller"
    if any(to_service(d["service"]) == target for d in near.get("dependencies") or []):
        return "dependency"
    return "unrelated"


def signal(case_path: Path, root_cause: str, fault: str) -> str:
    """``present`` when the case records what tells ``fault`` on ``root_cause``, else
    ``missing``; ``-`` for a fault type without such a signal."""
    if fault == "code":
        return "present" if (case_path / "logs.parquet").is_file() else "missing"
    kinds = SIGNALS.get(fault)
    if not kinds:
        return "-"
    import pyarrow.parquet as pq

    columns = pq.read_schema(case_path / "metrics.parquet").names
    own = {c.split("_", 1)[1] for c in columns
           if "_" in c and to_service(c) == to_service(root_cause)}
    return "present" if all(k in own for k in kinds) else "missing"


def _outcome(row: pd.Series, names_fault: bool) -> str:
    if row["status"] != "ok" or isinstance(row.get("error"), str):
        return "no answer"
    rank = row["rank"]
    if rank != 1:
        return "near miss" if rank in (2, 3) else "far miss" if rank == rank else "not named"
    if names_fault and row["fault_right"] is not True and row["fault_right"] != 1:
        return "wrong fault type"
    return "right"


def failure_table(predictions: pd.DataFrame, layout: DataLayout, *,
                  scored: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per case of ``predictions`` (a run's): its outcome and what lies behind it.
    ``scored`` is :func:`score_cases` of the predictions, when the caller has it."""
    if scored is None:
        scored = score_cases(predictions, layout)
    info = predictions.set_index("case_id")["info"].map(lambda i: i if isinstance(i, dict) else {})
    services = predictions.set_index("case_id")["services"]
    names_fault = bool(scored["predicted_fault"].notna().any())
    datasets: dict[str, BlindDataset] = {}
    rows = []
    for row in scored.to_dict("records"):
        series = pd.Series(row)
        case_id, outcome = row["case_id"], _outcome(series, names_fault)
        meta = info.get(case_id, {})
        ranked = services.get(case_id)
        top1 = (to_service(ranked[0]) if isinstance(ranked, (list, tuple)) and len(ranked)
                else None)
        record = {k: row.get(k) for k in ("case_id", "dataset", "split", "root_cause_service",
                                          "fault_type", "rank", "error")}
        evidence = str(meta.get("evidence") or "")
        calls = meta.get("calls")
        record.update(outcome=outcome, top1=top1, relation=None, mentioned=None,
                      fault_named=row.get("predicted_fault"), signal=None,
                      read_logs=(any(str(c).startswith("search_logs") for c in calls)
                                 if isinstance(calls, list) else None),
                      over_budget=meta.get("over_budget"))
        if outcome in MISSES and top1:
            record["relation"] = relation(row["system"], row["root_cause_service"], top1)
            if evidence:
                record["mentioned"] = to_service(row["root_cause_service"]) in evidence
        if outcome == "wrong fault type":
            dataset = datasets.setdefault(row["dataset"],
                                          BlindDataset.open(row["dataset"], layout))
            record["signal"] = signal(dataset[case_id].path, row["root_cause_service"],
                                      row["fault_type"])
        rows.append(record)
    return pd.DataFrame(rows, columns=FAILURE_COLUMNS)


def summarize_failures(table: pd.DataFrame) -> dict:
    """Shares of the outcomes, and of the reasons behind the misses."""
    n = len(table)
    share = (lambda count: count / n) if n else (lambda count: float("nan"))
    out = {"cases": n, **{o: share(int((table["outcome"] == o).sum())) for o in OUTCOMES}}
    misses = table[table["outcome"].isin(MISSES)]
    for r in RELATIONS:
        out[f"miss: top-1 is a {r}"] = share(int((misses["relation"] == r).sum()))
    wrong_type = table[table["outcome"] == "wrong fault type"]
    out["wrong fault type: signal missing"] = share(int((wrong_type["signal"] == "missing").sum()))
    out["over budget"] = share(int((table["over_budget"] == True).sum()))  # noqa: E712
    return out


def confusion(table: pd.DataFrame) -> pd.DataFrame:
    """True fault type against the type named, over the cases with the right root cause."""
    right_cause = table[table["outcome"].isin(["right", "wrong fault type"])]
    return pd.crosstab(right_cause["fault_type"].rename("true"),
                       right_cause["fault_named"].fillna("none").rename("named"))


def hard_cases(tables: Mapping[str, pd.DataFrame], outcomes: Iterable[str] = MISSES) -> pd.DataFrame:
    """The cases every run gets wrong (an outcome in ``outcomes``), with each run's top 1."""
    outcomes = set(outcomes)
    common = set.intersection(*(set(t.loc[t["outcome"].isin(outcomes), "case_id"])
                                for t in tables.values()))
    if not common:
        return pd.DataFrame(columns=["case_id", "dataset", "root_cause_service", "fault_type"])
    first = next(iter(tables.values())).set_index("case_id")
    rows = [{"case_id": c, **first.loc[c, ["dataset", "root_cause_service", "fault_type"]].to_dict(),
             **{name: t.set_index("case_id").loc[c, "top1"] for name, t in tables.items()}}
            for c in sorted(common)]
    return pd.DataFrame(rows)
