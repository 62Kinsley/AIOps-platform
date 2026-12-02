"""How well the runbook search finds the runbook of the injected fault, offline.

This is the evaluator side: it reads the labels. Every ``search_runbooks`` call in a run's
transcripts is ranked again by each ranking of :mod:`aiops.knowledge.vectors` (bm25, vector,
hybrid), and scored by where the runbook of the case's fault type lands: hit@1 (first),
hit@3 (in the top three) and its reciprocal rank. Replaying the agent's own queries measures
the search alone, apart from what the agent did with its results, and costs nothing: the
embedding model runs locally.

A query that is a runbook id (``fault-types``) looks a runbook up rather than searching, so it
is left out.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from aiops.agent.transcripts import read_steps
from aiops.data.catalog import DataLayout
from aiops.data.ground_truth import load_labels
from aiops.evaluation.runner import load_predictions
from aiops.evaluation.scoring import fault_type
from aiops.knowledge.runbooks import RunbookIndex
from aiops.knowledge.vectors import RANKINGS, Embed, VectorRanking

RUNBOOK_OF_FAULT = {"cpu": "cpu-saturation", "memory": "memory-pressure",
                    "disk": "disk-io-stress", "delay": "network-delay", "loss": "packet-loss",
                    "socket": "socket-exhaustion", "code": "code-level-fault"}


def run_queries(run_dir: Path, case_ids: Iterable[str] | None = None) -> pd.DataFrame:
    """The search_runbooks queries of a run's transcripts: case_id, dataset, query, in order."""
    predictions = load_predictions(run_dir)
    if case_ids is not None:
        predictions = predictions[predictions["case_id"].isin(set(case_ids))]
    rows = []
    for record in predictions.itertuples(index=False):
        path = Path(run_dir) / "transcripts" / f"{record.case_id}.jsonl"
        if not path.is_file():
            continue
        for step in read_steps(path.read_text()):
            if step["kind"] == "call" and str(step["tool"]).endswith("search_runbooks"):
                query = (step.get("input") or {}).get("query")
                if query and query.strip():
                    rows.append({"case_id": record.case_id, "dataset": record.dataset,
                                 "query": query.strip()})
    return pd.DataFrame(rows, columns=["case_id", "dataset", "query"])


def is_lookup(queries: pd.Series) -> pd.Series:
    """Whether each query is a runbook id: a lookup, not a search."""
    ids = {r.id for r in RunbookIndex.load().runbooks}
    return queries.str.strip().str.lower().isin(ids)


def replay(queries: pd.DataFrame, layout: DataLayout, *, rankings: Iterable[str] = RANKINGS,
           embed: Embed | None = None) -> pd.DataFrame:
    """Each query ranked by each ranking: the rank of the case's fault-type runbook (NaN when
    the search returns it nowhere). Queries that are runbook ids are left out."""
    index = RunbookIndex.load()
    ids = {r.id for r in index.runbooks}
    queries = queries[~is_lookup(queries["query"])]
    labels = {d: load_labels(layout.labels, d) for d in queries["dataset"].unique()}
    vectors = {name: VectorRanking(index, name, embed) for name in rankings if name != "bm25"}
    rows = []
    for row in queries.itertuples(index=False):
        truth = fault_type(labels[row.dataset].loc[row.case_id, "fault"])
        expected = RUNBOOK_OF_FAULT[truth]
        for name in rankings:
            order = ([r.id for r, _ in index.search(row.query, top_k=len(ids))] if name == "bm25"
                     else [r.id for r, _, _ in vectors[name].search(row.query, top_k=len(ids))])
            rank = order.index(expected) + 1 if expected in order else float("nan")
            rows.append({"case_id": row.case_id, "query": row.query, "fault_type": truth,
                         "expected": expected, "ranking": name, "rank": rank,
                         "first": order[0] if order else None})
    return pd.DataFrame(rows)


def summarize_replay(replayed: pd.DataFrame) -> pd.DataFrame:
    """Per ranking: queries, cases, hit@1, hit@3 and MRR of the fault-type runbook."""
    def stats(group: pd.DataFrame) -> pd.Series:
        rank = group["rank"]
        return pd.Series({"queries": len(group), "cases": group["case_id"].nunique(),
                          "hit@1": float((rank == 1).mean()), "hit@3": float((rank <= 3).mean()),
                          "MRR": float((1 / rank).fillna(0).mean())})
    order = {name: i for i, name in enumerate(RANKINGS)}
    table = replayed.groupby("ranking").apply(stats, include_groups=False).reset_index()
    table = table.astype({"queries": int, "cases": int})
    return table.sort_values("ranking", key=lambda s: s.map(order)).reset_index(drop=True)
