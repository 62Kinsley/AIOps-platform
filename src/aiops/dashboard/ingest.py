"""Load cases and runs into the dashboard database.

Cases come from the blind view (system, telemetry, candidates) and the label
tables (the ground truth and the dev/test split). Runs come from their run
directories, scored as the evaluator scores them, with the steps of each agent
session read from its transcript. Loading a run again replaces it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from aiops.agent.transcripts import read_steps
from aiops.data.catalog import DATASETS, DataLayout
from aiops.data.dataset import MANIFEST_FILE, BlindDataset
from aiops.data.ground_truth import load_labels
from aiops.dashboard.db import create_schema
from aiops.evaluation.compare import case_costs
from aiops.evaluation.runner import PREDICTIONS_FILE, RUN_FILE, load_predictions
from aiops.evaluation.scoring import assign_splits, fault_type, score_cases

CASE_COLUMNS = ["case_id", "dataset", "system", "split", "group_index", "sources", "candidates",
                "duration_s", "alert_s", "root_cause_service", "fault", "fault_type",
                "fault_description", "indicator"]
PREDICTION_COLUMNS = ["run", "case_id", "services", "indicators", "fault", "evidence", "error",
                      "seconds", "tool_calls", "refused_calls", "cost_usd", "info", "rank",
                      "rank_fine", "chance_ac1"]
STEP_COLUMNS = ["run", "case_id", "seq", "kind", "tool", "input", "output", "is_error"]
JUDGMENT_COLUMNS = ["run", "case_id", "judge", "verdict", "answer_right", "root_cause_reasoning",
                    "fault_type_reasoning", "mechanism", "relies_on_prior", "claims", "rationale",
                    "error", "cost_usd"]


def built_datasets(layout: DataLayout) -> list[str]:
    return [d for d in DATASETS if (layout.blind / d / MANIFEST_FILE).is_file()]


def ingest_cases(conn: psycopg.Connection, layout: DataLayout) -> int:
    """Insert or update every case of the built datasets; returns how many there are."""
    rows = []
    for dataset in built_datasets(layout):
        labels = load_labels(layout.labels, dataset).sort_index()
        split = assign_splits(labels)
        group = labels.assign(split=split).groupby(["split", "root_cause_service",
                                                    "fault"]).cumcount()
        blind = BlindDataset.open(dataset, layout)
        for case_id, truth in labels.iterrows():
            case = blind[case_id]
            start, end = case.time_range
            rows.append((case_id, dataset, case.system, split[case_id], int(group[case_id]),
                         list(case.sources), list(case.candidate_services), int(end - start),
                         int(case.inject_time - start), truth["root_cause_service"],
                         truth["fault"], fault_type(truth["fault"]),
                         truth["fault_description"], _value(truth["indicator"])))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in CASE_COLUMNS[1:])
    with conn.cursor() as cur:
        cur.executemany(f"INSERT INTO cases ({', '.join(CASE_COLUMNS)}) "
                        f"VALUES ({', '.join(['%s'] * len(CASE_COLUMNS))}) "
                        f"ON CONFLICT (case_id) DO UPDATE SET {updates}", rows)
    conn.commit()
    return len(rows)


def ingest_run(conn: psycopg.Connection, layout: DataLayout, run_dir: Path) -> dict:
    """Load one run directory, replacing what the database had of it."""
    name = run_dir.name
    meta = json.loads((run_dir / RUN_FILE).read_text())
    predictions = load_predictions(run_dir)
    known = {row["case_id"] for row in conn.execute("SELECT case_id FROM cases")}
    predictions = predictions[predictions["case_id"].isin(known)]
    scored = score_cases(predictions, layout).set_index("case_id")
    costs = case_costs(predictions).set_index("case_id")
    rows, steps = [], []
    transcripts = run_dir / "transcripts"
    for record in predictions.to_dict("records"):
        case_id = record["case_id"]
        info = record["info"] if isinstance(record["info"], dict) else {}
        score, cost = scored.loc[case_id], costs.loc[case_id]
        rows.append((name, case_id, list(record["services"]), list(record["indicators"]),
                     info.get("fault"), info.get("evidence"), _value(record["error"]),
                     *(_value(cost[c]) for c in ("seconds", "tool_calls", "refused_calls",
                                                  "cost_usd")),
                     Jsonb(info), _value(score["rank"]), _value(score["rank_fine"]),
                     float(score["chance_ac1"])))
        transcript = transcripts / f"{case_id}.jsonl"
        if transcript.is_file():
            steps += [(name, case_id, s["seq"], s["kind"], s["tool"],
                       None if s["input"] is None else Jsonb(s["input"]), s["output"],
                       s["is_error"]) for s in read_steps(transcript.read_text())]
    with conn.cursor() as cur:
        cur.execute("DELETE FROM runs WHERE name = %s", (name,))  # cascades
        cur.execute("INSERT INTO runs (name, method, params, updated) VALUES (%s, %s, %s, %s)",
                    (name, meta.get("method", name), Jsonb(meta.get("params") or {}),
                     meta.get("updated")))
        cur.executemany(f"INSERT INTO predictions ({', '.join(PREDICTION_COLUMNS)}) "
                        f"VALUES ({', '.join(['%s'] * len(PREDICTION_COLUMNS))})", rows)
        cur.executemany(f"INSERT INTO steps ({', '.join(STEP_COLUMNS)}) "
                        f"VALUES ({', '.join(['%s'] * len(STEP_COLUMNS))})", steps)
        judgments = _judgments(run_dir, {row[1] for row in rows})
        cur.executemany(f"INSERT INTO judgments ({', '.join(JUDGMENT_COLUMNS)}) "
                        f"VALUES ({', '.join(['%s'] * len(JUDGMENT_COLUMNS))})", judgments)
        reports = _reports(run_dir, {row[1] for row in rows})
        cur.executemany("INSERT INTO reports (run, case_id, reporter, report, cost_usd) "
                        "VALUES (%s, %s, %s, %s, %s)", reports)
    conn.commit()
    return {"run": name, "cases": len(rows), "steps": len(steps), "judgments": len(judgments),
            "reports": len(reports)}


def _judgments(run_dir: Path, cases: set[str]) -> list[tuple]:
    """Every judge's judgments of the run's cases (``runs/<run>/judgments/<judge>/``)."""
    rows = []
    for path in sorted((run_dir / "judgments").glob(f"*/{PREDICTIONS_FILE}")):
        for record in load_predictions(path.parent).to_dict("records"):
            if record["case_id"] not in cases:
                continue
            info = record["info"] if isinstance(record["info"], dict) else {}
            rows.append((run_dir.name, record["case_id"], path.parent.name, info.get("verdict"),
                         info.get("answer_right"), info.get("root_cause_reasoning"),
                         info.get("fault_type_reasoning"), info.get("mechanism"),
                         info.get("relies_on_prior"), Jsonb(info.get("claims") or []),
                         info.get("rationale"), _value(record["error"]),
                         _value(info.get("cost_usd"))))
    return rows


def _reports(run_dir: Path, cases: set[str]) -> list[tuple]:
    """Every reporter's incident reports of the run's cases (``runs/<run>/reports/<reporter>/``)."""
    rows = []
    for path in sorted((run_dir / "reports").glob(f"*/{PREDICTIONS_FILE}")):
        for record in load_predictions(path.parent).to_dict("records"):
            info = record["info"] if isinstance(record["info"], dict) else {}
            if record["case_id"] in cases and _value(record["error"]) is None and "report" in info:
                rows.append((run_dir.name, record["case_id"], path.parent.name,
                             Jsonb(info["report"]), _value(info.get("cost_usd"))))
    return rows


def run_dirs(runs_dir: Path, names: Iterable[str] | None = None) -> list[Path]:
    """The run directories to load: the named ones, or every one with predictions."""
    if names:
        dirs = [runs_dir / name for name in names]
        missing = [d.name for d in dirs if not (d / PREDICTIONS_FILE).is_file()]
        if missing:
            raise FileNotFoundError(f"no predictions for {', '.join(missing)} in {runs_dir}")
        return dirs
    return sorted(d for d in runs_dir.iterdir() if (d / PREDICTIONS_FILE).is_file()
                  and (d / RUN_FILE).is_file())


def ingest(conn: psycopg.Connection, layout: DataLayout, runs_dir: Path,
           names: Iterable[str] | None = None,
           progress: Callable[[dict], None] | None = None) -> list[dict]:
    """Create the tables if needed, then load every case and the runs."""
    create_schema(conn)
    loaded = [{"run": "(cases)", "cases": ingest_cases(conn, layout), "steps": 0, "judgments": 0,
               "reports": 0}]
    for run_dir in run_dirs(runs_dir, names):
        loaded.append(ingest_run(conn, layout, run_dir))
        if progress:
            progress(loaded[-1])
    return loaded


def _value(value):
    """None for a missing value (None, NaN, pd.NA), else the value as a plain Python object."""
    if value is None or (not isinstance(value, (str, list, dict)) and pd.isna(value)):
        return None
    return value.item() if hasattr(value, "item") else value
