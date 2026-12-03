"""Experiment tracking: the recorded runs, synced into MLflow.

A run directory (``runs/<name>/``) already holds what an experiment tracker records: the
method and its parameters (``run.json``), the answers (``predictions.jsonl``) and, once
scored, the scores. :func:`sync` copies each run into one MLflow run of an experiment:

- **params**: the method and its parameters (model, effort, prompt and tools versions...);
- **metrics**: the scores of :func:`aiops.evaluation.compare.compare` over the run's cases
  (means over datasets, the same numbers as ``aiops-eval compare``), per dataset, and the
  cost per case; the judges' shares (right for the right reasons, hallucinated...) and the
  report grades, when the run has them;
- **artifacts**: ``run.json``, ``scores.json``, ``case_scores.csv``, and ``failures.csv``,
  where each case went wrong (:mod:`aiops.evaluation.failures`), whose shares are logged
  as ``failures/...`` metrics;
- **tags**: ``aiops.run`` (the run's name) and a fingerprint of the files it was made from.

Syncing again skips the runs whose files are unchanged and replaces the others, so the
tracker always shows the runs as they are on disk. The run directories stay the record:
MLflow is a view of them, for browsing and comparing in its UI.

This is evaluator-side code: scoring reads the ground truth. Nothing here is visible to
the agent.

MLflow is an optional dependency (``uv sync --extra mlops``). Metric names can't contain
``@``, so ``AC@1`` is logged as ``AC_1``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from aiops.data.catalog import DataLayout
from aiops.evaluation.compare import case_costs, compare
from aiops.evaluation.runner import RUN_FILE
from aiops.evaluation.scoring import SCORES_FILE, score_cases

EXPERIMENT = "aiops-rca"
RUN_TAG = "aiops.run"
FINGERPRINT_TAG = "aiops.fingerprint"
SYNC_VERSION = "2"  # bump when what a run logs changes, so that every run is synced again
CASE_SCORES_FILE = "case_scores.csv"
FAILURES_FILE = "failures.csv"
# compare's cost columns are means per case
COST_NAMES = {"seconds": "seconds per case", "tool_calls": "tool calls per case",
              "refused_calls": "refused calls per case", "cost_usd": "usd per case"}


def default_tracking_uri(layout: DataLayout) -> str:
    """A SQLite store in the data directory, next to the runs (``<data>/mlflow/mlflow.db``)."""
    return f"sqlite:///{(layout.root / 'mlflow' / 'mlflow.db').resolve()}"


def default_artifact_root(layout: DataLayout) -> str:
    return (layout.root / "mlflow" / "artifacts").resolve().as_uri()


def metric_key(name: str) -> str:
    """An MLflow metric or param name: ``AC@1`` -> ``AC_1``, ``$/case`` -> ``usd_per_case``."""
    name = name.replace("$/", "usd per ").replace("$", "usd").replace("@", "_").replace("/", " per ")
    return re.sub(r"[^\w.\- :]", "_", name).strip().replace(" ", "_")


def run_names(runs_dir: Path) -> list[str]:
    """The run directories: those with a run record and answers."""
    return sorted(p.name for p in Path(runs_dir).iterdir()
                  if (p / RUN_FILE).is_file() and (p / "predictions.jsonl").is_file())


def _parts(runs_dir: Path, name: str) -> list[Path]:
    return [Path(runs_dir) / part for part in name.split("+")]


def fingerprint(runs_dir: Path, name: str) -> str:
    """A hash of every file a run's MLflow record is made from."""
    digest = hashlib.sha256(SYNC_VERSION.encode())
    for part in _parts(runs_dir, name):
        files = [part / RUN_FILE, part / "predictions.jsonl"]
        files += sorted(part.glob("judgments/*/predictions.jsonl"))
        files += sorted(part.glob("reports/*/grades/*/predictions.jsonl"))
        for path in files:
            if path.is_file():
                digest.update(str(path.relative_to(part.parent)).encode())
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def run_record(layout: DataLayout, runs_dir: Path, name: str) -> dict[str, Any]:
    """What one run logs: params, metrics, tags and artifact paths. ``A+B`` joins runs as
    ``aiops-eval compare`` does (B's cases over A's)."""
    from aiops.evaluation.cli import load_run
    from aiops.evaluation.failures import failure_table, summarize_failures
    from aiops.evaluation.judge import answer_sources, load_joined_judgments, summarize_judgments
    from aiops.evaluation.report_judge import load_grades, summarize_grades

    parts = _parts(runs_dir, name)
    meta = json.loads((parts[-1] / RUN_FILE).read_text())
    predictions = load_run(Path(runs_dir), name)
    scored = score_cases(predictions, layout).merge(case_costs(predictions), on="case_id",
                                                    how="left")
    params = {"method": meta.get("method", name), **{
        k: json.dumps(v) if isinstance(v, (list, dict)) else str(v)
        for k, v in (meta.get("params") or {}).items()}}

    metrics: dict[str, float] = {}
    # the scores over all the run's cases, and over each split it has: runs that cover
    # different cases compare on test/...
    subsets = {"": scored, **{f"{split}/": group for split, group in scored.groupby("split")}}
    for prefix, cases in subsets.items():
        result = compare({name: cases})
        metrics[f"{prefix}cases"] = float(len(cases))
        for key, value in result["summary"][0].items():
            if key != "run" and _finite(value):
                metrics[prefix + metric_key(COST_NAMES.get(key, key))] = float(value)
        if prefix:
            continue
        for metric, rows in result["per_dataset"].items():
            for dataset, value in rows[0].items():
                if dataset not in ("run", "mean") and _finite(value):
                    metrics[f"{dataset}/{metric_key(metric)}"] = float(value)

    # judges and report graders: each case's from the part of a joined run it comes from
    source = answer_sources(Path(runs_dir), name)

    def own(frame: pd.DataFrame, part: Path) -> pd.DataFrame:
        return frame[frame["case_id"].map(source.get) == part]

    judges = sorted({d.parent.name for part in parts
                     for d in part.glob("judgments/*/predictions.jsonl")})
    for judge in judges:
        judgments = load_joined_judgments(Path(runs_dir), name, judge)
        if len(judgments):
            for key, value in summarize_judgments(judgments, len(judgments)).items():
                if _finite(value):
                    metrics[f"{judge}/{metric_key(key)}"] = float(value)
    graders = sorted({(d.parent.parent.parent.name, d.parent.name) for part in parts
                      for d in part.glob("reports/*/grades/*/predictions.jsonl")})
    for reporter, grader in graders:
        grades = pd.concat([own(load_grades(part, reporter, grader), part) for part in parts],
                           ignore_index=True)
        if len(grades):
            for key, value in summarize_grades(grades).items():
                if _finite(value):
                    metrics[f"{reporter}/{metric_key(key)}"] = float(value)

    # where it goes wrong (aiops.evaluation.failures), logged and attached
    failures = failure_table(predictions, layout, scored=scored)
    for key, value in summarize_failures(failures).items():
        if _finite(value) and key != "cases":
            metrics[f"failures/{metric_key(key)}"] = float(value)
    artifacts = [p for p in (parts[-1] / RUN_FILE, parts[-1] / SCORES_FILE,
                             parts[-1] / CASE_SCORES_FILE) if len(parts) == 1 and p.is_file()]
    updated = meta.get("updated")
    return {"params": params, "metrics": metrics, "artifacts": artifacts, "failures": failures,
            "time_ms": int(datetime.fromisoformat(updated).timestamp() * 1000) if updated
            else int(time.time() * 1000),
            "tags": {RUN_TAG: name, FINGERPRINT_TAG: fingerprint(runs_dir, name),
                     "aiops.updated": updated or "", "aiops.joined": str(len(parts) > 1).lower()}}


def _drop_local_artifacts(uri: str | None) -> None:
    """A replaced run's artifacts, when they are local files (the run itself stays, deleted,
    until ``mlflow gc``)."""
    if uri and uri.startswith("file://"):
        from urllib.parse import unquote, urlparse

        path = Path(unquote(urlparse(uri).path))
        if path.name == "artifacts" and path.is_dir():
            shutil.rmtree(path.parent)


def sync(layout: DataLayout, runs_dir: Path, names: list[str] | None = None, *,
         tracking_uri: str | None = None, experiment: str = EXPERIMENT,
         artifact_root: str | None = None) -> list[tuple[str, str]]:
    """Sync runs into MLflow; returns ``(run, what happened)`` per run: ``logged``,
    ``replaced``, ``unchanged`` or ``failed: ...``."""
    from mlflow.entities import Metric, Param
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri or default_tracking_uri(layout))
    found = client.get_experiment_by_name(experiment)
    experiment_id = found.experiment_id if found else client.create_experiment(
        experiment, artifact_location=artifact_root or default_artifact_root(layout))
    out = []
    for name in names or run_names(runs_dir):
        existing = client.search_runs([experiment_id], f"tags.`{RUN_TAG}` = '{name}'")
        current = fingerprint(runs_dir, name)
        if existing and all(r.data.tags.get(FINGERPRINT_TAG) == current for r in existing):
            out.append((name, "unchanged"))
            continue
        try:
            record = run_record(layout, runs_dir, name)
        except Exception as error:  # noqa: BLE001 (one run's failure doesn't stop the others)
            out.append((name, f"failed: {type(error).__name__}: {error}"))
            continue
        for old in existing:
            client.delete_run(old.info.run_id)
            _drop_local_artifacts(old.info.artifact_uri)
        run = client.create_run(experiment_id, start_time=record["time_ms"], run_name=name,
                                tags=record["tags"])
        stamp = record["time_ms"]
        metrics = [Metric(k, v, stamp, 0) for k, v in sorted(record["metrics"].items())]
        params = [Param(k, v[:6000]) for k, v in sorted(record["params"].items())]
        for i in range(0, max(len(metrics), 1), 1000):
            client.log_batch(run.info.run_id, metrics=metrics[i:i + 1000],
                             params=params if i == 0 else [])
        for path in record["artifacts"]:
            client.log_artifact(run.info.run_id, str(path))
        with tempfile.TemporaryDirectory(prefix="aiops-mlflow-") as tmp:
            path = Path(tmp) / FAILURES_FILE
            record["failures"].to_csv(path, index=False)
            client.log_artifact(run.info.run_id, str(path))
        client.set_terminated(run.info.run_id, end_time=stamp)
        out.append((name, "replaced" if existing else "logged"))
    return out
