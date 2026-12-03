"""Synthetic distractors: an anomaly that is not the root cause, planted in a copy of a case.

Real incidents come with noise: a batch job that eats CPU on another service, a slow leak,
a component that starts logging errors for reasons of its own. RCAEval's cases are clean
by comparison. ``aiops-data distractors`` copies chosen cases into a separate data
directory and plants one such anomaly in each, on a *bystander*: a real service of the
system other than the root cause, and when possible one that neither depends on it nor is
depended on by it, so that its anomaly cannot be a symptom of the fault. The injected fault
is left as it is, so the ground truth stays the same.

The kinds, one per case, taken in turn within each dataset (in case-id order, from a
seeded order of the kinds) so that each kind gets about as many cases; a case that can't
take its kind (no logs, say) takes the next one:

- ``cpu-spike``: the bystander's CPU rises 10-60 s after the alert, and stays up (a noisy
  neighbour);
- ``memory-leak``: its memory climbs steadily from 10-60 s after the alert, reaching its
  full size at the end of the window;
- ``early-onset``: like ``cpu-spike``, but starting 30-90 s *before* the alert, so that the
  first service to change is not the root cause;
- ``error-logs``: from 10-60 s after the alert it logs a new error every 1-4 s (cases with
  logs only).

A distractor is as large as the fault: its factor (x its baseline) is the largest change of
the root cause's own metric series, after the alert against before it, kept within 3-20x
for CPU and 2-10x for memory. RCAEval's injected faults are strong (CPU stress moves CPU
10-25x), so a small distractor would be dismissed on size alone; one this large can only
be told from the fault by how it behaves: what it affects, when it starts, which
mechanism it follows.

This is evaluator-side code: it reads the labels, to keep the root cause out of the choice
and to size the distractor.
The new data directory has the layout of the main one:

    <out>/blind/<D>/manifest.json, cases/<id>/...   the copies; unchanged files hardlinked
    <out>/labels/<D>.parquet, <D>.json               the dataset's labels, unchanged
    <out>/labels/distractors.json                    what was planted where

Case ids stay the same, so a run on the copies compares case by case with a run on the
originals (``aiops-eval compare --distractors``). Nothing in the blind copies says that a
distractor exists: the agent sees an ordinary case.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from aiops.data.catalog import DataLayout, normalize_dataset
from aiops.data.dataset import CASE_FILE, CASES_DIR, MANIFEST_FILE, BlindDataset
from aiops.data.ground_truth import labels_path, load_labels
from aiops.data.readers import normalize_services
from aiops.evaluation.scoring import to_service

KINDS = ("cpu-spike", "memory-leak", "early-onset", "error-logs")
DISTRACTORS_FILE = "distractors.json"
ERROR_TEMPLATES = [
    "ERROR [cache-refresh] failed to refresh feature flags from config store: "
    "SocketTimeoutException: Read timed out (attempt {n})",
    'level=error msg="metrics exporter: push to collector failed" '
    'err="context deadline exceeded" retry={n}',
    "ERROR [cron] nightly-report job failed: object store returned 503 Service Unavailable "
    "(run {n})",
]


@dataclass(frozen=True)
class Distractor:
    case_id: str
    kind: str
    service: str
    column: str | None  # the metric column changed, or None for logs
    onset_s: float  # seconds relative to the alert
    factor: float  # x the baseline (metrics), or seconds between log lines (logs)
    template: str | None = None


def _rng(case_id: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{case_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _service(name: str) -> str:
    """RCAEval's service of a name: ``carts-db`` belongs to ``carts``."""
    return name.removesuffix("-db")


@lru_cache(maxsize=1)
def _knowledge():
    from aiops.knowledge.service import KnowledgeBase

    return KnowledgeBase()


def bystanders(system: str, root_cause: str) -> tuple[list[str], list[str]]:
    """The system's real services other than the root cause: those that neither depend on it
    nor are depended on by it (at any distance), and all the others."""
    knowledge = _knowledge()
    services = [s["service"] for s in knowledge.service_topology(system)["services"]]
    others = [s for s in services if _service(s) != _service(root_cause)]
    try:
        near = knowledge.service_topology(system, root_cause, depth=6)
        linked = {d["service"] for key in ("dependencies", "dependents")
                  for d in near.get(key) or []}
    except Exception:  # a root cause the topology doesn't know: no neighbours to leave out
        linked = set()
    apart = [s for s in others if s not in linked and _service(s) not in {_service(x) for x in linked}]
    return apart, others


def fault_change(metrics: pd.DataFrame, root_cause: str, inject_time: int) -> float:
    """The largest change of the root cause's own series: after-alert median / baseline
    median (``metrics`` indexed by time); NaN when none has a positive baseline."""
    from aiops.monitoring.anomaly import score_series

    own = [c for c in metrics.columns if to_service(c) == to_service(root_cause)]
    if not own:
        return float("nan")
    scores = score_series(metrics[own].set_axis(metrics.index - inject_time, axis=0))
    change = pd.to_numeric(scores["change"], errors="coerce")
    change = change[np.isfinite(change) & (change > 0)]
    return float(max(change.max(), 1.0 / change.min())) if len(change) else float("nan")


def plan(case_id: str, dataset: str, system: str, root_cause: str, metrics: pd.DataFrame,
         inject_time: int, log_services: list[str], *, seed: int = 0,
         kind: str | None = None) -> Distractor:
    """The distractor of one case: its kind (``kind`` if the case can take it), bystander,
    metric, onset and size (the fault's, see :func:`fault_change`)."""
    rng = _rng(case_id, seed)
    before = metrics.loc[metrics.index < inject_time]
    apart, others = bystanders(system, root_cause)

    def usable(kind: str) -> list[str]:
        if kind == "error-logs":
            return [s for s in log_services if s in set(others)]
        metric = "mem" if kind == "memory-leak" else "cpu"
        return [s for s in others if f"{s}_{metric}" in metrics.columns
                and before[f"{s}_{metric}"].median() > 0]

    kinds = [k for k in KINDS if usable(k)]
    if not kinds:
        raise ValueError(f"{case_id}: no bystander with a usable metric or logs")
    if kind not in kinds:  # the next kind the case can take, or a random one
        later = [k for k in KINDS[KINDS.index(kind) + 1:] + KINDS if k in kinds] if kind else []
        kind = later[0] if later else kinds[int(rng.integers(len(kinds)))]
    choices = usable(kind)
    preferred = [s for s in choices if s in set(apart)] or choices
    service = preferred[int(rng.integers(len(preferred)))]
    if kind == "error-logs":
        return Distractor(case_id, kind, service, None, float(rng.uniform(10, 60)),
                          float(rng.uniform(1, 4)),
                          ERROR_TEMPLATES[int(rng.integers(len(ERROR_TEMPLATES)))])
    column = f"{service}_{'mem' if kind == 'memory-leak' else 'cpu'}"
    onset = float(rng.uniform(-90, -30) if kind == "early-onset" else rng.uniform(10, 60))
    change = fault_change(metrics, root_cause, inject_time)
    if not np.isfinite(change):
        change = float(rng.uniform(3, 10))
    factor = float(np.clip(change, 2, 10) if kind == "memory-leak" else np.clip(change, 3, 20))
    return Distractor(case_id, kind, service, column, onset, factor)


def plant_metrics(metrics: pd.DataFrame, distractor: Distractor, inject_time: int) -> pd.DataFrame:
    """The metrics with the distractor added (``metrics`` is the raw frame, with ``time``)."""
    out = metrics.copy()
    time = out["time"].to_numpy()
    column = out[distractor.column].astype("float64")
    base = column[time < inject_time].median()
    start = inject_time + distractor.onset_s
    if distractor.kind == "memory-leak":
        span = max(time.max() - start, 1.0)
        weight = np.clip((time - start) / span, 0.0, 1.0)
    else:
        weight = (time >= start).astype(float)
    out[distractor.column] = column + (distractor.factor - 1.0) * base * weight
    return out


def plant_logs(logs: pd.DataFrame, distractor: Distractor, inject_time: int, end: int,
               raw_name: str) -> pd.DataFrame:
    """The raw logs with the distractor's error lines added, in time order."""
    start = inject_time + distractor.onset_s
    times = np.arange(start, end, distractor.factor).astype("int64")
    new = pd.DataFrame({
        "timestamp": pd.array(times, dtype=logs["timestamp"].dtype),
        "container_name": pd.array([raw_name] * len(times), dtype=logs["container_name"].dtype),
        "message": pd.array([distractor.template.format(n=i + 1) for i in range(len(times))],
                            dtype=logs["message"].dtype),
    })
    return (pd.concat([logs, new], ignore_index=True)
            .sort_values("timestamp", kind="stable", ignore_index=True))


def build(layout: DataLayout, out_root: Path, cases: dict[str, list[str]], *,
          seed: int = 0) -> dict[str, Distractor]:
    """Copy ``cases`` (dataset -> case ids) into ``out_root`` with a distractor each."""
    out = DataLayout(Path(out_root))
    if out.root.resolve() == layout.root.resolve():
        raise ValueError("write the distractors to another data directory, not the main one")
    planted: dict[str, Distractor] = {}
    out.labels.mkdir(parents=True, exist_ok=True)
    for dataset, ids in cases.items():
        dataset = normalize_dataset(dataset)
        source = BlindDataset.open(dataset, layout)
        labels = load_labels(layout.labels, dataset)
        target = out.blind / dataset
        if target.exists():
            shutil.rmtree(target)
        (target / CASES_DIR).mkdir(parents=True)
        order = [KINDS[i] for i in _rng(dataset, seed).permutation(len(KINDS))]
        for n, case_id in enumerate(sorted(ids)):
            case = source[case_id]
            planted[case_id] = _copy_case(case, labels.loc[case_id], target / CASES_DIR / case_id,
                                          seed, order[n % len(order)])
        manifest = json.loads((source.root / MANIFEST_FILE).read_text())
        manifest.update(case_ids=sorted(ids), n_cases=len(ids))
        (target / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
        # the whole dataset's labels, so that the dev/test split is the main one's
        shutil.copyfile(labels_path(layout.labels, dataset), labels_path(out.labels, dataset))
        meta = layout.labels / f"{dataset}.json"
        if meta.is_file():
            shutil.copyfile(meta, out.labels / meta.name)
    record = out.labels / DISTRACTORS_FILE
    previous = json.loads(record.read_text()) if record.is_file() else {}
    previous.update({c: asdict(d) for c, d in planted.items()})
    record.write_text(json.dumps(dict(sorted(previous.items())), indent=2) + "\n")
    return planted


def _copy_case(case, truth: pd.Series, out_dir: Path, seed: int, kind: str) -> Distractor:
    out_dir.mkdir()
    info = json.loads((case.path / CASE_FILE).read_text())
    metrics = pd.read_parquet(case.path / "metrics.parquet")
    logs = pd.read_parquet(case.path / "logs.parquet") if (case.path / "logs.parquet").is_file() \
        else None
    log_services, raw_names = [], {}
    if logs is not None:
        names = logs["container_name"].dropna().astype(str)
        for raw, name in zip(names.unique(), normalize_services(pd.Series(names.unique()))):
            raw_names.setdefault(str(name), raw)
        log_services = sorted(raw_names)
    distractor = plan(case.case_id, case.dataset, case.system, truth["root_cause_service"],
                      metrics.set_index("time"), case.inject_time, log_services, seed=seed,
                      kind=kind)
    changed = set()
    if distractor.column is not None:
        plant_metrics(metrics, distractor, case.inject_time).to_parquet(
            out_dir / "metrics.parquet", index=False)
        changed.add("metrics.parquet")
    else:
        end = int(info["time_range"]["end"])
        logs = plant_logs(logs, distractor, case.inject_time, end, raw_names[distractor.service])
        logs.to_parquet(out_dir / "logs.parquet", index=False)
        info["rows"]["logs"] = len(logs)
        changed.add("logs.parquet")
    for path in case.path.glob("*.parquet"):
        if path.name not in changed:
            _link(path, out_dir / path.name)
    (out_dir / CASE_FILE).write_text(json.dumps(info, indent=2) + "\n")
    return distractor


def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:  # another filesystem
        shutil.copyfile(src, dst)


def load_distractors(layout: DataLayout) -> pd.DataFrame:
    """What was planted where, indexed by case id (evaluator side)."""
    path = layout.labels / DISTRACTORS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {DISTRACTORS_FILE} in {layout.labels}: not a distractor "
                                "data directory (aiops-data distractors builds one)")
    return pd.DataFrame(json.loads(path.read_text()).values()).set_index("case_id")
