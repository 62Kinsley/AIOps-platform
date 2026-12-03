"""Synthetic distractors: planting, the separate data directory, and scoring who was fooled."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from aiops.data import BlindDataset
from aiops.data.catalog import DataLayout
from aiops.data.distractors import (DISTRACTORS_FILE, KINDS, Distractor, build, bystanders,
                                    load_distractors, plant_logs, plant_metrics)
from aiops.data.ground_truth import load_labels
from aiops.evaluation import cli
from aiops.evaluation.distraction import distraction, summarize_distraction
from aiops.monitoring import MonitoringService


def test_a_bystander_is_neither_the_root_cause_nor_tied_to_it():
    apart, others = bystanders("Online Boutique", "cartservice")
    assert "cartservice" not in others and "frontend" in others
    # frontend and checkoutservice call cartservice, which calls redis: none is apart
    assert not {"frontend", "checkoutservice", "redis"} & set(apart)
    assert "adservice" in apart
    # RCAEval counts carts-db as carts
    assert "carts-db" not in bystanders("Sock Shop", "carts")[1]


def test_planting_in_the_metrics():
    time = np.arange(1000, 1200)
    metrics = pd.DataFrame({"time": time, "a_cpu": 2.0, "a_mem": 100.0})
    spike = Distractor("c", "cpu-spike", "a", "a_cpu", onset_s=20.0, factor=4.0)
    out = plant_metrics(metrics, spike, inject_time=1100)
    assert (out.loc[out["time"] < 1120, "a_cpu"] == 2.0).all()
    assert (out.loc[out["time"] >= 1120, "a_cpu"] == 8.0).all()  # 4x the baseline
    assert (metrics["a_cpu"] == 2.0).all()  # the input is left alone
    leak = Distractor("c", "memory-leak", "a", "a_mem", onset_s=0.0, factor=3.0)
    mem = plant_metrics(metrics, leak, inject_time=1100)["a_mem"]
    assert mem.iloc[99] == 100.0 and mem.iloc[-1] == pytest.approx(300.0)  # 3x at the end
    assert mem.is_monotonic_increasing
    early = Distractor("c", "early-onset", "a", "a_cpu", onset_s=-40.0, factor=3.0)
    out = plant_metrics(metrics, early, inject_time=1100)
    assert out.loc[out["time"] == 1060, "a_cpu"].item() == 6.0  # before the alert


def test_planting_in_the_logs():
    logs = pd.DataFrame({"timestamp": pd.array([1000, 1150, 1190], dtype="Int64"),
                         "container_name": pd.array(["x", "x", "y"], dtype="string"),
                         "message": pd.array(["a", "b", "c"], dtype="string")})
    d = Distractor("c", "error-logs", "y", None, onset_s=10.0, factor=20.0,
                   template="ERROR something failed (attempt {n})")
    out = plant_logs(logs, d, inject_time=1100, end=1200, raw_name="y-raw")
    new = out[out["message"].str.startswith("ERROR")]
    assert new["timestamp"].tolist() == [1110, 1130, 1150, 1170, 1190]
    assert set(new["container_name"]) == {"y-raw"} and new["message"].iloc[0].endswith("(attempt 1)")
    assert out["timestamp"].is_monotonic_increasing and len(out) == 8


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_distractor_data_directory(incident_layout, planted_case_id, tmp_path):
    source = BlindDataset.open("RE2-OB", incident_layout)
    originals = {p: _digest(p) for p in source.root.rglob("*.parquet")}
    cases = {"RE2-OB": list(source.case_ids), "RE3-SS": list(
        BlindDataset.open("RE3-SS", incident_layout).case_ids)}
    out = tmp_path / "distractors"
    planted = build(incident_layout, out, cases)
    assert set(planted) == {c for ids in cases.values() for c in ids}
    labels = load_labels(incident_layout.labels, "RE2-OB")
    for case_id, d in planted.items():
        dataset = case_id.rsplit("-", 1)[0]
        root = load_labels(incident_layout.labels, dataset).loc[case_id, "root_cause_service"]
        assert d.kind in KINDS and d.service.removesuffix("-db") != root.removesuffix("-db")
    # every kind a case can take, in turn: RE2-OB's four cases get four kinds
    assert len({planted[c].kind for c in cases["RE2-OB"]}) >= 3

    layout = DataLayout(out)
    copy = BlindDataset.open("RE2-OB", layout)
    assert sorted(copy.case_ids) == sorted(cases["RE2-OB"])
    # the labels are the main ones, so the split is the same; what was planted is aside
    pd.testing.assert_frame_equal(load_labels(layout.labels, "RE2-OB"), labels)
    assert set(load_distractors(layout).index) == set(planted)
    assert not list((out / "blind").rglob(DISTRACTORS_FILE))
    # the originals are untouched, and unchanged files are links to them
    assert {p: _digest(p) for p in source.root.rglob("*.parquet")} == originals
    case_dir = out / "blind" / "RE2-OB" / "cases" / planted_case_id
    assert (case_dir / "traces.parquet").stat().st_nlink >= 2  # a distractor never changes traces
    # where a distractor falls inside the data, its file changed and the tools see more than in
    # the original. (Case ids, and so what is planted, change with every build of the test data,
    # whose window is short: an onset can come after the data ends.)
    copy_tools, original_tools = MonitoringService(layout), MonitoringService(incident_layout)
    total = lambda out: sum(v for v in out["series"][0]["values"] if v is not None)
    checked = 0
    for case_id, p in planted.items():
        dataset = case_id.rsplit("-", 1)[0]
        case = BlindDataset.open(dataset, layout)[case_id]
        if case.inject_time + p.onset_s >= case.time_range[1]:
            continue  # it starts after the data ends
        changed = "metrics.parquet" if p.column else "logs.parquet"
        original = BlindDataset.open(dataset, incident_layout)[case_id]
        assert _digest(case.path / changed) != _digest(original.path / changed), (case_id, p)
        if p.column:
            ask = dict(service=p.service, metric=p.column.split("_", 1)[1])
            seen, before = (tools.query_metrics(case_id, **ask) for tools in
                            (copy_tools, original_tools))
            assert total(seen) > total(before), (case_id, p)
        else:
            seen, before = (tools.search_logs(case_id, service=p.service)["lines"]["after_alert"]
                            for tools in (copy_tools, original_tools))
            assert seen > before, (case_id, p)
        checked += 1
    assert checked >= 3
    with pytest.raises(ValueError, match="another data directory"):
        build(incident_layout, incident_layout.root, cases)


def test_who_was_fooled():
    planted = pd.DataFrame([
        {"case_id": "a", "kind": "cpu-spike", "service": "adservice"},
        {"case_id": "b", "kind": "error-logs", "service": "carts-db"},
        {"case_id": "c", "kind": "cpu-spike", "service": "redis"},
    ]).set_index("case_id")
    predictions = pd.DataFrame([
        {"case_id": "a", "services": ["adservice", "cartservice"],
         "info": {"evidence": "adservice CPU x9"}},
        {"case_id": "b", "services": ["orders", "carts_cpu"],
         "info": {"evidence": "carts-db logs errors, but orders failed first"}},
        {"case_id": "c", "services": ["cartservice"], "info": {"evidence": "cartservice"}},
        {"case_id": "z", "services": ["x"], "info": {}},  # no distractor: left out
    ])
    cases = distraction(predictions, planted).set_index("case_id")
    assert cases["fooled"].tolist() == [True, False, False]
    assert cases.loc["b", "distractor_rank"] == 2  # carts_cpu counts as carts = carts-db
    assert cases["mentioned"].tolist() == [True, True, False]
    scored = pd.DataFrame({"case_id": ["a", "b", "c"], "top1": [False, True, True]})
    summary = summarize_distraction(cases.reset_index(), scored)
    assert summary["fooled"] == pytest.approx(1 / 3)
    assert summary["by_kind"]["cpu-spike"] == {"cases": 2, "AC@1": 0.5, "fooled": 0.5}


def test_comparing_runs_on_distractors(incident_layout, tmp_path, capsys):
    cases = {"RE2-OB": list(BlindDataset.open("RE2-OB", incident_layout).case_ids)}
    out = tmp_path / "distractors"
    build(incident_layout, out, cases)
    runs = tmp_path / "runs"
    assert cli.main(["--data-dir", str(incident_layout.root), "--runs-dir", str(runs),
                     "run", "anomaly", "-d", "RE2-OB", "--name", "clean"]) == 0
    base = ["--data-dir", str(out), "--runs-dir", str(runs)]
    assert cli.main(base + ["run", "anomaly", "-d", "RE2-OB", "--name", "distracted"]) == 0
    capsys.readouterr()
    assert cli.main(base + ["compare", "clean", "distracted", "--distractors"]) == 0
    text = capsys.readouterr().out
    assert "distractors: shares of the cases" in text and "per kind of distractor" in text
    row = next(line for line in text.splitlines() if line.startswith("distracted ") and "0." in line
               and len(line.split()) == 5)
    assert row.split()[1] == str(len(cases["RE2-OB"]))
