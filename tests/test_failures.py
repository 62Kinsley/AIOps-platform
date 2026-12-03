"""Failure analysis: outcomes, misses against the topology, fault-type signals."""

import pandas as pd
import pytest

from aiops.data.dataset import BlindDataset
from aiops.data.ground_truth import load_labels
from aiops.evaluation import cli
from aiops.evaluation.failures import (confusion, failure_table, hard_cases, relation, signal,
                                       summarize_failures)


def test_how_the_top_service_relates_to_the_root_cause():
    # frontend and checkoutservice call cartservice, which calls redis
    assert relation("Online Boutique", "cartservice", "frontend") == "caller"
    assert relation("Online Boutique", "cartservice", "checkoutservice_cpu") == "caller"
    assert relation("Online Boutique", "cartservice", "redis") == "dependency"
    assert relation("Online Boutique", "cartservice", "adservice") == "unrelated"
    assert relation("No Such System", "x", "y") == "unrelated"


def test_whether_a_case_holds_the_signal_of_its_fault(tmp_path):
    pd.DataFrame({"time": [1], "carts_cpu": [1.0], "carts_latency-50": [1.0],
                  "orders_diskio": [1.0]}).to_parquet(tmp_path / "metrics.parquet")
    assert signal(tmp_path, "carts", "cpu") == "present"
    assert signal(tmp_path, "carts-db", "cpu") == "present"  # RCAEval counts carts-db as carts
    assert signal(tmp_path, "carts", "disk") == "missing"  # only orders has a disk series
    assert signal(tmp_path, "carts", "delay") == "missing"  # latency-90 is missing
    assert signal(tmp_path, "carts", "code") == "missing"  # no logs
    (tmp_path / "logs.parquet").touch()
    assert signal(tmp_path, "carts", "code") == "present"


def _answers(incident_layout):
    """One answer per kind of outcome, on the RE2-OB cases."""
    labels = load_labels(incident_layout.labels, "RE2-OB")
    ids = sorted(BlindDataset.open("RE2-OB", incident_layout).case_ids)
    truth = labels.loc[ids]
    others = {c: next(s for s in ("frontend", "redis", "cartservice")
                      if s != truth.loc[c, "root_cause_service"]) for c in ids}
    fault = {c: truth.loc[c, "fault"] for c in ids}
    named = {"cpu": "cpu", "mem": "memory", "delay": "delay"}

    def row(case_id, services, fault_named, error=None, calls=None):
        return {"case_id": case_id, "dataset": "RE2-OB", "services": services, "indicators": [],
                "seconds": 1.0, "error": error,
                "info": {"fault": fault_named,
                         "evidence": f"{services[0]} changed first" if services else "",
                         "calls": calls or ["detect_anomalies()"], "over_budget": False}}

    a, b, c, d = ids
    rows = [row(a, [truth.loc[a, "root_cause_service"]], named[fault[a]]),            # right
            row(b, [truth.loc[b, "root_cause_service"]],
                "socket" if named[fault[b]] != "socket" else "cpu"),                  # wrong type
            row(c, [others[c], truth.loc[c, "root_cause_service"]], named[fault[c]]),  # near miss
            row(d, [], None, error="usage limit")]                                    # no answer
    return pd.DataFrame(rows), {"right": a, "wrong fault type": b, "near miss": c,
                                "no answer": d}, truth, others


def test_the_outcome_of_each_case(incident_layout):
    predictions, expected, truth, others = _answers(incident_layout)
    table = failure_table(predictions, incident_layout).set_index("case_id")
    for outcome, case_id in expected.items():
        assert table.loc[case_id, "outcome"] == outcome, outcome
    near = expected["near miss"]
    assert table.loc[near, "rank"] == 2 and table.loc[near, "top1"] == others[near]
    system = "Online Boutique"
    assert table.loc[near, "relation"] == relation(system, truth.loc[near, "root_cause_service"],
                                                   others[near])
    assert table.loc[near, "mentioned"] == (truth.loc[near, "root_cause_service"]
                                            in f"{others[near]} changed first")
    wrong = expected["wrong fault type"]
    assert table.loc[wrong, "signal"] in ("present", "missing")
    assert table.loc[wrong, "read_logs"] == False  # noqa: E712 (no search_logs call)
    summary = summarize_failures(table.reset_index())
    assert summary["cases"] == 4 and summary["right"] == 0.25 and summary["near miss"] == 0.25
    assert confusion(table.reset_index()).values.sum() == 2  # the cases with the right cause


def test_hard_cases_are_those_every_run_misses():
    a = pd.DataFrame({"case_id": ["x", "y"], "dataset": "RE1-OB", "root_cause_service": "s",
                      "fault_type": "cpu", "outcome": ["near miss", "right"], "top1": ["t", "s"]})
    b = a.assign(outcome=["far miss", "not named"], top1=["u", None])
    hard = hard_cases({"a": a, "b": b})
    assert hard["case_id"].tolist() == ["x"] and hard[["a", "b"]].values.tolist() == [["t", "u"]]
    assert hard_cases({"a": a, "b": b.assign(outcome="right")}).empty


def test_failures_from_the_command_line(incident_layout, tmp_path, capsys):
    runs = tmp_path / "runs"
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(runs)]
    assert cli.main(base + ["run", "anomaly", "-d", "RE2-OB", "--name", "a"]) == 0
    assert cli.main(base + ["run", "anomaly", "-d", "RE2-OB", "--name", "b"]) == 0
    capsys.readouterr()
    out_csv = tmp_path / "failures.csv"
    assert cli.main(base + ["failures", "a", "b", "--csv", str(out_csv)]) == 0
    out = capsys.readouterr().out
    assert "outcome of each case" in out and "root cause missed" in out
    assert "fault type, on the" not in out  # the baseline names no fault type
    frame = pd.read_csv(out_csv)
    assert set(frame["run"]) == {"a", "b"} and len(frame) == 2 * 4
    assert cli.main(base + ["failures", "a", "-d", "RE3-SS"]) == 1  # no such case in the run


@pytest.fixture(autouse=True)
def _clear_relation_cache():
    yield
    relation.cache_clear()
