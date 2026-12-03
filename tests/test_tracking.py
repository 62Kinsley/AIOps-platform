"""Experiment tracking: syncing the recorded runs into MLflow."""

import json
import os

import pytest

pytest.importorskip("mlflow")

from mlflow.tracking import MlflowClient  # noqa: E402

from aiops.evaluation import cli  # noqa: E402
from aiops.evaluation.compare import case_costs, compare  # noqa: E402
from aiops.evaluation.runner import load_predictions  # noqa: E402
from aiops.evaluation.scoring import score_cases  # noqa: E402
from aiops.evaluation.tracking import RUN_TAG, metric_key  # noqa: E402


def test_metric_names():
    assert metric_key("AC@1") == "AC_1" and metric_key("fine Avg@5") == "fine_Avg_5"
    assert metric_key("$/judgment") == "usd_per_judgment" and metric_key("fault acc") == "fault_acc"
    assert metric_key("verification concrete") == "verification_concrete"


def _judge(run_dir, cases, verdict):
    """Judgments of a run's cases, as the judge records them."""
    out = run_dir / "judgments" / "judge-x"
    out.mkdir(parents=True)
    rows = [{"case_id": c, "dataset": c.rsplit("-", 1)[0], "services": [], "indicators": [],
             "seconds": 1.0, "error": None,
             "info": {"verdict": verdict, "answer_right": True, "relies_on_prior": False,
                      "claims": [{"claim": "x", "support": "supported", "note": ""}],
                      "cost_usd": 0.01}} for c in cases]
    (out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _runs(client, uri):
    experiment = client.get_experiment_by_name("aiops-rca")
    return {r.data.tags[RUN_TAG]: r for r in client.search_runs([experiment.experiment_id])}


def test_syncing_runs_into_mlflow(incident_layout, tmp_path, capsys):
    runs = tmp_path / "runs"
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(runs)]
    assert cli.main(base + ["run", "anomaly", "-d", "RE2-OB", "--name", "a"]) == 0
    assert cli.main(base + ["run", "anomaly", "-d", "RE2-OB", "--limit", "1", "--name", "c"]) == 0
    a_cases = sorted(load_predictions(runs / "a")["case_id"])
    c_cases = list(load_predictions(runs / "c")["case_id"])
    _judge(runs / "a", a_cases, "right_for_weak_reasons")
    _judge(runs / "c", c_cases, "right_for_right_reasons")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    sync = base + ["mlflow", "--tracking-uri", uri]
    capsys.readouterr()

    assert cli.main(sync) == 0
    assert "2 logged" in capsys.readouterr().out
    client = MlflowClient(uri)
    a = _runs(client, uri)["a"]
    assert a.info.run_name == "a" and a.data.params["method"] == "anomaly"
    # the same scores as aiops-eval compare
    predictions = load_predictions(runs / "a")
    scored = score_cases(predictions, incident_layout).merge(case_costs(predictions), on="case_id")
    summary = compare({"a": scored})["summary"][0]
    assert a.data.metrics["AC_1"] == pytest.approx(summary["AC@1"])
    assert a.data.metrics["cases"] == len(a_cases) and "RE2-OB/AC_1" in a.data.metrics
    assert sum(v for k, v in a.data.metrics.items() if k.endswith("/cases")) == len(a_cases)
    assert a.data.metrics["judge-x/right_for_weak_reasons"] == 1.0
    assert {f.path for f in client.list_artifacts(a.info.run_id)} == {
        "run.json", "scores.json", "case_scores.csv", "failures.csv"}
    # where it went wrong: shares of the outcomes, which add up to 1
    outcomes = ["no_answer", "near_miss", "far_miss", "not_named", "wrong_fault_type", "right"]
    assert sum(a.data.metrics[f"failures/{o}"] for o in outcomes) == pytest.approx(1.0)
    assert a.data.metrics["failures/right"] == pytest.approx(summary["AC@1"])  # one dataset

    # unchanged files: nothing to do; a changed run is replaced, not duplicated
    assert cli.main(sync) == 0
    assert "2 unchanged" in capsys.readouterr().out
    meta = json.loads((runs / "a" / "run.json").read_text())
    (runs / "a" / "run.json").write_text(json.dumps({**meta, "updated": "2026-12-03T10:00:00+00:00"}))
    first = a.info.artifact_uri.removeprefix("file://")
    assert cli.main(sync + ["a", "c"]) == 0
    out = capsys.readouterr().out
    assert "a: replaced" in out and "c: unchanged" in out
    assert not os.path.exists(first)  # the replaced run's files are gone
    assert sum(r.data.tags[RUN_TAG] == "a" for r in client.search_runs(
        [client.get_experiment_by_name("aiops-rca").experiment_id])) == 1

    # a joined run: c's case over a's, with c's judgment of it
    assert cli.main(sync + ["a+c"]) == 0
    joined = _runs(client, uri)["a+c"]
    assert joined.data.tags["aiops.joined"] == "true" and joined.data.metrics["cases"] == len(a_cases)
    assert joined.data.metrics["judge-x/right_for_right_reasons"] == pytest.approx(
        len(c_cases) / len(a_cases))
    assert [f.path for f in client.list_artifacts(joined.info.run_id)] == ["failures.csv"]
