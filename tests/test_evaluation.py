"""Evaluation: RCAEval-style scoring, the dev/test split, the runner and the anomaly baseline."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aiops.data import BlindDataset
from aiops.evaluation import cli
from aiops.evaluation.baselines import AnomalyRanking
from aiops.evaluation.runner import (PREDICTIONS_FILE, Prediction, StopRun, load_predictions,
                                     run_method)
from aiops.evaluation.scoring import (FAULT_ACC, JOINT_ACC, NOT_RUN, accuracy, add_missing,
                                      assign_splits, average_accuracy, fault_type,
                                      indicator_ranking, macro_mean, mean_reciprocal_rank,
                                      rank_of, score_cases, select_cases, service_ranking,
                                      summarize, to_service)

SRC = Path(__file__).resolve().parents[1] / "src"


# --------------------------------------------------------------------------- scoring rules

def test_rcaeval_name_rules():
    assert to_service("carts-db_cpu") == "carts"
    assert to_service("ts-order-service_latency-90") == "ts-order-service"
    assert service_ranking(["carts-db_cpu", "carts_mem", "orders_cpu", "carts"]) == ["carts", "orders"]
    assert indicator_ranking(["a_latency-50", "a_latency-90", "b_cpu", "c"]) == [
        ("a", "latency"), ("b", "cpu"), ("c", "unknown")]
    assert rank_of("b", ["a", "b"]) == 2 and np.isnan(rank_of("z", ["a"]))


def test_accuracy_and_average():
    ranks = pd.Series([1, 2, np.nan, 4, 6], dtype=float)
    assert [accuracy(ranks, k) for k in (1, 3, 5)] == [0.2, 0.4, 0.6]
    assert average_accuracy(ranks) == pytest.approx((0.2 + 0.4 + 0.4 + 0.6 + 0.6) / 5)


def test_summary_leaves_code_faults_out_of_the_metric_level():
    cases = pd.DataFrame({
        "dataset": ["X"] * 4,
        "fault": ["cpu", "cpu", "f1", "f1"],
        "indicator": ["cpu", "cpu", None, None],
        "rank": [1.0, np.nan, 2.0, 1.0],
        "rank_fine": [1.0, 3.0, np.nan, np.nan],
        "chance_ac1": [0.1, 0.1, 0.1, 0.0],
        "error": [None, "RuntimeError: boom", None, None],
    })
    row = summarize(cases).iloc[0]
    assert row["cases"] == 4 and row["AC@1"] == 0.5 and row["AC@3"] == 0.75
    assert row["fine AC@1"] == 0.5 and row["fine Avg@5"] == pytest.approx(0.8)
    assert row["random AC@1"] == pytest.approx(0.075) and row["errors"] == 1
    by_fault = summarize(cases, by=("dataset", "fault")).set_index("fault")
    assert np.isnan(by_fault.loc["f1", "fine Avg@5"]) and by_fault.loc["f1", "AC@1"] == 0.5


def test_fault_type_accuracy():
    assert [fault_type(f) for f in ("cpu", "mem", "disk", "socket", "f1", "f5")] == [
        "cpu", "memory", "disk", "socket", "code", "code"]
    cases = pd.DataFrame({
        "dataset": ["X"] * 4,
        "fault": ["mem", "mem", "f2", "loss"],
        "fault_type": ["memory", "memory", "code", "loss"],
        "predicted_fault": ["memory", "cpu", "code", None],  # None: the case failed
        "indicator": ["mem", "mem", None, "latency"],
        "rank": [1.0] * 4, "rank_fine": [1.0, 1.0, np.nan, 1.0], "chance_ac1": [0.1] * 4,
        "error": [None, None, None, "RuntimeError: boom"],
    })
    assert summarize(cases).iloc[0][FAULT_ACC] == 0.5  # a failed case is a miss
    by_fault = summarize(cases, by=("dataset", "fault")).set_index("fault")[FAULT_ACC]
    assert by_fault.to_dict() == {"mem": 0.5, "f2": 1.0, "loss": 0.0}
    # a method that names no fault types gets no fault accuracy, rather than 0
    assert np.isnan(summarize(cases.assign(predicted_fault=None)).iloc[0][FAULT_ACC])
    assert np.isnan(summarize(cases.drop(columns="predicted_fault")).iloc[0][FAULT_ACC])


def test_every_metric_against_hand_computed_values():
    # six cases, two systems; the root cause's rank, and the fault type named
    cases = pd.DataFrame({
        "dataset": ["RE2-OB"] * 3 + ["RE2-SS"] * 3,
        "system": ["Online Boutique"] * 3 + ["Sock Shop"] * 3,
        "root_cause_service": ["cart", "cart", "ad", "orders", "orders", "carts"],
        "fault": ["cpu", "mem", "cpu", "loss", "cpu", "f1"],
        "fault_type": ["cpu", "memory", "cpu", "loss", "cpu", "code"],
        "predicted_fault": ["cpu", "cpu", "cpu", None, None, "code"],
        "indicator": ["cpu", "mem", "cpu", "latency", "cpu", None],
        "rank": [1.0, 2.0, 4.0, np.nan, np.nan, 1.0],
        "rank_fine": [1.0, np.nan, 2.0, np.nan, np.nan, np.nan],
        "chance_ac1": [0.25, 0.25, 0.25, 0.5, 0.5, 0.5],
        "error": [None, None, None, "RuntimeError: boom", NOT_RUN, None],
    })
    pooled = summarize(cases.assign(all="all"), by=("all",)).iloc[0]
    assert pooled["cases"] == 6
    assert pooled["AC@1"] == pytest.approx(2 / 6)          # ranks 1 and 1
    assert pooled["AC@3"] == pytest.approx(3 / 6)          # and 2
    assert pooled["AC@5"] == pytest.approx(4 / 6)          # and 4
    assert pooled["Avg@5"] == pytest.approx((2 + 3 + 3 + 4 + 4) / 6 / 5)
    assert pooled["MRR"] == pytest.approx((1 + 1 / 2 + 1 / 4 + 0 + 0 + 1) / 6)
    assert pooled[FAULT_ACC] == pytest.approx(3 / 6)       # cases 1, 3 and 6
    assert pooled[JOINT_ACC] == pytest.approx(2 / 6)       # first and right type: 1 and 6
    # fine: only the five cases with an indicator; ranks 1, -, 2, -, -
    assert pooled["fine AC@1"] == pytest.approx(1 / 5)
    assert pooled["fine Avg@5"] == pytest.approx((1 + 2 + 2 + 2 + 2) / 5 / 5)
    assert pooled["random AC@1"] == pytest.approx(0.375)
    assert pooled["errors"] == 2 and pooled["not run"] == 1  # neither is left out

    per_dataset = summarize(cases)
    assert list(per_dataset["AC@1"]) == pytest.approx([1 / 3, 1 / 3])
    assert list(per_dataset["MRR"]) == pytest.approx([(1 + 0.5 + 0.25) / 3, 1 / 3])
    mean = macro_mean(per_dataset)  # datasets weigh the same
    assert mean["MRR"] == pytest.approx(((1.75 / 3) + (1 / 3)) / 2)
    assert mean[JOINT_ACC] == pytest.approx((1 / 3 + 1 / 3) / 2)
    assert mean["errors"] == 2 and mean["not run"] == 1

    by_system = summarize(cases, by=("system",)).set_index("system")
    assert by_system.loc["Sock Shop", "cases"] == 3
    assert by_system.loc["Sock Shop", "MRR"] == pytest.approx(1 / 3)
    by_type = summarize(cases, by=("fault_type",)).set_index("fault_type")
    assert by_type.loc["cpu", "cases"] == 3
    assert by_type.loc["cpu", "AC@1"] == pytest.approx(1 / 3)        # ranks 1, 4, -
    assert by_type.loc["cpu", FAULT_ACC] == pytest.approx(2 / 3)     # named cpu, cpu, none
    assert by_type.loc["cpu", JOINT_ACC] == pytest.approx(1 / 3)
    by_service = summarize(cases, by=("system", "root_cause_service")).set_index(
        "root_cause_service")
    assert by_service.loc["cart", "cases"] == 2 and by_service.loc["cart", "MRR"] == 0.75
    assert by_service.loc["orders", "AC@3"] == 0 and by_service.loc["orders", "errors"] == 2


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank(pd.Series([1.0, 2.0, np.nan, 4.0])) == pytest.approx(
        (1 + 0.5 + 0 + 0.25) / 4)
    assert np.isnan(mean_reciprocal_rank(pd.Series([], dtype=float)))


def test_failed_and_unrun_cases_count_as_misses(incident_layout, planted_case_id):
    ids = select_cases(incident_layout, "RE2-OB")
    others = [c for c in ids if c != planted_case_id]
    predictions = pd.DataFrame([
        {"case_id": planted_case_id, "dataset": "RE2-OB", "services": ["cartservice"],
         "indicators": ["cartservice_cpu"], "seconds": 1.0, "error": None,
         "info": {"fault": "cpu"}},
        # checkoutservice: never a root cause in this mirror, so a miss whichever case this is
        {"case_id": others[0], "dataset": "RE2-OB", "services": ["checkoutservice"],
         "indicators": [], "seconds": 1.0, "error": None, "info": {"fault": "memory"}},
        {"case_id": others[1], "dataset": "RE2-OB", "services": [], "indicators": [],
         "seconds": 1.0, "error": "AgentError: no answer", "info": {}},
    ])  # others[2] never ran
    cases = score_cases(add_missing(predictions, {"RE2-OB": ids}), incident_layout)
    assert len(cases) == 4
    status = cases.set_index("case_id")["status"]
    assert status[planted_case_id] == "ok" and status[others[1]] == "failed"
    assert status[others[2]] == NOT_RUN
    planted = cases.set_index("case_id").loc[planted_case_id]
    assert planted["top1"] and planted["rr"] == 1.0 and planted["fault_right"]
    assert planted["joint_right"] and planted["system"] == "Online Boutique"
    for missed in others[1:]:
        row = cases.set_index("case_id").loc[missed]
        assert not row["top1"] and not row["top5"] and row["rr"] == 0 and not row["joint_right"]
    row = summarize(cases).iloc[0]
    assert row["cases"] == 4 and row["errors"] == 2 and row["not run"] == 1
    assert row["AC@1"] == 0.25 and row["MRR"] == 0.25
    # a method that names no fault types has no fault verdicts, rather than wrong ones
    baseline = predictions.assign(info=[{}, {}, {}])
    cases = score_cases(baseline, incident_layout)
    assert cases["fault_right"].isna().all() and cases["joint_right"].isna().all()
    assert np.isnan(summarize(cases).iloc[0][JOINT_ACC])


def test_split_puts_one_case_per_root_cause_and_fault_in_dev():
    ids = [f"D-{i:08x}" for i in range(12)]
    labels = pd.DataFrame({"root_cause_service": ["a"] * 6 + ["b"] * 6,
                           "fault": (["cpu"] * 3 + ["mem"] * 3) * 2},
                          index=pd.Index(ids[::-1], name="case_id"))
    split = assign_splits(labels)
    assert split.index.equals(labels.index)
    dev = labels[split == "dev"]
    assert len(dev) == 4 and not dev.duplicated(["root_cause_service", "fault"]).any()
    for _, group in labels.groupby(["root_cause_service", "fault"]):
        assert split[min(group.index)] == "dev"  # stable: the smallest (salted) id


def test_a_selection_can_take_n_cases_per_root_cause_and_fault(incident_layout):
    # this mirror's RE2-OB: cartservice cpu twice, frontend delay, redis mem
    dev = select_cases(incident_layout, "RE2-OB", "dev")
    test = select_cases(incident_layout, "RE2-OB", "test")
    assert len(dev) == 3 and len(test) == 1
    assert select_cases(incident_layout, "RE2-OB", per_group=1) == dev  # the first of each group
    assert select_cases(incident_layout, "RE2-OB", per_group=2) == sorted(dev + test)
    assert select_cases(incident_layout, "RE2-OB", "test", per_group=1) == test
    assert select_cases(incident_layout, "RE2-OB", per_group=1, limit=2) == dev[:2]


# --------------------------------------------------------------------------- baseline

def test_anomaly_baseline_finds_the_planted_incident(incident_layout, planted_case_id):
    case = BlindDataset.open("RE2-OB", incident_layout)[planted_case_id]
    prediction = AnomalyRanking(incident_layout).rank(case)
    assert prediction.services[0] == "cartservice"
    assert prediction.indicators[0] == "cartservice_cpu"
    assert set(prediction.services) == set(case.candidate_services)
    # cartservice_diskio exists only in this case, so the common-columns variant drops it
    assert "cartservice_diskio" in prediction.indicators
    common = AnomalyRanking(incident_layout, common_metrics_only=True).rank(case)
    assert "cartservice_diskio" not in common.indicators and common.services[0] == "cartservice"


# --------------------------------------------------------------------------- runner

class Flaky:
    """A fake method that fails on the given cases and records what it was asked."""

    name = "flaky"

    def __init__(self, fail=(), version=1):
        self.params = {"version": version}
        self.fail = set(fail)
        self.calls = []

    def rank(self, case):
        self.calls.append(case.case_id)
        if case.case_id in self.fail:
            raise RuntimeError("model timed out")
        return Prediction(services=["frontend", "cartservice"], info={"tokens": 7})


def test_runner_records_errors_and_resumes(incident_layout, tmp_path):
    ids = BlindDataset.open("RE2-OB", incident_layout).case_ids
    cases = {"RE2-OB": ids}
    first = Flaky(fail=ids[:1])
    out = run_method(first, cases, incident_layout, tmp_path).set_index("case_id")
    assert first.calls == ids
    assert out.loc[ids[0], "error"] == "RuntimeError: model timed out"
    assert out.loc[ids[1], "info"] == {"tokens": 7}
    scored = score_cases(out.reset_index(), incident_layout).set_index("case_id")
    assert np.isnan(scored.loc[ids[0], "rank"])  # a failed case is a miss

    second = Flaky()
    out = run_method(second, cases, incident_layout, tmp_path)
    assert second.calls == ids[:1]  # only the failed case runs again
    assert len(out) == len(ids) and out["error"].isna().all()

    changed = Flaky(version=2)
    with pytest.raises(ValueError, match="--fresh"):
        run_method(changed, cases, incident_layout, tmp_path)
    run_method(changed, cases, incident_layout, tmp_path, fresh=True)
    assert changed.calls == ids


class Limited:
    """A fake method whose account runs out after ``allowed`` cases."""

    name = "limited"
    params: dict = {}

    def __init__(self, allowed):
        self.allowed = allowed
        self.calls = []
        self.lock = threading.Lock()

    def rank(self, case):
        with self.lock:
            self.calls.append(case.case_id)
            n = len(self.calls)
        if n > self.allowed:
            raise StopRun("usage limit reached")
        return Prediction(services=["frontend"])


@pytest.mark.parametrize("jobs", [1, 2])
def test_a_stop_ends_the_run_and_keeps_finished_cases(incident_layout, tmp_path, jobs):
    ids = BlindDataset.open("RE2-OB", incident_layout).case_ids
    with pytest.raises(StopRun):
        run_method(Limited(allowed=1), {"RE2-OB": ids}, incident_layout, tmp_path, jobs=jobs)
    kept = load_predictions(tmp_path)
    assert len(kept) == 1 and kept["error"].isna().all()  # no case is recorded as failed
    method = Limited(allowed=10)
    out = run_method(method, {"RE2-OB": ids}, incident_layout, tmp_path, jobs=jobs)
    assert len(out) == len(ids) and sorted(method.calls) == sorted(set(ids) - set(kept["case_id"]))


def test_a_record_cut_short_by_an_interrupt_is_rerun(incident_layout, tmp_path):
    ids = BlindDataset.open("RE2-OB", incident_layout).case_ids
    run_method(Flaky(), {"RE2-OB": ids[:2]}, incident_layout, tmp_path)
    path = tmp_path / PREDICTIONS_FILE
    path.write_text(path.read_text() + '{"case_id": "' + ids[2])
    method = Flaky()
    out = run_method(method, {"RE2-OB": ids[:3]}, incident_layout, tmp_path)
    assert method.calls == [ids[2]] and list(out["case_id"]) == sorted(ids[:3])


def test_the_method_side_never_loads_labels():
    code = ("import sys, aiops.evaluation.runner, aiops.evaluation.baselines, "
            "aiops.agent.pipeline, aiops.agent.report; "
            "print([m for m in ('aiops.data.ground_truth', 'aiops.data.blind') if m in sys.modules])")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONPATH": str(SRC)})
    assert result.stdout.strip() == "[]"


# --------------------------------------------------------------------------- command line

def test_run_and_score_from_the_command_line(incident_layout, planted_case_id, tmp_path, capsys):
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp_path)]
    assert cli.main(base + ["run", "anomaly", "-d", "RE2-OB", "--by-fault"]) == 0
    out = capsys.readouterr().out
    assert "AC@1" in out and "RE2-OB" in out and "cpu" in out
    run_dir = tmp_path / "anomaly"
    assert len(load_predictions(run_dir)) == 4
    cases = pd.read_csv(run_dir / "case_scores.csv").set_index("case_id")
    assert cases.loc[planted_case_id, "rank"] == 1 and cases.loc[planted_case_id, "rank_fine"] == 1
    scores = json.loads((run_dir / "scores.json").read_text())
    assert scores["all"]["datasets"][0]["dataset"] == "RE2-OB"
    # dev holds one case per (root cause, fault): 3 of this mirror's 4 RE2-OB cases
    assert [scores[s]["datasets"][0]["cases"] for s in ("all", "dev", "test")] == [4, 3, 1]
    assert scores["all"]["mean"][FAULT_ACC] is None  # the baseline names no fault types

    # scoring a selection prints it but leaves the run's files covering the whole run
    assert cli.main(base + ["score", "anomaly", "--split", "dev"]) == 0
    assert "RE2-OB       3" in capsys.readouterr().out
    assert json.loads((run_dir / "scores.json").read_text()) == scores
    assert cli.main(base + ["score", "anomaly", "--per-group", "1", "--limit", "2"]) == 0
    assert "RE2-OB       2" in capsys.readouterr().out
    assert cli.main(base + ["score", "anomaly", "--by", "system", "fault-type", "service"]) == 0
    out = capsys.readouterr().out
    assert "per system" in out and "Online Boutique" in out and "per service" in out
    assert "MRR" in out and "joint acc" in out
    assert set(json.loads((run_dir / "scores.json").read_text())["all"]) >= {
        "by_system", "by_fault_type", "by_service"}
    cases_csv = pd.read_csv(run_dir / "case_scores.csv")
    assert {"status", "top1", "top3", "top5", "rr", "fault_right", "joint_right"} <= set(cases_csv)

    # a selected case the run never got to counts as a miss, and says so
    assert cli.main(base + ["run", "anomaly-common", "-d", "RE2-OB", "--limit", "2"]) == 0
    capsys.readouterr()
    assert cli.main(base + ["score", "anomaly-common", "-d", "RE2-OB"]) == 0
    out = capsys.readouterr().out
    assert "RE2-OB       4" in out and "0 cases failed and 2 were not run" in out
    assert cli.main(base + ["score", "missing-run"]) == 1
    assert "no predictions" in capsys.readouterr().err


def test_compare_scores_runs_on_the_cases_they_all_have(incident_layout, tmp_path, capsys):
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp_path)]
    assert cli.main(base + ["run", "anomaly", "-d", "RE2-OB", "RE3-SS"]) == 0
    assert cli.main(base + ["run", "anomaly-common", "-d", "RE2-OB", "--limit", "2"]) == 0
    capsys.readouterr()

    assert cli.main(base + ["compare", "anomaly", "anomaly-common", "--per-dataset",
                            "--by-fault"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("2 cases (all split), the 2 of 6 selected that every run has")
    rows = {line.split()[0]: line.split()[1:] for line in out.splitlines()
            if line.startswith("anomaly")}
    assert set(rows) == {"anomaly", "anomaly-common"}
    assert "AC@1 per dataset" in out and "RE2-OB" in out and "RE3-SS" not in out
    assert "fault acc per fault type" in out  # blank for baselines, which name no fault types

    # one run on its own: every selected case; 3 dev cases of RE2-OB, 2 of RE3-SS
    assert cli.main(base + ["compare", "anomaly", "--split", "dev", "--per-group", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("5 cases (dev split, at most 1 per root cause and fault)\n")
    assert cli.main(base + ["compare", "anomaly", "missing-run"]) == 1
