"""LLM-as-a-judge against a fake judge CLI: inputs, perturbations, isolation, results."""

import hashlib
import json
import sys

import pandas as pd
import pytest

from aiops.data.ground_truth import load_labels
from aiops.evaluation import cli
from aiops.evaluation.judge import (JUDGE_VERSION, agreement_by_run, agreement_intervals,
                                    annotation_sample, cohen_kappa, evidence_class,
                                    human_agreement, load_judgments, render,
                                    summarize_judgments, tamper_numbers)
from aiops.evaluation.scoring import fault_type

# A stand-in for the judge's `claude -p`: it logs its input (stdin) and answers wrong_answer
# unless the first-ranked candidate is the ground truth's root cause.
FAKE_JUDGE = r'''#!@PYTHON@
import json, os, sys
mode = os.environ.get("FAKE_JUDGE_MODE", "ok")
text = sys.stdin.read()
with open(os.environ["FAKE_JUDGE_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "input": text}) + "\n")
model = sys.argv[sys.argv.index("--model") + 1]
tools = ["StructuredOutput"] + (["Read"] if mode == "tools" else [])
print(json.dumps({"type": "system", "subtype": "init", "tools": tools, "mcp_servers": [],
                  "model": model}))
if mode == "limit":
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                      "result": "You've hit your 5-hour limit · resets 4:30pm (UTC)"}))
    sys.exit(1)
truth = text.split("Root-cause service: ")[1].split("\n")[0]
first = text.split("Ranked root-cause candidates:\n1. ")[1].split(" (")[0]
right = first == truth
judgment = {"claims": [{"claim": "cpu rose", "support": "supported", "note": "call 1"},
                       {"claim": "x9 change", "support": "not_found" if right else "contradicted",
                        "note": ""}],
            "root_cause_reasoning": "sound" if right else "unsound",
            "fault_type_reasoning": "weak", "mechanism": "matches" if right else "misses",
            "relies_on_prior": "benchmark" in text,
            "verdict": "right_for_right_reasons" if right else "wrong_answer",
            "rationale": "fake"}
print(json.dumps({"type": "assistant", "message": {"content": [
    {"type": "tool_use", "name": "StructuredOutput", "input": judgment}]}}))
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "total_cost_usd": 0.02, "duration_ms": 900, "usage": {"input_tokens": 5},
                  "structured_output": judgment, "result": json.dumps(judgment)}))
'''


def test_the_judge_reads_the_truth_the_answer_and_the_investigation():
    truth = {"root_cause_service": "cartservice", "fault_description": "CPU stress",
             "fault_type": "cpu"}
    prediction = {"services": ["cartservice", "frontend"],
                  "info": {"fault": "cpu", "evidence": "cartservice CPU x4 from t=10 s",
                           "root_causes": [{"service": "cartservice", "metric": "cpu"},
                                           {"service": "frontend", "metric": "latency"}]}}
    steps = [{"kind": "call", "tool": "mcp__aiops-monitoring__detect_anomalies",
              "input": {"case_id": "OB-1", "top_k": 5}, "output": '{"anomalies": []}',
              "is_error": False},
             {"kind": "note", "output": "cartservice first"},
             {"kind": "call", "tool": "mcp__aiops-knowledge__search_runbooks", "input": {},
              "output": "No such tool available", "is_error": True},
             {"kind": "call", "tool": "mcp__aiops-monitoring__query_metrics",
              "input": {"service": "cartservice"}, "output": "y" * 20_000, "is_error": False},
             {"kind": "answer", "input": {}, "output": None, "is_error": False}]
    text = render(truth, prediction, steps)
    assert "Root-cause service: cartservice" in text and "(fault type: cpu)" in text
    assert "1. cartservice (metric: cpu)\n2. frontend (metric: latency)" in text
    assert "Evidence: cartservice CPU x4 from t=10 s" in text
    assert "3 tool calls" in text and "## Call 1: detect_anomalies(case_id=OB-1, top_k=5)" in text
    assert "The investigator wrote: cartservice first" in text
    assert "Refused or failed:\nNo such tool available" in text
    assert "[cut: 20000 characters in all]" in text  # a long output is cut


def test_numbers_are_tampered_but_names_are_not():
    assert tamper_numbers("memory x2.5 from 224 MB at t=21 s; p90 of ts-travel2-service") == \
        "memory x7.5 from 672 MB at t=63 s; p90 of ts-travel2-service"


@pytest.fixture
def judged_run(incident_layout, tmp_path):
    """An agent run on RE2-OB made by hand: each case answers cartservice, and its transcript
    shows one call whose output names the case."""
    labels = load_labels(incident_layout.labels, "RE2-OB")
    run_dir = tmp_path / "runs" / "agent-x"
    (run_dir / "transcripts").mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"method": "agent-x", "params": {}}))
    lines = []
    for case_id in sorted(labels.index):
        info = {"fault": "cpu", "evidence": f"cartservice cpu x2 at t=10 s in {case_id}",
                "root_causes": [{"service": "cartservice", "metric": "cpu"}]}
        lines.append(json.dumps({"case_id": case_id, "dataset": "RE2-OB",
                                 "services": ["cartservice"], "indicators": ["cartservice_cpu"],
                                 "seconds": 1.0, "error": None, "info": info}))
        transcript = [
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "t1", "name": "mcp__aiops-monitoring__detect_anomalies",
                 "input": {"case_id": case_id}}]}},
            {"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": f"data of {case_id}"}]}},
        ]
        (run_dir / "transcripts" / f"{case_id}.jsonl").write_text(
            "\n".join(json.dumps(t) for t in transcript) + "\n")
    (run_dir / "predictions.jsonl").write_text("\n".join(lines) + "\n")
    claude = tmp_path / "judge-claude"
    claude.write_text(FAKE_JUDGE.replace("@PYTHON@", sys.executable))
    claude.chmod(0o755)
    return run_dir, labels, claude


def _log(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def test_judging_a_run_from_the_command_line(incident_layout, judged_run, tmp_path, monkeypatch,
                                             capsys):
    run_dir, labels, claude = judged_run
    log = tmp_path / "judge.jsonl"
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(claude))
    monkeypatch.setenv("FAKE_JUDGE_LOG", str(log))
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(run_dir.parent)]

    def fingerprint():  # the predictions and transcripts the judge reads
        files = [run_dir / "predictions.jsonl", *sorted((run_dir / "transcripts").iterdir())]
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}

    before = fingerprint()
    assert cli.main(base + ["judge", "agent-x"]) == 0
    out = capsys.readouterr().out
    assert "judge-sonnet-5-5-medium on 4 answers of agent-x" in out
    assert fingerprint() == before  # judging never changes what it judges
    calls = _log(log)
    assert len(calls) == 4
    argv = calls[0]["argv"]
    assert argv[argv.index("--tools") + 1] == "" and "--strict-mcp-config" in argv
    assert "--mcp-config" not in argv and argv[argv.index("--model") + 1] == "claude-sonnet-5-5"

    judgments = load_judgments(run_dir, "judge-sonnet-5-5-medium").set_index("case_id")
    right = labels["root_cause_service"] == "cartservice"  # what the deterministic scores say
    assert (judgments["answer_right"] == right.reindex(judgments.index)).all()
    assert set(judgments.loc[right[right].index, "verdict"]) == {"right_for_right_reasons"}
    meta = json.loads((run_dir / "judgments" / "judge-sonnet-5-5-medium" / "run.json").read_text())
    assert meta["params"]["prompt"] == JUDGE_VERSION and meta["params"]["judged"] == "agent-x"
    assert "agrees" in out and " 1.00 " in out.splitlines()[-1] + " "  # the judge agrees

    assert cli.main(base + ["judge", "agent-x"]) == 0  # all judged: nothing runs again
    assert len(_log(log)) == 4

    # perturbations: another case's data, or tampered numbers
    assert cli.main(base + ["judge", "agent-x", "--perturb", "swap-data"]) == 0
    assert cli.main(base + ["judge", "agent-x", "--perturb", "tamper-numbers"]) == 0
    swapped, tampered = _log(log)[4:8], _log(log)[8:12]
    for entry in swapped:  # the calls shown are another case's, of another root cause
        own = entry["input"].split("Evidence: cartservice cpu x2 at t=10 s in ")[1].split("\n")[0]
        shown = entry["input"].split("data of ")[1].split("\n")[0]
        assert shown != own
        assert labels.loc[shown, "root_cause_service"] != labels.loc[own, "root_cause_service"]
    assert all("cpu x6 at t=30 s" in entry["input"] for entry in tampered)

    # two judges' agreement
    assert cli.main(base + ["judge", "agent-x", "--judge-model", "claude-opus-5-5"]) == 0
    capsys.readouterr()
    assert cli.main(base + ["judge", "agent-x", "--agreement", "judge-sonnet-5-5-medium",
                            "judge-opus-5-5-medium"]) == 0
    assert "4 cases judged by both; same verdict in 100%, Cohen's kappa 1.00" in \
        capsys.readouterr().out

    # people check the judge: a sample to annotate, then the judge against the annotations
    assert cli.main(base + ["judge", "agent-x", "--sample", "4"]) == 0
    sample = json.loads((run_dir.parent / "annotations" / "sample.json").read_text())
    assert sample["judge"] == "judge-sonnet-5-5-medium" and len(sample["cases"]) == 4
    judged = load_judgments(run_dir, "judge-sonnet-5-5-medium").set_index("case_id")
    notes = [{"run": "agent-x", "case_id": c["case_id"], "annotator": "alice",
              "verdict": judged.loc[c["case_id"], "verdict"], "evidence": "insufficient",
              "notes": ""} for c in sample["cases"]]
    (run_dir.parent / "annotations" / "alice.jsonl").write_text(
        "\n".join(json.dumps(n) for n in notes) + "\n")
    capsys.readouterr()
    assert cli.main(base + ["judge", "agent-x", "--human", "alice"]) == 0
    out = capsys.readouterr().out
    assert "against alice, 4 answers" in out and "verdict: same in 100%" in out
    assert "per run:" in out and "not annotated yet" not in out and "differ" not in out
    # an answer left out, and one graded otherwise: noted and listed
    other = {**notes[0], "verdict": "wrong_answer" if notes[0]["verdict"] != "wrong_answer"
             else "right_for_weak_reasons", "notes": "the onset is wrong"}
    (run_dir.parent / "annotations" / "alice.jsonl").write_text(
        "\n".join(json.dumps(n) for n in [other, *notes[1:3]]) + "\n")
    assert cli.main(base + ["judge", "agent-x", "--human", "alice"]) == 0
    out = capsys.readouterr().out
    assert "1 of the sample's 4 answers are not annotated yet" in out
    assert "where the verdicts differ (1):" in out and "alice: the onset is wrong" in out
    assert fingerprint() == before


def test_a_judge_with_tools_or_at_a_limit(incident_layout, judged_run, tmp_path, monkeypatch,
                                          capsys):
    run_dir, _, claude = judged_run
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(claude))
    monkeypatch.setenv("FAKE_JUDGE_LOG", str(tmp_path / "judge.jsonl"))
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(run_dir.parent)]
    monkeypatch.setenv("FAKE_JUDGE_MODE", "tools")  # the session had a tool: no judgment
    assert cli.main(base + ["judge", "agent-x"]) == 0
    judgments = load_judgments(run_dir, "judge-sonnet-5-5-medium")
    assert judgments["error"].str.contains("had tools").all()
    assert "4 judgments failed" in capsys.readouterr().err
    monkeypatch.setenv("FAKE_JUDGE_MODE", "limit")
    assert cli.main(base + ["judge", "agent-x"]) == cli.STOPPED


def test_judgment_summaries_and_agreement():
    judgments = pd.DataFrame({
        "case_id": list("abcde"), "error": [None, None, None, None, "JudgeError: x"],
        "verdict": ["right_for_right_reasons", "right_for_weak_reasons", "wrong_answer",
                    "right_for_wrong_reasons", None],
        "answer_right": [True, True, False, True, None],
        "relies_on_prior": [False, False, False, True, None],
        "claims": [4, 2, 3, 1, 0], "unsupported": [0, 1, 3, 1, 0],
        "contradicted": [0, 0, 2, 1, 0], "not_found": [0, 1, 1, 0, 0],
        "cost_usd": [0.02, 0.02, 0.02, 0.02, None]})
    summary = summarize_judgments(judgments, selected=6)  # one more case was never judged
    assert summary["judged"] == 4 and summary["not judged"] == 2
    assert summary["right_for_right_reasons"] == pytest.approx(1 / 6)
    assert summary["wrong_answer"] == pytest.approx(1 / 6)
    assert summary["claims supported"] == pytest.approx(1 - 5 / 10)
    assert summary["with unsupported"] == pytest.approx(3 / 6)
    # a contradicted claim is a hallucination; claims that are only not found, insufficient
    assert summary["hallucinated"] == pytest.approx(2 / 6)  # c and d
    assert summary["insufficient"] == pytest.approx(1 / 6)  # b
    assert summary["claims contradicted"] == pytest.approx(3 / 10)
    assert summary["relies on prior"] == pytest.approx(1 / 6)
    assert summary["verdict agrees"] == 1.0
    assert summary["$/judgment"] == pytest.approx(0.02)

    # kappa: 4 of 5 agree; chance agreement from each rater's label shares
    a = ["x", "x", "y", "y", "x"]
    b = ["x", "x", "y", "x", "x"]
    p_o, p_e = 4 / 5, (3 / 5) * (4 / 5) + (2 / 5) * (1 / 5)
    assert cohen_kappa(a, b) == pytest.approx((p_o - p_e) / (1 - p_e))
    assert cohen_kappa(["x", "x"], ["x", "x"]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])
    assert fault_type("mem") == "memory"  # the truth the judge gets is a fault type


def test_a_stratified_sample_for_people_to_annotate():
    def judged(verdicts):
        return pd.DataFrame({"case_id": [f"c{i}" for i in range(len(verdicts))],
                             "error": [None] * len(verdicts), "verdict": verdicts})
    runs = {"run-a": judged(["right_for_right_reasons"] * 20 + ["right_for_weak_reasons"] * 8
                            + ["wrong_answer"] * 2),
            "run-b": judged(["right_for_weak_reasons"] * 30)}
    sample = annotation_sample(runs, 10)
    assert annotation_sample(runs, 10) == sample  # reproducible
    by_run = pd.DataFrame(sample).groupby("run")["case_id"].count().to_dict()
    assert by_run == {"run-a": 5, "run-b": 5}
    picked = runs["run-a"].set_index("case_id").loc[
        [s["case_id"] for s in sample if s["run"] == "run-a"], "verdict"]
    assert set(picked) == {"right_for_right_reasons", "right_for_weak_reasons", "wrong_answer"}


def test_the_judge_against_people():
    assert [evidence_class(c, f) for c, f in [(1, 0), (0, 2), (0, 0), (2, 3)]] == [
        "hallucinated", "insufficient", "supported", "hallucinated"]
    judged = pd.DataFrame({"run": ["r"] * 5, "case_id": list("abcde"),
                           "verdict": ["right_for_right_reasons", "right_for_right_reasons",
                                       "right_for_weak_reasons", "wrong_answer",
                                       "right_for_wrong_reasons"],
                           "contradicted": [0, 1, 0, 0, 2], "not_found": [0, 0, 1, 0, 0]})
    human = pd.DataFrame({"run": ["r"] * 5, "case_id": list("abcde"),
                          "verdict": ["right_for_right_reasons", "right_for_weak_reasons",
                                      "right_for_weak_reasons", "wrong_answer",
                                      "right_for_wrong_reasons"],
                          "evidence": ["supported", "hallucinated", "insufficient", "supported",
                                       "insufficient"]})
    result = human_agreement(judged, human)
    assert result["answers"] == 5
    assert result["verdict agreement"] == pytest.approx(4 / 5)
    assert result["sound agreement"] == pytest.approx(4 / 5)
    assert result["evidence agreement"] == pytest.approx(4 / 5)
    # the judge called b and e hallucinated; people found only b hallucinated
    assert result["hallucination recall"] == 1.0 and result["hallucination precision"] == 0.5
    assert human_agreement(judged, human.assign(run="other"))["answers"] == 0
    intervals = agreement_intervals(result["pairs"], samples=200)
    lo, hi = intervals["verdict agreement"]
    assert 0 <= lo <= 4 / 5 <= hi <= 1 and set(intervals) == {
        "verdict agreement", "verdict kappa", "sound agreement", "sound kappa"}
    by_run = agreement_by_run(result["pairs"]).set_index("run")
    assert by_run.loc["r", "answers"] == 5 and by_run.loc["r", "same verdict"] == pytest.approx(0.8)
    assert by_run.loc["r", "sound, judge"] == pytest.approx(0.4)
    assert by_run.loc["r", "sound, annotator"] == pytest.approx(0.2)


def test_judgments_before_the_first_one(tmp_path):
    """A judge stopped by a usage limit before its first judgment leaves an empty file."""
    from aiops.evaluation.judge import load_judgments, summarize_judgments

    out = tmp_path / "run" / "judgments" / "judge-x"
    out.mkdir(parents=True)
    (out / "predictions.jsonl").write_text("")
    judgments = load_judgments(tmp_path / "run", "judge-x")
    assert judgments.empty and "case_id" in judgments.columns
    assert summarize_judgments(judgments[judgments["case_id"].isin({"a"})], 5)["judged"] == 0
