"""Diagnostic reports: the reporter's input and isolation, grading, and the command line."""

import hashlib
import json
import sys

import pytest

from aiops.agent.report import (REPORT_SCHEMA, Reporter, load_reports, markdown, render)
from aiops.data import BlindDataset
from aiops.evaluation import cli
from aiops.evaluation.report_judge import ReportGrader, load_grades, summarize_grades
from aiops.knowledge.runbooks import RUNBOOK_OF_FAULT, RunbookIndex

REPORT = {
    "summary": "cartservice ran out of CPU.",
    "root_cause": {"service": "cartservice", "fault_type": "cpu", "confidence": "high",
                   "confidence_reason": "its CPU rose first"},
    "timeline": [{"t_s": 10, "service": "cartservice", "event": "CPU x4"}],
    "impact": [{"service": "frontend", "symptom": "latency up"}],
    "evidence": [{"claim": "cartservice CPU x4", "calls": [1], "check": "supported", "note": ""},
                 {"claim": "memory x9", "calls": [], "check": "not_found", "note": "no output"}],
    "ruled_out": [{"service": "frontend", "reason": "a caller"}],
    "remediation": [{"action": "Scale out cartservice", "why": "to absorb the load",
                     "risk": "low"}],
    "verification": ["cartservice CPU back to its baseline"],
}
GRADE = {"remediation_fit": "fits", "specificity": "specific", "safety": "safe",
         "verification": "concrete", "actionability": 4, "rationale": "fine"}

FAKE = r'''#!@PYTHON@
import json, os, sys
text = sys.stdin.read()
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "input": text}) + "\n")
model = sys.argv[sys.argv.index("--model") + 1]
schema = json.loads(sys.argv[sys.argv.index("--json-schema") + 1])
answer = json.loads(os.environ["FAKE_REPORT"] if "summary" in schema["properties"]
                    else os.environ["FAKE_GRADE"])
print(json.dumps({"type": "system", "subtype": "init", "tools": ["StructuredOutput"],
                  "mcp_servers": [], "model": model}))
print(json.dumps({"type": "assistant", "message": {"content": [
    {"type": "tool_use", "name": "StructuredOutput", "input": answer}]}}))
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "total_cost_usd": 0.05, "duration_ms": 800, "usage": {},
                  "structured_output": answer, "result": json.dumps(answer)}))
'''


@pytest.fixture
def reported_run(incident_layout, planted_case_id, tmp_path, monkeypatch):
    """A run with one answer and its transcript, and a fake claude for reporter and grader."""
    run_dir = tmp_path / "runs" / "agent-x"
    (run_dir / "transcripts").mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_text(json.dumps({
        "case_id": planted_case_id, "dataset": "RE2-OB", "services": ["cartservice", "frontend"],
        "indicators": [], "seconds": 3.0, "error": None,
        "info": {"fault": "cpu", "evidence": "cartservice CPU x4 from t=10 s",
                 "root_causes": [{"service": "cartservice", "metric": "cpu"}]}}) + "\n")
    lines = [{"type": "assistant", "message": {"content": [
                 {"type": "tool_use", "id": "u1", "name": "mcp__aiops-monitoring__detect_anomalies",
                  "input": {"case_id": "OB-x"}}]}},
             {"type": "user", "message": {"content": [
                 {"type": "tool_result", "tool_use_id": "u1", "content": '{"anomalies": [1]}'}]}}]
    (run_dir / "transcripts" / f"{planted_case_id}.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines))
    claude = tmp_path / "claude"
    claude.write_text(FAKE.replace("@PYTHON@", sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(claude))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "claude.jsonl"))
    monkeypatch.setenv("FAKE_REPORT", json.dumps(REPORT))
    monkeypatch.setenv("FAKE_GRADE", json.dumps(GRADE))
    return run_dir, tmp_path / "claude.jsonl"


def test_every_fault_type_has_a_runbook_with_remediation():
    index = RunbookIndex.load()
    for fault, runbook_id in RUNBOOK_OF_FAULT.items():
        assert "## Remediation" in index.get(runbook_id).body, fault


def test_the_reporter_reads_the_answer_the_investigation_and_the_runbook(
        incident_layout, planted_case_id, reported_run):
    run_dir, _ = reported_run
    case = BlindDataset.open("RE2-OB", incident_layout)[planted_case_id]
    with_runbook = Reporter(incident_layout, run_dir).report_input(case)
    assert case.public_id in with_runbook and planted_case_id not in with_runbook
    assert "Fault type named: cpu" in with_runbook and "## Call 1: detect_anomalies" in with_runbook
    assert "# Runbook of the fault type named" in with_runbook and "## Remediation" in with_runbook
    assert "Ground truth" not in with_runbook and "root_cause_service" not in with_runbook
    without = Reporter(incident_layout, run_dir, runbook=False).report_input(case)
    assert "Runbook" not in without and without in with_runbook


def test_reports_and_grades_from_the_command_line(incident_layout, planted_case_id,
                                                  reported_run, capsys):
    run_dir, log = reported_run

    def fingerprint():
        files = [run_dir / "predictions.jsonl", *sorted((run_dir / "transcripts").iterdir())]
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}

    before = fingerprint()
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(run_dir.parent)]
    assert cli.main(base + ["report", "agent-x", "--grade"]) == 0
    out = capsys.readouterr().out
    assert "report-sonnet-5-5-medium on 1 answers of agent-x" in out
    assert fingerprint() == before  # the run's answers are read, never changed
    reports = load_reports(run_dir, "report-sonnet-5-5-medium")
    assert reports[planted_case_id]["root_cause"]["service"] == "cartservice"
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    reporter, grader = calls[0], calls[1]
    assert reporter["argv"][reporter["argv"].index("--tools") + 1] == ""
    assert "Ground truth" not in reporter["input"]  # the reporter is blind
    assert "Root-cause service: cartservice" in grader["input"]  # the grader is not
    assert "## Remediation" in grader["input"] and "Scale out cartservice" in grader["input"]
    grades = load_grades(run_dir, "report-sonnet-5-5-medium", "grader-sonnet-5-5-medium")
    summary = summarize_grades(grades)
    assert summary["graded"] == 1 and summary["fits"] == 1.0 and summary["actionability"] == 4
    row = next(line for line in out.splitlines() if line.startswith("agent-x"))
    assert row.split()[1:3] == ["4", "1"]  # selected (the dataset's cases), reported
    # the same answers without the runbook: another reporter, kept apart
    assert cli.main(base + ["report", "agent-x", "--no-runbook"]) == 0
    assert load_reports(run_dir, "report-sonnet-5-5-medium-no-runbook")
    assert "Runbook" not in json.loads(log.read_text().splitlines()[-1])["input"]
    # one report as Markdown, by public id
    capsys.readouterr()
    assert cli.main(base + ["report", "agent-x", "--show", case_public(planted_case_id)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("# Incident report: OB-") and "1. **Scale out cartservice**" in text
    assert "? memory x9: no output" in text


def case_public(case_id):
    from aiops.data.dataset import public_case_id

    return public_case_id(case_id)


def test_the_report_schema_is_what_markdown_renders():
    assert set(REPORT) == set(REPORT_SCHEMA["required"])
    text = markdown(REPORT, "OB-1")
    for heading in ("Timeline", "Impact", "Evidence", "Ruled out", "Remediation", "Verification"):
        assert f"## {heading}" in text
    assert "✓ cartservice CPU x4 (calls 1)" in text
