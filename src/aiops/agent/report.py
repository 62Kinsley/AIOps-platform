"""Diagnostic reports: after the investigation, an incident report an on-call engineer can act on.

The reporter is a stage after the agent, not a judge: it sees what the agent saw (its tool
calls with what they returned, its notes, its answer) and never the ground truth. In a
``claude -p`` session without tools it does two things:

1. **Verifies the evidence.** It breaks the agent's evidence into claims and checks each
   against the tool outputs: supported, contradicted, or not found. The report rests on the
   supported claims; a root cause that only contradicted claims back gets low confidence.
2. **Writes the report**: a summary, the root cause and fault type with a confidence, a
   timeline of onsets, the services affected, the evidence with the calls it comes from,
   the candidates ruled out, remediation steps (contain, find the cause, fix) with their
   risk, and how to verify the fix.

With ``runbook=True`` (the default) the reporter also gets the runbook of the fault type the
agent named, whose *Remediation* section it adapts; without it, the remediation comes from
the model's own knowledge. Comparing the two measures what the runbooks add to the
report's actionability (:mod:`aiops.evaluation.report_judge` grades it).

Reports go to ``runs/<run>/reports/<reporter>/``, recorded like a run (one JSON line per
case), so they resume and never touch the run's predictions or transcripts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from aiops.agent.claude_code import (_child_env, find_claude, parse_tool_free,
                                     tool_free_command)
from aiops.agent.prompt import FAULTS
from aiops.agent.transcripts import read_steps
from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindCase
from aiops.evaluation.runner import Prediction, load_predictions
from aiops.knowledge.runbooks import RUNBOOK_OF_FAULT, RunbookIndex

REPORTS_DIR = "reports"
DEFAULT_REPORTER = "claude-sonnet-5-5"
MAX_OUTPUT_CHARS = 12000  # of one tool output, as the judge reads them

REPORT_PROMPT = """\
You write the incident report of an investigation into one incident of a microservice system. \
You get the investigator's answer and every tool call it made, with what the tool returned. You \
have no tools and no other information: the report must rest on these outputs.

1. Check the evidence. Break the investigator's evidence into its factual claims (numbers, \
onsets, which service changed, log messages, call latencies). Find each one in the tool \
outputs: "supported" when an output shows it (numbers within rounding), "contradicted" when an \
output shows otherwise, "not_found" when no output shows it. Name the calls (by number) that \
bear on it.
2. Write the report from the supported claims. Keep the investigator's root cause and fault \
type unless the outputs contradict them; then say so in the summary. Confidence: "high" when \
supported claims single out the root cause and its fault type and rule out the alternatives; \
"medium" when the root cause is supported but its fault type or an alternative is still open; \
"low" otherwise.
3. Timeline: the changes, earliest first, with their onsets from the outputs (seconds \
relative to the alert, negative before it).
4. Impact: the services that show symptoms, and which symptoms.
5. Ruled out: the candidates the investigation set aside, and why.
6. Remediation: concrete steps an on-call engineer can take now, in order: contain the \
impact, find the cause, fix it. Name the service and the resource. Prefer quick, reversible \
steps first, and mark each step's risk. If a runbook is given below, base the steps on its \
Remediation section, adapted to this incident.
7. Verification: what to watch in the telemetry to confirm that the fix worked."""

_TEXT = {"type": "string"}


def _array(properties: dict, required: list[str]) -> dict:
    return {"type": "array", "items": {"type": "object", "properties": properties,
                                       "required": required, "additionalProperties": False}}


REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": _TEXT,
        "root_cause": {
            "type": "object",
            "properties": {"service": _TEXT, "fault_type": {"type": "string", "enum": FAULTS},
                           "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                           "confidence_reason": _TEXT},
            "required": ["service", "fault_type", "confidence", "confidence_reason"],
            "additionalProperties": False},
        "timeline": _array({"t_s": {"type": "number"}, "service": _TEXT, "event": _TEXT},
                           ["t_s", "service", "event"]),
        "impact": _array({"service": _TEXT, "symptom": _TEXT}, ["service", "symptom"]),
        "evidence": _array({"claim": _TEXT, "calls": {"type": "array", "items": {"type": "integer"}},
                            "check": {"type": "string",
                                      "enum": ["supported", "contradicted", "not_found"]},
                            "note": _TEXT}, ["claim", "calls", "check", "note"]),
        "ruled_out": _array({"service": _TEXT, "reason": _TEXT}, ["service", "reason"]),
        "remediation": _array({"action": _TEXT, "why": _TEXT,
                               "risk": {"type": "string", "enum": ["low", "medium", "high"]}},
                              ["action", "why", "risk"]),
        "verification": {"type": "array", "items": _TEXT},
    },
    "required": ["summary", "root_cause", "timeline", "impact", "evidence", "ruled_out",
                 "remediation", "verification"],
    "additionalProperties": False,
}
REPORT_VERSION = hashlib.sha256(
    (REPORT_PROMPT + json.dumps(REPORT_SCHEMA, sort_keys=True)).encode()).hexdigest()[:8]


class ReportError(RuntimeError):
    """The reporter's session failed, or did not run under the isolation it must have."""


def render(case: BlindCase, prediction: dict, steps: list[dict], runbook_text: str | None) -> str:
    """What the reporter reads: the case, the answer, the investigation, and the runbook."""
    info = prediction.get("info") or {}
    causes = info.get("root_causes") or [{"service": s, "metric": "unknown"}
                                         for s in prediction.get("services") or []]
    lines = [f"# The incident", f"Case {case.public_id} of {case.system}. The alert fired at "
             "t = 0 s.", "", "# The investigator's answer", "Ranked root-cause candidates:"]
    lines += [f"{i}. {c['service']} (metric: {c.get('metric', 'unknown')})"
              for i, c in enumerate(causes, 1)]
    lines += [f"Fault type named: {info.get('fault') or 'none'}",
              f"Evidence: {info.get('evidence') or '(none)'}", "", "# The investigation"]
    calls = [s for s in steps if s["kind"] == "call"]
    lines.append(f"{len(calls)} tool calls, in order, each with what the tool returned.")
    number = 0
    for step in steps:
        if step["kind"] == "note":
            lines += ["", f"The investigator wrote: {step['output']}"]
        elif step["kind"] == "call":
            number += 1
            name = str(step["tool"]).rsplit("__", 1)[-1]
            args = ", ".join(f"{k}={v}" for k, v in (step.get("input") or {}).items())
            output = step.get("output") or "(no result)"
            if len(output) > MAX_OUTPUT_CHARS:
                output = output[:MAX_OUTPUT_CHARS] + f" ... [cut: {len(output)} characters in all]"
            lines += ["", f"## Call {number}: {name}({args})",
                      "Refused or failed:" if step.get("is_error") else "Returned:", output]
    if runbook_text:
        lines += ["", "# Runbook of the fault type named", runbook_text]
    return "\n".join(lines) + "\n"


class Reporter:
    """Writes the reports of one run's answers: ``rank(case)`` returns the report as a
    Prediction's info, so that :func:`aiops.evaluation.runner.run_method` runs it."""

    def __init__(self, layout: DataLayout, run_dir: Path, *, model: str = DEFAULT_REPORTER,
                 effort: str | None = "medium", runbook: bool = True, timeout_s: float = 600.0,
                 claude_bin: str | None = None):
        self.layout, self.run_dir = layout, Path(run_dir)
        self.model, self.effort, self.runbook, self.timeout_s = model, effort, runbook, timeout_s
        self.claude_bin = claude_bin or find_claude()
        self.predictions = {r["case_id"]: r for r in
                            load_predictions(self.run_dir).to_dict("records")}
        self.runbooks = RunbookIndex.load()
        self.name = (f"report-{model.removeprefix('claude-')}" + (f"-{effort}" if effort else "")
                     + ("" if runbook else "-no-runbook"))
        self.params = {"reported": self.run_dir.name, "model": model, "effort": effort,
                       "prompt": REPORT_VERSION, "runbook": runbook}

    def reportable(self, case_ids: Iterable[str]) -> list[str]:
        """The cases with an answer to report on: predicted without error, with a transcript."""
        return [c for c in case_ids if c in self.predictions
                and pd.isna(self.predictions[c]["error"])
                and (self.run_dir / "transcripts" / f"{c}.jsonl").is_file()]

    def runbook_text(self, prediction: dict) -> str | None:
        fault = (prediction.get("info") or {}).get("fault")
        runbook = self.runbooks.get(RUNBOOK_OF_FAULT.get(fault, "")) if self.runbook else None
        return None if runbook is None else f"## {runbook.title}\n\n{runbook.body}"

    def report_input(self, case: BlindCase) -> str:
        prediction = self.predictions[case.case_id]
        steps = read_steps((self.run_dir / "transcripts" / f"{case.case_id}.jsonl").read_text())
        return render(case, prediction, steps, self.runbook_text(prediction))

    def rank(self, case: BlindCase) -> Prediction:
        text = self.report_input(case)
        with tempfile.TemporaryDirectory(prefix="aiops-report-") as tmp:
            work = Path(tmp) / "work"  # an empty working directory
            work.mkdir()
            proc = subprocess.run(self.command(), cwd=work, env=_child_env(), input=text,
                                  capture_output=True, text=True, timeout=self.timeout_s)
        report, usage = parse_tool_free(proc.stdout, stderr=proc.stderr, model=self.model,
                                        who="the reporter", error=ReportError)
        if not report or set(REPORT_SCHEMA["required"]) - set(report):
            raise ReportError("the report is incomplete: " + str(usage["result"])[:300])
        return Prediction(services=[], info={"report": report, "input_chars": len(text),
                                             **{k: usage[k] for k in ("cost_usd", "duration_s",
                                                                      "tokens")}})

    def command(self) -> list[str]:
        return tool_free_command(self.claude_bin, self.model, self.effort, REPORT_PROMPT,
                                 REPORT_SCHEMA)


def load_reports(run_dir: Path, reporter: str) -> dict[str, dict]:
    """The reports of a run by case id (those that succeeded)."""
    path = Path(run_dir) / REPORTS_DIR / reporter
    if not (path / "predictions.jsonl").is_file():
        return {}
    frame = load_predictions(path)
    return {r["case_id"]: r["info"]["report"] for r in frame.to_dict("records")
            if pd.isna(r["error"]) and isinstance(r["info"], dict) and "report" in r["info"]}


MARK = {"supported": "✓", "contradicted": "✗", "not_found": "?"}


def markdown(report: dict[str, Any], case_id: str) -> str:
    """A report as Markdown, for people."""
    rc = report["root_cause"]
    lines = [f"# Incident report: {case_id}", "",
             f"**Root cause:** {rc['service']}, {rc['fault_type']} fault "
             f"(confidence {rc['confidence']}: {rc['confidence_reason']})", "", report["summary"],
             "", "## Timeline", "", "| t (s) | Service | Event |", "|---:|---|---|"]
    lines += [f"| {e['t_s']:g} | {e['service']} | {e['event']} |" for e in report["timeline"]]
    lines += ["", "## Impact", ""] + [f"- **{i['service']}**: {i['symptom']}"
                                      for i in report["impact"]]
    lines += ["", "## Evidence", ""]
    lines += [f"- {MARK[e['check']]} {e['claim']}"
              + (f" (calls {', '.join(map(str, e['calls']))})" if e["calls"] else "")
              + (f": {e['note']}" if e["check"] != "supported" and e["note"] else "")
              for e in report["evidence"]]
    lines += ["", "## Ruled out", ""] + [f"- **{r['service']}**: {r['reason']}"
                                         for r in report["ruled_out"]]
    lines += ["", "## Remediation", ""] + [f"{n}. **{s['action']}** {s['why']} (risk: {s['risk']})"
                                           for n, s in enumerate(report["remediation"], 1)]
    lines += ["", "## Verification", ""] + [f"- {v}" for v in report["verification"]]
    return "\n".join(lines) + "\n"
