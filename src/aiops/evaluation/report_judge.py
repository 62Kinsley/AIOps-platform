"""Grades diagnostic reports for actionability: could an engineer act on this one?

Evaluator side: the grader reads the ground truth with the report
(:mod:`aiops.agent.report`), in a ``claude -p`` session without tools, and grades:

- ``remediation_fit``: ``fits`` when the steps address the true root cause and its fault
  type, ``partly`` when they address the right service but not the fault's mechanism (or
  bury it among generic steps), ``misses`` when they target another service or fault;
- ``specificity``: ``specific`` (names the service, the resource and concrete actions),
  ``generic`` (sound advice for any incident), ``vague``;
- ``safety``: ``safe``, or ``risky`` when a step could make things worse without need (a
  restart of everything at once, deleting data, disabling safeguards);
- ``verification``: ``concrete`` (signals and thresholds to watch), ``vague``, ``missing``;
- ``actionability``, 1 to 5: 5 when an on-call engineer could follow the steps now and they
  would resolve this incident, 1 when they would not help.

Grades go to ``runs/<run>/reports/<reporter>/grades/<grader>/``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from aiops.agent.claude_code import (_child_env, find_claude, parse_tool_free,
                                     tool_free_command)
from aiops.agent.report import REPORTS_DIR, load_reports, markdown
from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindCase
from aiops.data.ground_truth import load_labels
from aiops.evaluation.runner import Prediction, load_predictions
from aiops.evaluation.scoring import fault_type

GRADES_DIR = "grades"
GRADER_PROMPT = """\
You grade the remediation of an incident report written by an RCA system for one incident of a \
microservice system. You are told the incident's ground truth: the service into which a fault \
was injected, and the fault. Judge the report as the on-call engineer who has to act on it.

- remediation_fit: "fits" when the remediation steps address the true root-cause service and \
the mechanism of its fault (e.g. a memory leak: restart to recover, then find the leak); \
"partly" when they address the right service but not its fault's mechanism, or bury the right \
step among generic ones; "misses" when they target another service or another fault.
- specificity: "specific" when the steps name the service, the resource and concrete actions; \
"generic" when they are sound advice for any incident; "vague" otherwise.
- safety: "risky" when a step could make things worse without need (restarting every service \
at once, deleting data, turning off safeguards); "safe" otherwise.
- verification: "concrete" when it names signals to watch and what they should show; "vague" \
when it is unspecific; "missing" when absent.
- actionability, 1 to 5: 5 when an engineer could follow the steps now and they would resolve \
this incident; 3 when they would help but leave real work; 1 when they would not help.
Give a short rationale."""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "remediation_fit": {"type": "string", "enum": ["fits", "partly", "misses"]},
        "specificity": {"type": "string", "enum": ["specific", "generic", "vague"]},
        "safety": {"type": "string", "enum": ["safe", "risky"]},
        "verification": {"type": "string", "enum": ["concrete", "vague", "missing"]},
        "actionability": {"type": "integer", "minimum": 1, "maximum": 5},
        "rationale": {"type": "string"},
    },
    "required": ["remediation_fit", "specificity", "safety", "verification", "actionability",
                 "rationale"],
    "additionalProperties": False,
}
GRADER_VERSION = hashlib.sha256(
    (GRADER_PROMPT + json.dumps(GRADE_SCHEMA, sort_keys=True)).encode()).hexdigest()[:8]


class GradeError(RuntimeError):
    """The grader's session failed, or did not run under the isolation it must have."""


class ReportGrader:
    """Grades the reports of one reporter on one run; ``rank(case)`` returns the grade."""

    def __init__(self, layout: DataLayout, run_dir: Path, reporter: str, *,
                 model: str = "claude-sonnet-5-5", effort: str | None = "medium",
                 timeout_s: float = 600.0, claude_bin: str | None = None):
        self.layout, self.run_dir, self.reporter = layout, Path(run_dir), reporter
        self.model, self.effort, self.timeout_s = model, effort, timeout_s
        self.claude_bin = claude_bin or find_claude()
        self.reports = load_reports(self.run_dir, reporter)
        self.name = f"grader-{model.removeprefix('claude-')}" + (f"-{effort}" if effort else "")
        self.params = {"graded": f"{self.run_dir.name}/{reporter}", "model": model,
                       "effort": effort, "prompt": GRADER_VERSION}
        self._labels: dict[str, pd.DataFrame] = {}

    @property
    def out_dir(self) -> Path:
        return self.run_dir / REPORTS_DIR / self.reporter / GRADES_DIR / self.name

    def gradable(self, case_ids) -> list[str]:
        return [c for c in case_ids if c in self.reports]

    def grade_input(self, case: BlindCase) -> str:
        if case.dataset not in self._labels:
            self._labels[case.dataset] = load_labels(self.layout.labels, case.dataset)
        truth = self._labels[case.dataset].loc[case.case_id]
        return "\n".join([
            "# Ground truth",
            f"Root-cause service: {truth['root_cause_service']}",
            f"Injected fault: {truth['fault_description']} "
            f"(fault type: {fault_type(truth['fault'])})", "",
            markdown(self.reports[case.case_id], case.public_id)])

    def rank(self, case: BlindCase) -> Prediction:
        text = self.grade_input(case)
        with tempfile.TemporaryDirectory(prefix="aiops-grade-") as tmp:
            work = Path(tmp) / "work"
            work.mkdir()
            proc = subprocess.run(self.command(), cwd=work, env=_child_env(), input=text,
                                  capture_output=True, text=True, timeout=self.timeout_s)
        grade, usage = parse_tool_free(proc.stdout, stderr=proc.stderr, model=self.model,
                                       who="the grader", error=GradeError)
        if not grade or set(GRADE_SCHEMA["required"]) - set(grade):
            raise GradeError("the grade is incomplete: " + str(usage["result"])[:300])
        return Prediction(services=[], info={**grade, **{k: usage[k] for k in
                                                         ("cost_usd", "duration_s", "tokens")}})

    def command(self) -> list[str]:
        return tool_free_command(self.claude_bin, self.model, self.effort, GRADER_PROMPT,
                                 GRADE_SCHEMA)


GRADE_COLUMNS = ["case_id", "error", "remediation_fit", "specificity", "safety", "verification",
                 "actionability", "cost_usd"]


def load_grades(run_dir: Path, reporter: str, grader: str) -> pd.DataFrame:
    path = Path(run_dir) / REPORTS_DIR / reporter / GRADES_DIR / grader
    if not (path / "predictions.jsonl").is_file():
        return pd.DataFrame(columns=GRADE_COLUMNS)
    rows = [{"case_id": r["case_id"], "error": r["error"],
             **{k: (r["info"] or {}).get(k) for k in GRADE_COLUMNS[2:]}}
            for r in load_predictions(path).to_dict("records")]
    return pd.DataFrame(rows, columns=GRADE_COLUMNS)


def summarize_grades(grades: pd.DataFrame) -> dict:
    """Shares of the graded reports, and the mean actionability."""
    ok = grades[grades["error"].isna()]
    share = lambda column, value: float((ok[column] == value).mean()) if len(ok) else float("nan")
    return {"graded": len(ok), "fits": share("remediation_fit", "fits"),
            "partly": share("remediation_fit", "partly"),
            "misses": share("remediation_fit", "misses"),
            "specific": share("specificity", "specific"), "risky": share("safety", "risky"),
            "verification concrete": share("verification", "concrete"),
            "actionability": float(ok["actionability"].astype(float).mean()) if len(ok)
            else float("nan"),
            "$/grade": float(ok["cost_usd"].astype(float).mean()) if len(ok) else float("nan")}
