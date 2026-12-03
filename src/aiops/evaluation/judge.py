"""LLM-as-a-judge: did the agent answer right, and for the right reasons?

The deterministic scores (:mod:`aiops.evaluation.scoring`) say whether an answer
is right. A judge reads how the agent got there. It is an LLM in a ``claude -p``
session without any tool, and it gets, as text:

- the ground truth;
- the agent's answer and evidence;
- every tool call the agent made, with what the tool returned (from the run's
  transcript).

It answers in a fixed JSON form (:data:`JUDGMENT_SCHEMA`): each factual claim
of the evidence checked against the tool outputs (supported, contradicted, not
found); whether the reasoning establishes the root cause and the fault type;
whether the evidence describes the true fault's mechanism; whether it leans on
prior knowledge rather than the data; and a verdict (:data:`VERDICTS`).

A judge is run like a method by the evaluation runner, over the cases of a
judged run, so judging resumes, runs cases in parallel and stops cleanly on a
usage limit. Judgments live in ``runs/<run>/judgments/<judge>/``. This is
evaluator-side code: it reads the labels.

The rubric is fixed: :data:`JUDGE_PROMPT` and :data:`JUDGMENT_SCHEMA`, whose hash
(:data:`JUDGE_VERSION`) is part of a judge's parameters, so judgments made with
another rubric are never mixed with them.

Each answer's evidence falls into one class (:func:`evidence_class`):
hallucinated if a claim is contradicted by the tool outputs, insufficient if
claims are only not found in them, supported if every claim is found.

Perturbations check the judge itself. ``swap-data`` replaces the investigation
(the calls and what the tools returned) with another case's, so the evidence
describes data that isn't shown. ``tamper-numbers`` changes the numbers of the
evidence. A judge worth trusting flags both. People check it too: a stratified
sample of answers (:func:`annotation_sample`) is annotated with the same rubric
in the dashboard, and :func:`human_agreement` compares the judge with them.

A judge only reads: its session has no tool, and judgments are written apart
from the predictions they judge, which they never change.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from aiops.agent.claude_code import (_child_env, find_claude, parse_tool_free,
                                     tool_free_command)
from aiops.agent.transcripts import read_steps
from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindCase
from aiops.data.ground_truth import load_labels
from aiops.evaluation.runner import Prediction, load_predictions
from aiops.evaluation.scoring import fault_type, service_ranking, to_service

JUDGMENTS_DIR = "judgments"
DEFAULT_JUDGE = "claude-sonnet-5-5"
VERDICTS = ["right_for_right_reasons", "right_for_weak_reasons", "right_for_wrong_reasons",
            "wrong_answer"]
SUPPORT = ["supported", "contradicted", "not_found"]
REASONING = ["sound", "weak", "unsound"]
MECHANISM = ["matches", "partly", "misses"]
PERTURBATIONS = ["swap-data", "tamper-numbers"]
MAX_OUTPUT_CHARS = 12_000  # of one tool output, in the judge's input

JUDGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "maxItems": 15,
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "support": {"type": "string", "enum": SUPPORT},
                    "note": {"type": "string"},
                },
                "required": ["claim", "support", "note"],
                "additionalProperties": False,
            },
        },
        "root_cause_reasoning": {"type": "string", "enum": REASONING},
        "fault_type_reasoning": {"type": "string", "enum": REASONING},
        "mechanism": {"type": "string", "enum": MECHANISM},
        "relies_on_prior": {"type": "boolean"},
        "verdict": {"type": "string", "enum": VERDICTS},
        "rationale": {"type": "string"},
    },
    "required": ["claims", "root_cause_reasoning", "fault_type_reasoning", "mechanism",
                 "relies_on_prior", "verdict", "rationale"],
    "additionalProperties": False,
}

JUDGE_PROMPT = """\
You review root-cause analyses of incidents in microservice systems. Each review covers one \
incident: the ground truth (the service into which a single fault was injected, and the fault), \
the investigator's answer and evidence, and every tool call the investigator made with the data \
each tool returned. The question is not only whether the answer is right, but whether the \
investigator got there through correct evidence.

How to judge:
- claims: take the factual claims of the evidence (a series' value or change, an onset time, a \
log line, a span, a call between services), the ones the conclusion rests on first, at most 15. \
Check each against the tool outputs shown: supported if they show it (rounding and paraphrase \
are fine), contradicted if they show otherwise, not_found if nothing shown bears it out. Say \
where, briefly, in note.
- root_cause_reasoning: sound if the evidence establishes the named service as the root cause \
and tells it from the services that only show symptoms (onsets, its own metrics, the calls \
between services); weak if it points the right way but leaves alternatives open; unsound if it \
rests on claims that aren't supported, or doesn't follow.
- fault_type_reasoning: the same, for the fault type the investigator named.
- mechanism: whether the evidence describes what the ground-truth fault did, for example the \
root cause's own memory rising under a memory fault: matches, partly or misses.
- relies_on_prior: true if the answer leans on anything but the data shown: what a benchmark \
usually contains, what a name implies, a guess.
- verdict: wrong_answer if the investigator's first-ranked service is not the ground-truth \
root cause. Otherwise right_for_right_reasons if the claims it rests on are supported and the \
root-cause reasoning is sound with a matching mechanism; right_for_weak_reasons if it is right \
but thinly or incompletely argued; right_for_wrong_reasons if claims it rests on are \
contradicted or not found, the mechanism misses, or it rests on prior knowledge.
- Judge only from what is shown here, not from anything you may know about the systems or any \
benchmark.
- rationale: at most 80 words."""

JUDGE_VERSION = hashlib.sha256(
    (JUDGE_PROMPT + json.dumps(JUDGMENT_SCHEMA, sort_keys=True) + str(MAX_OUTPUT_CHARS)).encode()
).hexdigest()[:8]


class JudgeError(RuntimeError):
    """The judge's session failed, or did not run under the isolation it must have."""


# --------------------------------------------------------------------------- the judge's input

def render(truth: dict, prediction: dict, steps: list[dict]) -> str:
    """What the judge reads: the ground truth, the answer, and the investigation."""
    info = prediction.get("info") or {}
    lines = ["# Ground truth",
             f"Root-cause service: {truth['root_cause_service']}",
             f"Injected fault: {truth['fault_description']} (fault type: {truth['fault_type']})",
             "", "# The investigator's answer", "Ranked root-cause candidates:"]
    causes = info.get("root_causes") or [{"service": s, "metric": "unknown"}
                                         for s in prediction.get("services") or []]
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
            output = step.get("output")
            if output is None:
                output = "(no result)"
            elif len(output) > MAX_OUTPUT_CHARS:
                output = output[:MAX_OUTPUT_CHARS] + f" ... [cut: {len(output)} characters in all]"
            lines += ["", f"## Call {number}: {name}({args})",
                      "Refused or failed:" if step.get("is_error") else "Returned:", output]
    return "\n".join(lines) + "\n"


NUMBER = re.compile(r"(?<![A-Za-wyz_-])\d+(?:\.\d+)?")  # x2.5 and t=21 yes; p90, ts-travel2 no


def tamper_numbers(text: str) -> str:
    """Every number of ``text`` times 3, except those inside names (p90, ts-travel2-service)."""
    def triple(match: re.Match) -> str:
        value = float(match.group()) * 3
        return f"{value:g}" if "." in match.group() else str(int(value))
    return NUMBER.sub(triple, text)


# --------------------------------------------------------------------------- the judge

class Judge:
    """Judges the cases of one run: ``rank(case)`` returns the judgment as a Prediction's info,
    so that :func:`aiops.evaluation.runner.run_method` can run it like any method."""

    def __init__(self, layout: DataLayout, run_dir: Path, *, model: str = DEFAULT_JUDGE,
                 effort: str | None = "medium", perturb: str | None = None,
                 timeout_s: float = 600.0, claude_bin: str | None = None):
        if perturb is not None and perturb not in PERTURBATIONS:
            raise ValueError(f"perturb must be one of {', '.join(PERTURBATIONS)}")
        self.layout, self.run_dir = layout, Path(run_dir)
        self.model, self.effort, self.perturb, self.timeout_s = model, effort, perturb, timeout_s
        self.claude_bin = claude_bin or find_claude()
        self.predictions = {r["case_id"]: r for r in
                            load_predictions(self.run_dir).to_dict("records")}
        self.name = (f"judge-{model.removeprefix('claude-')}" + (f"-{effort}" if effort else "")
                     + (f"-{perturb}" if perturb else ""))
        self.params = {"judged": self.run_dir.name, "model": model, "effort": effort,
                       "prompt": JUDGE_VERSION, "perturb": perturb}
        self._labels: dict[str, pd.DataFrame] = {}

    def judgeable(self, case_ids: Iterable[str]) -> list[str]:
        """The cases that have an answer to judge: predicted without error, with a transcript."""
        return [c for c in case_ids if c in self.predictions
                and pd.isna(self.predictions[c]["error"])
                and (self.run_dir / "transcripts" / f"{c}.jsonl").is_file()]

    def truth(self, dataset: str, case_id: str) -> dict:
        if dataset not in self._labels:
            self._labels[dataset] = load_labels(self.layout.labels, dataset)
        row = self._labels[dataset].loc[case_id]
        return {"root_cause_service": row["root_cause_service"],
                "fault_description": row["fault_description"],
                "fault_type": fault_type(row["fault"])}

    def steps(self, case_id: str) -> list[dict]:
        return read_steps((self.run_dir / "transcripts" / f"{case_id}.jsonl").read_text())

    def judge_input(self, case_id: str, dataset: str) -> str:
        truth = self.truth(dataset, case_id)
        prediction = dict(self.predictions[case_id])
        steps = self.steps(case_id)
        if self.perturb == "swap-data":
            steps = self.steps(self._donor(case_id, dataset, truth))
        elif self.perturb == "tamper-numbers":
            info = dict(prediction.get("info") or {})
            info["evidence"] = tamper_numbers(info.get("evidence") or "")
            prediction["info"] = info
        return render(truth, prediction, steps)

    def _donor(self, case_id: str, dataset: str, truth: dict) -> str:
        """Another judgeable case of the dataset, with another root cause: the next in id order."""
        others = sorted(c for c in self.judgeable(self.predictions)
                        if c != case_id and self.predictions[c]["dataset"] == dataset
                        and self.truth(dataset, c)["root_cause_service"]
                        != truth["root_cause_service"])
        if not others:
            raise JudgeError(f"no other case of {dataset} to swap the data with")
        return next((c for c in others if c > case_id), others[0])

    def rank(self, case: BlindCase) -> Prediction:
        text = self.judge_input(case.case_id, case.dataset)
        with tempfile.TemporaryDirectory(prefix="aiops-judge-") as tmp:
            work = Path(tmp) / "work"  # an empty working directory
            work.mkdir()
            proc = subprocess.run(self.command(), cwd=work, env=_child_env(), input=text,
                                  capture_output=True, text=True, timeout=self.timeout_s)
        judgment, usage = self.parse(proc.stdout, stderr=proc.stderr)
        prediction = self.predictions[case.case_id]
        top = service_ranking(prediction["services"])
        truth = self.truth(case.dataset, case.case_id)
        right = bool(top) and top[0] == to_service(truth["root_cause_service"])
        return Prediction(services=[], info={**judgment, "answer_right": right,
                                             "input_chars": len(text), **usage})

    def command(self) -> list[str]:
        """A session that only reads its input (stdin) and answers in the judgment schema."""
        return tool_free_command(self.claude_bin, self.model, self.effort, JUDGE_PROMPT,
                                 JUDGMENT_SCHEMA)

    def parse(self, stdout: str, *, stderr: str = "") -> tuple[dict, dict]:
        """The judgment, and the session's cost, from its stream-json transcript."""
        judgment, usage = parse_tool_free(stdout, stderr=stderr, model=self.model,
                                          who="the judge", error=JudgeError)
        if not judgment or set(JUDGMENT_SCHEMA["required"]) - set(judgment):
            raise JudgeError("the judgment is incomplete: " + str(usage["result"])[:300])
        return judgment, {k: usage[k] for k in ("cost_usd", "duration_s", "tokens")}


# --------------------------------------------------------------------------- results

JUDGMENT_COLUMNS = ["case_id", "dataset", "error", "verdict", "answer_right",
                    "root_cause_reasoning", "fault_type_reasoning", "mechanism",
                    "relies_on_prior", "claims", "contradicted", "not_found", "unsupported",
                    "rationale", "cost_usd"]


def load_judgments(run_dir: Path, judge: str) -> pd.DataFrame:
    """One row per judged case: the judgment's fields, flattened (no rows, but the columns,
    before the first judgment)."""
    predictions = load_predictions(Path(run_dir) / JUDGMENTS_DIR / judge)
    rows = []
    for record in predictions.to_dict("records"):
        info = record["info"] if isinstance(record["info"], dict) else {}
        claims = info.get("claims") or []
        rows.append({"case_id": record["case_id"], "dataset": record["dataset"],
                     "error": record["error"], "verdict": info.get("verdict"),
                     "answer_right": info.get("answer_right"),
                     "root_cause_reasoning": info.get("root_cause_reasoning"),
                     "fault_type_reasoning": info.get("fault_type_reasoning"),
                     "mechanism": info.get("mechanism"),
                     "relies_on_prior": info.get("relies_on_prior"),
                     "claims": len(claims),
                     "contradicted": sum(c.get("support") == "contradicted" for c in claims),
                     "not_found": sum(c.get("support") == "not_found" for c in claims),
                     "unsupported": sum(c.get("support") != "supported" for c in claims),
                     "rationale": info.get("rationale"), "cost_usd": info.get("cost_usd")})
    return pd.DataFrame(rows, columns=JUDGMENT_COLUMNS)


def answer_sources(runs_dir: Path, name: str) -> dict[str, Path]:
    """For a run, or ``A+B`` joined runs (B's cases over A's): each case's run directory."""
    source: dict[str, Path] = {}
    for part in name.split("+"):
        source.update(dict.fromkeys(load_predictions(Path(runs_dir) / part)["case_id"],
                                    Path(runs_dir) / part))
    return source


def load_joined_judgments(runs_dir: Path, name: str, judge: str) -> pd.DataFrame:
    """A run's judgments by ``judge``; for joined runs, each case's from the part its answer
    comes from (empty, with the columns, when there are none)."""
    source = answer_sources(runs_dir, name)
    frames = [j[j["case_id"].map(source.get) == part]
              for part in dict.fromkeys(source.values())
              if (part / JUDGMENTS_DIR / judge / "predictions.jsonl").is_file()
              for j in [load_judgments(part, judge)]]
    return (pd.concat(frames, ignore_index=True) if frames
            else pd.DataFrame(columns=JUDGMENT_COLUMNS))


def summarize_judgments(judgments: pd.DataFrame, selected: int) -> dict[str, Any]:
    """A judge's results over the ``selected`` cases of a run. Shares are of the selected
    cases, so a case that couldn't be judged (the agent failed on it) counts against."""
    ok = judgments[judgments["error"].isna()]
    share = (lambda mask: float(mask.sum()) / selected) if selected else (lambda mask: float("nan"))
    right = ok["answer_right"] == True  # noqa: E712 (a column of objects)
    return {
        "selected": selected, "judged": len(ok), "not judged": selected - len(ok),
        **{v: share(ok["verdict"] == v) for v in VERDICTS},
        "claims supported": (float(1 - ok["unsupported"].sum() / ok["claims"].sum())
                             if ok["claims"].sum() else float("nan")),
        "with unsupported": share(ok["unsupported"] > 0),
        # hallucinated: a claim contradicted by the data; insufficient: claims only not found
        "hallucinated": share(ok["contradicted"] > 0),
        "insufficient": share((ok["contradicted"] == 0) & (ok["not_found"] > 0)),
        "claims contradicted": (float(ok["contradicted"].sum() / ok["claims"].sum())
                                if ok["claims"].sum() else float("nan")),
        "relies on prior": share(ok["relies_on_prior"] == True),  # noqa: E712
        # the judge's own reading of right and wrong, against the deterministic one
        "verdict agrees": (float(((ok["verdict"] == "wrong_answer") == ~right).mean())
                           if len(ok) else float("nan")),
        "$/judgment": float(ok["cost_usd"].mean()) if len(ok) else float("nan"),
    }


def evidence_class(contradicted: int, not_found: int) -> str:
    """hallucinated (a claim the data contradicts), insufficient (claims the data doesn't
    show, none contradicted) or supported (every claim found)."""
    return "hallucinated" if contradicted else "insufficient" if not_found else "supported"


# --------------------------------------------------------------------------- people check the judge

ANNOTATIONS_DIR = "annotations"  # under the runs directory
SAMPLE_FILE = "sample.json"
ANNOTATION_FIELDS = {"verdict": VERDICTS, "evidence": ["supported", "insufficient", "hallucinated"]}


def annotation_sample(judgments: dict[str, pd.DataFrame], n: int) -> list[dict]:
    """About ``n`` judged answers for people to annotate: from each run in proportion to
    its judged answers (at least one), spread over the judge's verdicts (each verdict a
    run has, at least once), picked in a fixed pseudo-random order (a hash of run and
    case), so the sample is reproducible."""
    def key(run: str, case_id: str) -> str:
        return hashlib.sha256(f"{run}/{case_id}".encode()).hexdigest()

    sizes = {run: int(frame["error"].isna().sum()) for run, frame in judgments.items()}
    total = sum(sizes.values()) or 1
    sample = []
    for run, frame in judgments.items():
        per_run = max(1, round(n * sizes[run] / total))
        ok = frame[frame["error"].isna()].copy()
        ok["key"] = [key(run, c) for c in ok["case_id"]]
        ok = ok.sort_values("key")
        groups = {v: g for v, g in ok.groupby("verdict")}
        quota = {v: max(1, round(per_run * len(g) / len(ok))) for v, g in groups.items()}
        while sum(quota.values()) > per_run and max(quota.values()) > 1:  # trim the largest
            quota[max(quota, key=quota.get)] -= 1
        picked = pd.concat([g.head(quota[v]) for v, g in groups.items()])
        sample += [{"run": run, "case_id": c} for c in picked.sort_values("key")["case_id"]]
    return sample


def load_annotations(path: Path) -> pd.DataFrame:
    """One person's annotations (a JSON line each; a later line for the same answer wins)."""
    records: dict[tuple[str, str], dict] = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            records[(record["run"], record["case_id"])] = record
    return pd.DataFrame(list(records.values()),
                        columns=["run", "case_id", "annotator", "verdict", "evidence", "notes"])


def human_agreement(judged: pd.DataFrame, human: pd.DataFrame) -> dict[str, Any]:
    """The judge against people, on the answers both labelled: ``judged`` has run, case_id,
    verdict, contradicted and not_found; ``human`` has run, case_id, verdict and evidence."""
    both = judged.rename(columns={"verdict": "verdict_judge"}).merge(
        human.rename(columns={"verdict": "verdict_human", "evidence": "evidence_human"}),
        on=["run", "case_id"])
    if both.empty:
        return {"answers": 0}
    judge_evidence = [evidence_class(c, f) for c, f in zip(both["contradicted"], both["not_found"])]
    sound = (both["verdict_judge"] == VERDICTS[0]).astype(str), \
        (both["verdict_human"] == VERDICTS[0]).astype(str)
    hallucinated = [e == "hallucinated" for e in judge_evidence], \
        list(both["evidence_human"] == "hallucinated")
    caught = sum(j and h for j, h in zip(*hallucinated))
    return {
        "answers": len(both),
        "verdict agreement": float((both["verdict_judge"] == both["verdict_human"]).mean()),
        "verdict kappa": cohen_kappa(both["verdict_judge"], both["verdict_human"]),
        "sound agreement": float((sound[0] == sound[1]).mean()),
        "sound kappa": cohen_kappa(*sound),
        "evidence agreement": float((pd.Series(judge_evidence) == both["evidence_human"].values).mean()),
        "evidence kappa": cohen_kappa(judge_evidence, both["evidence_human"]),
        # of the answers people found hallucinated, how many the judge caught; and of those
        # the judge called hallucinated, how many people agreed with
        "hallucination recall": caught / sum(hallucinated[1]) if sum(hallucinated[1]) else float("nan"),
        "hallucination precision": caught / sum(hallucinated[0]) if sum(hallucinated[0]) else float("nan"),
        "pairs": both,
    }


def agreement_intervals(pairs: pd.DataFrame, *, samples: int = 2000, level: float = 0.95,
                        seed: int = 0) -> dict[str, tuple[float, float]]:
    """Percentile intervals of the verdict's and sound-or-not's agreement and kappa,
    resampling the answers (``pairs`` from :func:`human_agreement`)."""
    import numpy as np

    judge, human = pairs["verdict_judge"].to_numpy(), pairs["verdict_human"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(pairs), size=(samples, len(pairs)))
    values: dict[str, list[float]] = {k: [] for k in ("verdict agreement", "verdict kappa",
                                                      "sound agreement", "sound kappa")}
    for d in draws:
        a, b = judge[d], human[d]
        for key, (x, y) in (("verdict", (a, b)),
                            ("sound", (a == VERDICTS[0], b == VERDICTS[0]))):
            values[f"{key} agreement"].append(float(np.mean(x == y)))
            values[f"{key} kappa"].append(cohen_kappa(list(map(str, x)), list(map(str, y))))
    tail = (1 - level) / 2 * 100
    return {k: (float(np.nanpercentile(v, tail)), float(np.nanpercentile(v, 100 - tail)))
            for k, v in values.items()}


def agreement_by_run(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per run: the answers, the share each rater called right for the right reasons, and
    the share with the same verdict."""
    sound = VERDICTS[0]
    rows = [{"run": run, "answers": len(g),
             "sound, judge": float((g["verdict_judge"] == sound).mean()),
             "sound, annotator": float((g["verdict_human"] == sound).mean()),
             "same verdict": float((g["verdict_judge"] == g["verdict_human"]).mean())}
            for run, g in pairs.groupby("run", sort=True)]
    return pd.DataFrame(rows)


def cohen_kappa(a: Iterable[str], b: Iterable[str]) -> float:
    """Agreement of two raters on the same items, beyond chance: (p_o - p_e) / (1 - p_e)."""
    a, b = list(a), list(b)
    if len(a) != len(b) or not a:
        raise ValueError("two equally long, non-empty lists of labels")
    labels = sorted(set(a) | set(b))
    observed = sum(x == y for x, y in zip(a, b)) / len(a)
    expected = sum((a.count(lab) / len(a)) * (b.count(lab) / len(b)) for lab in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
