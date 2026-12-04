"""Live sessions: run the agent on one case now, and stream its steps to the dashboard.

A live session is the agent of ``aiops-eval run agent`` (the seven tools, the
same isolation and checks) on a single case. It is recorded like any run, in
``<runs dir>/live-<model>-<effort>/``, and loaded into the database when it
ends. Sessions use the account's plan, so one runs at a time.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from aiops.agent.claude_code import ClaudeCodeAgent, UsageLimit
from aiops.agent.transcripts import StepReader
from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindCase, BlindDataset
from aiops.dashboard.db import connect
from aiops.dashboard.ingest import ingest_run
from aiops.evaluation.runner import PREDICTIONS_FILE, RUN_FILE, Prediction, case_record

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
EFFORTS = ["low", "medium", "high"]
KEEPALIVE_S = 15.0


class Busy(RuntimeError):
    """Another live session is still running."""


def find_case(layout: DataLayout, case_id: str) -> BlindCase:
    """A case of the blind view, by its full id; KeyError if there is none."""
    dataset = "-".join(case_id.split("-")[:2])  # RE2-OB-0123abcd -> RE2-OB
    try:
        return BlindDataset.open(dataset, layout)[case_id]
    except (FileNotFoundError, KeyError, ValueError):
        raise KeyError(f"no case {case_id}") from None


class EventLog:
    """Events kept so that a late listener sees them all, streamed as server-sent events."""

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.events: list[dict] = []
        self.finished = False
        self._changed = threading.Condition()

    def push(self, event: dict, *, last: bool = False) -> None:
        with self._changed:
            self.events.append(event)
            self.finished = self.finished or last
            self._changed.notify_all()

    def stream(self, keepalive_s: float = KEEPALIVE_S) -> Iterator[str]:
        """The events as server-sent events, from the first, until the session ends."""
        sent = 0
        while True:
            with self._changed:
                if sent >= len(self.events) and not self.finished:
                    self._changed.wait(keepalive_s)
                new, finished = self.events[sent:], self.finished
            if not new and not finished:
                yield ": keepalive\n\n"
            for event in new:
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            sent += len(new)
            if finished and sent >= len(self.events):
                return


class LiveSession(EventLog):
    """The events of one live session."""

    def __init__(self, case_id: str, model: str, effort: str, run: str):
        super().__init__()
        self.case_id, self.model, self.effort, self.run = case_id, model, effort, run

    def describe(self) -> dict:
        return {"id": self.id, "case_id": self.case_id, "model": self.model,
                "effort": self.effort, "run": self.run, "finished": self.finished}


class LiveRunner:
    """Starts live sessions, one at a time, and records each like a run."""

    def __init__(self, layout: DataLayout, runs_dir: Path, database_url: str | None,
                 agent: Callable[..., ClaudeCodeAgent] = ClaudeCodeAgent):
        self.layout, self.runs_dir, self.database_url = layout, runs_dir, database_url
        self.agent = agent
        self.sessions: dict[str, LiveSession] = {}
        self._lock = threading.Lock()
        self._records = threading.Lock()

    def active(self) -> LiveSession | None:
        return next((s for s in self.sessions.values() if not s.finished), None)

    def start(self, case_id: str, model: str, effort: str) -> LiveSession:
        if model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)}")
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
        case = self._case(case_id)
        with self._lock:
            if self.active() is not None:
                raise Busy("a live session is still running; wait for it to end")
            agent = self.agent(self.layout, model=model, effort=effort)
            run_dir = self._run_dir(agent)
            agent.transcript_dir = run_dir / "transcripts"
            session = LiveSession(case_id, model, effort, run_dir.name)
            self.sessions[session.id] = session
        threading.Thread(target=self._run, args=(session, agent, case, run_dir),
                         daemon=True).start()
        return session

    def _case(self, case_id: str) -> BlindCase:
        return find_case(self.layout, case_id)

    def _run_dir(self, agent: ClaudeCodeAgent) -> Path:
        """live-<model>-<effort>, or a numbered variant when that one holds other parameters
        (an older prompt, say)."""
        base = "live-" + agent.name.removeprefix("agent-")
        meta = {"method": agent.name, "params": agent.params}
        for n in range(1, 100):
            run_dir = self.runs_dir / (base if n == 1 else f"{base}-{n}")
            meta_path = run_dir / RUN_FILE
            if not meta_path.is_file():
                run_dir.mkdir(parents=True, exist_ok=True)
                meta_path.write_text(json.dumps(meta, indent=2) + "\n")
                return run_dir
            previous = json.loads(meta_path.read_text())
            if {k: previous.get(k) for k in meta} == meta:
                return run_dir
        raise RuntimeError(f"too many live runs named {base}-*")

    def _run(self, session: LiveSession, agent: ClaudeCodeAgent, case: BlindCase,
             run_dir: Path) -> None:
        reader = StepReader()
        session.push({"type": "started", **session.describe()})

        def on_line(line: str) -> None:
            done = reader.feed(line)
            for step in reader.take_started():
                session.push({"type": "step", "step": {**step, "running": True}})
            for step in done:
                session.push({"type": "step", "step": step})

        started = time.perf_counter()
        prediction: Prediction | None
        try:
            prediction, error = agent.rank(case, on_line=on_line), None
        except UsageLimit as limit:  # not recorded: the case can run again later
            prediction, error = None, f"usage limit: {limit}"
        except Exception as exc:  # recorded as a failed case, as the runner does
            prediction, error = Prediction(services=[]), f"{type(exc).__name__}: {exc}"
        for step in reader.pending():
            session.push({"type": "step", "step": step})
        answer: dict[str, Any] = {}
        if prediction is not None:
            record = case_record(case.case_id, case.dataset, prediction,
                                 time.perf_counter() - started, error)
            with self._records, (run_dir / PREDICTIONS_FILE).open("a") as out:
                out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            info = prediction.info
            answer = {"services": prediction.services, "fault": info.get("fault"),
                      "evidence": info.get("evidence"), "root_causes": info.get("root_causes"),
                      "tool_calls": info.get("tool_calls"), "cost_usd": info.get("cost_usd"),
                      "seconds": record["seconds"]}
            try:
                with connect(self.database_url) as conn:
                    ingest_run(conn, self.layout, run_dir)
            except Exception as exc:  # the run directory has it; `ingest` loads it later
                error = error or f"recorded, but not loaded into the database: {exc}"
        session.push({"type": "done", "error": error, "run": session.run, "answer": answer},
                     last=True)
