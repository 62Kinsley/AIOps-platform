"""The dashboard's HTTP API (FastAPI), over the database that ``aiops-dashboard ingest`` fills.

Scores are computed by the evaluator's own functions, so they match
``aiops-eval compare``. A case's page shows no answer until asked:
``/api/cases/{id}`` and a run's steps carry no ground truth, and
``/api/cases/{id}/truth`` reveals it. ``/api/live`` runs the agent on one case
and streams its steps (see :mod:`aiops.dashboard.live`); ``/api/chat`` holds a
conversation with it about one incident (see :mod:`aiops.dashboard.chat`). ``/api/tickets`` holds the
incident tickets opened from the answers (see :mod:`aiops.dashboard.tickets`).

A demo app (``demo=True``, for a public deployment) is read-only: it answers GET
requests only, its database connections refuse writes, and live sessions, chats and
annotations are off. ``/api/config`` tells the front end which it is.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from aiops.data.catalog import DataLayout
from aiops.dashboard.chat import MAX_MESSAGE, Chat, ChatRunner, Closed
from aiops.dashboard.db import connect
from aiops.dashboard.live import EFFORTS, MODELS, Busy, LiveRunner
from aiops.dashboard.tickets import router as tickets_router
from aiops.evaluation.compare import COST_COLUMNS, compare
from aiops.evaluation.judge import (ANNOTATION_FIELDS, ANNOTATIONS_DIR, SAMPLE_FILE,
                                    load_annotations)
from aiops.evaluation.scoring import SPLITS

Runs = Annotated[list[str], Query(alias="run", description="run names; repeat for several. "
                                  "A+B joins runs as aiops-eval compare does, B's cases "
                                  "replacing A's")]
Split = Annotated[str, Query(pattern=f"^({'|'.join(SPLITS)})$")]
PerGroup = Annotated[int | None, Query(ge=1, description="at most N cases per (root cause, fault)")]
Datasets = Annotated[list[str] | None, Query(alias="dataset")]

# what score_cases' rows hold, read back from the database
SCORED = """
SELECT p.case_id, c.dataset, c.split, c.root_cause_service, c.fault, c.fault_type,
       p.fault AS predicted_fault, c.indicator, p.rank, p.rank_fine, p.chance_ac1, p.error,
       p.seconds, p.tool_calls, p.refused_calls, p.cost_usd
FROM predictions p JOIN cases c USING (case_id)
WHERE p.run = %s AND p.case_id = ANY(%s)
"""

# one row per judged answer, for the shares /api/judgments gives
JUDGED = """
SELECT run, case_id, verdict, relies_on_prior,
       (SELECT count(*) FROM jsonb_array_elements(claims) c
        WHERE c ->> 'support' = 'supported') AS supported,
       jsonb_array_length(claims) AS claims
FROM judgments WHERE run = ANY(%s) AND judge = %s AND error IS NULL
"""
VERDICTS = {"right_sound": "right_for_right_reasons", "right_weak": "right_for_weak_reasons",
            "right_wrong": "right_for_wrong_reasons", "wrong": "wrong_answer"}


def parts(name: str) -> list[str]:
    """The runs a name joins: ``A+B`` is A with B's cases replacing A's, as in
    ``aiops-eval compare`` (``agent-opus-5-5-medium-v3+agent-opus-5-5-medium-v4``: v4's RE3
    rerun over v3). A plain name is one part."""
    return name.split("+")


def _owners(conn: psycopg.Connection, name: str,
            cases: list[str] | None = None) -> dict[str, str]:
    """For each case a (joined) run answers, the part whose answer it is: the last that has
    the case."""
    owner: dict[str, str] = {}
    for part in parts(name):
        rows = conn.execute("SELECT case_id FROM predictions WHERE run = %s"
                            + ("" if cases is None else " AND case_id = ANY(%s)"),
                            (part,) if cases is None else (part, cases))
        owner.update((row["case_id"], part) for row in rows)
    return owner


def _scored(conn: psycopg.Connection, owner: dict[str, str], cases: list[str]) -> pd.DataFrame:
    """score_cases' rows for the cases, each from the part that answers it."""
    by_part: dict[str, list[str]] = {}
    for case_id in cases:
        by_part.setdefault(owner[case_id], []).append(case_id)
    frame = pd.DataFrame([row for part, ids in by_part.items()
                          for row in conn.execute(SCORED, (part, ids))])
    columns = COST_COLUMNS + ["rank", "rank_fine"]
    frame[columns] = frame[columns].astype(float)
    return frame.sort_values("case_id", ignore_index=True)


def _shares(rows: list[dict]) -> dict:
    """A judge's verdicts on some answers, as shares of them."""
    verdicts = [r["verdict"] for r in rows if r["verdict"] is not None]
    prior = [r["relies_on_prior"] for r in rows if r["relies_on_prior"] is not None]
    claims = sum(r["claims"] or 0 for r in rows)
    shares = {key: sum(v == verdict for v in verdicts) / len(verdicts) if verdicts else None
              for key, verdict in VERDICTS.items()}
    return {"judged": len(rows), **shares,
            "prior": sum(prior) / len(prior) if prior else None,
            "claims_supported": sum(r["supported"] for r in rows) / claims if claims else None}


def _db(request: Request) -> Iterator[psycopg.Connection]:
    """A connection for one request, to the app's database."""
    with connect(request.app.state.database_url, request.app.state.demo) as conn:
        yield conn


Db = Annotated[psycopg.Connection, Depends(_db)]


class LiveRequest(BaseModel):
    case_id: str
    model: str = MODELS[0]
    effort: str = "medium"


class ChatStart(BaseModel):
    case_id: str
    model: str = MODELS[-1]
    effort: str = "medium"
    message: str = Field(min_length=1, max_length=MAX_MESSAGE)


class ChatMessage(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_MESSAGE)


class Annotation(BaseModel):
    """A person's reading of one answer, with the judge's rubric."""
    run: str
    case_id: str
    annotator: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    verdict: str
    evidence: str
    notes: str = ""


def create_app(database_url: str | None = None, static_dir: Path | None = None,
               layout: DataLayout | None = None, runs_dir: Path | None = None,
               demo: bool = False) -> FastAPI:
    """The app. With a data layout it can also run the agent live (``/api/live``),
    recording those runs under ``runs_dir`` (default: <data dir>/runs). A demo app
    is read-only, and ignores the layout."""
    app = FastAPI(title="AIOps-platform dashboard", docs_url="/api/docs",
                  openapi_url="/api/openapi.json")
    app.state.database_url = database_url
    app.state.demo = demo
    if demo:
        layout = None  # no live sessions (they'd run on the account's plan), no annotations

        @app.middleware("http")
        async def read_only(request: Request, call_next):
            if request.method not in ("GET", "HEAD", "OPTIONS"):
                return JSONResponse({"detail": "this is a read-only demo"}, status_code=403)
            return await call_next(request)
    live = (LiveRunner(layout, runs_dir or layout.root / "runs", database_url)
            if layout is not None else None)
    chats = ChatRunner(layout, runs_dir or layout.root / "runs") if layout is not None else None
    app.state.chats = chats
    # people's annotations of a sample of judged answers (aiops-eval judge --sample)
    notes_dir = (runs_dir or layout.root / "runs") / ANNOTATIONS_DIR if layout is not None else None
    notes_lock = threading.Lock()

    def annotations() -> Path:
        if notes_dir is None:
            raise HTTPException(503, "annotations are off: serve with a data directory")
        return notes_dir

    def sample() -> dict:
        path = annotations() / SAMPLE_FILE
        if not path.is_file():
            raise HTTPException(404, "no sample to annotate: make one with aiops-eval judge "
                                     "RUN ... --sample N")
        return json.loads(path.read_text())

    @app.get("/api/annotations")
    def annotation_list(annotator: str = Query("", pattern=r"^[A-Za-z0-9_-]{0,40}$")) -> dict:
        """The sample to annotate, and which answers this person has annotated."""
        chosen = sample()
        path = annotations() / f"{annotator}.jsonl"
        done = ({(r["run"], r["case_id"]) for r in load_annotations(path).to_dict("records")}
                if annotator and path.is_file() else set())
        return {"judge": chosen["judge"],
                "cases": [{**c, "done": (c["run"], c["case_id"]) in done}
                          for c in chosen["cases"]]}

    @app.get("/api/annotations/{run_name}/{case_id}")
    def annotation(run_name: str, case_id: str,
                   annotator: str = Query(pattern=r"^[A-Za-z0-9_-]{1,40}$")) -> dict | None:
        """This person's annotation of one answer, if any."""
        path = annotations() / f"{annotator}.jsonl"
        if not path.is_file():
            return None
        found = load_annotations(path)
        found = found[(found["run"] == run_name) & (found["case_id"] == case_id)]
        return _clean(found.iloc[0].to_dict()) if len(found) else None

    @app.post("/api/annotations")
    def annotate(note: Annotation) -> dict:
        """Record a person's annotation (a later one for the same answer replaces it)."""
        if note.verdict not in ANNOTATION_FIELDS["verdict"]:
            raise HTTPException(422, f"verdict must be one of {ANNOTATION_FIELDS['verdict']}")
        if note.evidence not in ANNOTATION_FIELDS["evidence"]:
            raise HTTPException(422, f"evidence must be one of {ANNOTATION_FIELDS['evidence']}")
        if {"run": note.run, "case_id": note.case_id} not in sample()["cases"]:
            raise HTTPException(404, f"{note.run} / {note.case_id} is not in the sample")
        record = {**note.model_dump(),
                  "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with notes_lock, (annotations() / f"{note.annotator}.jsonl").open("a") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def runner() -> LiveRunner:
        if live is None:
            raise HTTPException(503, "live sessions are off: serve with a data directory")
        return live

    @app.get("/api/live")
    def live_status() -> dict:
        """Whether live sessions are on, the models offered, and the session running now."""
        active = live.active() if live else None
        return {"enabled": live is not None, "models": MODELS, "efforts": EFFORTS,
                "active": active.describe() if active else None}

    @app.post("/api/live")
    def live_start(request: LiveRequest) -> dict:
        """Start the agent on one case. It runs on the account's plan; one at a time."""
        try:
            return runner().start(request.case_id, request.model, request.effort).describe()
        except Busy as busy:
            raise HTTPException(409, str(busy)) from None
        except KeyError as missing:
            raise HTTPException(404, str(missing.args[0])) from None
        except ValueError as bad:
            raise HTTPException(422, str(bad)) from None
        except FileNotFoundError as error:  # no claude CLI
            raise HTTPException(503, str(error)) from None

    @app.get("/api/live/{session_id}/events")
    def live_events(session_id: str) -> StreamingResponse:
        """The session's steps as server-sent events, from its start until it ends."""
        session = runner().sessions.get(session_id)
        if session is None:
            raise HTTPException(404, f"no live session {session_id}")
        return StreamingResponse(session.stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    def chat_runner() -> ChatRunner:
        if chats is None:
            raise HTTPException(503, "chats are off: serve with a data directory")
        return chats

    def chat(chat_id: str) -> Chat:
        found = chat_runner().chats.get(chat_id)
        if found is None:
            raise HTTPException(404, f"no chat {chat_id}")
        return found

    @app.get("/api/chat")
    def chat_status() -> dict:
        """Whether chats are on, the models offered, and the chat open now."""
        current = chats.open_chat() if chats else None
        return {"enabled": chats is not None, "models": MODELS, "efforts": EFFORTS,
                "open": current.describe() if current else None}

    @app.get("/api/chat/incidents/{case_id}")
    def chat_incident(case_id: str) -> dict:
        """The case as the agent may be told of it, and a first message about it."""
        try:
            return chat_runner().incident(case_id)
        except KeyError as missing:
            raise HTTPException(404, str(missing.args[0])) from None

    @app.post("/api/chat")
    def chat_start(request: ChatStart) -> dict:
        """Open a chat about one case with its first message. It runs on the account's
        plan; one chat is open at a time."""
        try:
            return chat_runner().start(request.case_id, request.model, request.effort,
                                       request.message).describe()
        except Busy as busy:
            raise HTTPException(409, str(busy)) from None
        except KeyError as missing:
            raise HTTPException(404, str(missing.args[0])) from None
        except ValueError as bad:
            raise HTTPException(422, str(bad)) from None
        except FileNotFoundError as error:  # no claude CLI
            raise HTTPException(503, str(error)) from None

    @app.post("/api/chat/{chat_id}/messages")
    def chat_send(chat_id: str, message: ChatMessage) -> dict:
        """The engineer's next message; the answer arrives as events."""
        found = chat(chat_id)
        try:
            found.send(message.text)
        except Busy as busy:
            raise HTTPException(409, str(busy)) from None
        except Closed as closed:
            raise HTTPException(410, str(closed)) from None
        except ValueError as bad:
            raise HTTPException(422, str(bad)) from None
        return found.describe()

    @app.post("/api/chat/{chat_id}/close")
    def chat_close(chat_id: str) -> dict:
        found = chat(chat_id)
        found.close()
        return found.describe()

    @app.get("/api/chat/{chat_id}/events")
    def chat_events(chat_id: str) -> StreamingResponse:
        """The chat's messages, steps and answers as server-sent events, from its start."""
        return StreamingResponse(chat(chat_id).stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.get("/api/config")
    def config() -> dict:
        """What this server allows: a demo is read-only. Reads no database, so a health
        check here doesn't keep the database awake."""
        return {"demo": demo}

    @app.get("/api/overview")
    def overview(conn: Db) -> dict:
        """Datasets with their case counts, and how many runs there are."""
        datasets = conn.execute("""
            SELECT dataset, min(system) AS system, count(*) AS cases,
                   count(*) FILTER (WHERE split = 'dev') AS dev,
                   count(*) FILTER (WHERE split = 'test') AS test,
                   count(*) FILTER (WHERE split = 'test' AND group_index = 0) AS test_per_group
            FROM cases GROUP BY dataset ORDER BY dataset""").fetchall()
        runs = conn.execute("SELECT count(*) AS n FROM runs").fetchone()["n"]
        return {"datasets": datasets, "cases": sum(d["cases"] for d in datasets), "runs": runs}

    @app.get("/api/runs")
    def runs(conn: Db) -> list[dict]:
        """Every run, with its parameters and how many cases (and failed cases) it has."""
        return conn.execute("""
            SELECT r.name, r.method, r.params, r.updated,
                   count(p.case_id) AS cases, count(p.error) AS errors,
                   count(*) FILTER (WHERE c.split = 'test') AS test_cases,
                   avg(p.cost_usd) AS cost_usd
            FROM runs r LEFT JOIN predictions p ON p.run = r.name
                        LEFT JOIN cases c ON c.case_id = p.case_id
            GROUP BY r.name ORDER BY r.name""").fetchall()

    @app.get("/api/compare")
    def compare_runs(conn: Db, run: Runs, split: Split = "all", per_group: PerGroup = None,
                     dataset: Datasets = None) -> dict:
        """The runs' scores on the selected cases that every one of them has."""
        names = list(dict.fromkeys(run))
        _known_runs(conn, names)
        selected = _select(conn, split, per_group, dataset)
        owners = {name: _owners(conn, name, selected) for name in names}
        common = sorted(set(selected).intersection(*(set(o) for o in owners.values())))
        result: dict[str, Any] = {"selected": len(selected), "cases": len(common)}
        if common:
            result.update(compare({name: _scored(conn, owners[name], common)
                                   for name in names}))
        return _clean(result)

    @app.get("/api/cases")
    def cases(conn: Db, run: Runs = [], split: Split = "all", per_group: PerGroup = None,
              dataset: Datasets = None) -> list[dict]:
        """The selected cases with their ground truth and each named run's result."""
        selected = _select(conn, split, per_group, dataset)
        rows = conn.execute("""
            SELECT case_id, dataset, system, split, group_index, root_cause_service, fault,
                   fault_type, fault_description, indicator
            FROM cases WHERE case_id = ANY(%s) ORDER BY dataset, case_id""",
                            (selected,)).fetchall()
        results: dict[str, dict] = {row["case_id"]: {} for row in rows}
        for result in conn.execute("""
                SELECT p.run, p.case_id, p.rank, p.fault, p.fault = c.fault_type AS fault_right,
                       p.error
                FROM predictions p JOIN cases c USING (case_id)
                WHERE p.run = ANY(%s) AND p.case_id = ANY(%s)""", (run, selected)):
            results[result.pop("case_id")][result.pop("run")] = result
        return _clean([{**row, "results": results[row["case_id"]]} for row in rows])

    @app.get("/api/cases/{case_id}")
    def case(conn: Db, case_id: str) -> dict:
        """What an investigator sees of a case (no ground truth), and the runs that have it."""
        row = conn.execute("""
            SELECT case_id, dataset, system, split, sources, candidates, duration_s, alert_s
            FROM cases WHERE case_id = %s""", (case_id,)).fetchone()
        if row is None:
            raise HTTPException(404, f"no case {case_id}")
        row["runs"] = [r["run"] for r in conn.execute(
            "SELECT run FROM predictions WHERE case_id = %s ORDER BY run", (case_id,))]
        return row

    @app.get("/api/cases/{case_id}/truth")
    def truth(conn: Db, case_id: str) -> dict:
        """The case's ground truth, and how each run scored on it."""
        row = conn.execute("""
            SELECT root_cause_service, fault, fault_type, fault_description, indicator
            FROM cases WHERE case_id = %s""", (case_id,)).fetchone()
        if row is None:
            raise HTTPException(404, f"no case {case_id}")
        row["results"] = {r.pop("run"): r for r in conn.execute("""
            SELECT p.run, p.rank, p.rank_fine, p.fault, p.fault = c.fault_type AS fault_right
            FROM predictions p JOIN cases c USING (case_id)
            WHERE p.case_id = %s""", (case_id,))}
        # what LLM judges found of each run's answer (perturbed judgings left out)
        row["judgments"] = {}
        for j in conn.execute("""
                SELECT run, judge, verdict, root_cause_reasoning, fault_type_reasoning, mechanism,
                       relies_on_prior, claims, rationale
                FROM judgments WHERE case_id = %s AND error IS NULL
                  AND judge NOT LIKE '%%swap-data' AND judge NOT LIKE '%%tamper-numbers'
                ORDER BY judge""", (case_id,)):
            row["judgments"].setdefault(j.pop("run"), []).append(j)
        return _clean(row)

    @app.get("/api/judgments")
    def judgments(conn: Db, run: Runs, judge: str = "judge-sonnet-5-5-medium") -> list[dict]:
        """A judge's verdicts on each run's judged answers, as shares of them. A joined run's
        case is judged as the part that answers it was."""
        summaries = []
        for name in dict.fromkeys(run):
            owner = _owners(conn, name)
            rows = [r for r in conn.execute(JUDGED, (parts(name), judge))
                    if owner.get(r["case_id"]) == r["run"]]
            if rows:
                summaries.append({"run": name, **_shares(rows)})
        return _clean(summaries)

    @app.get("/api/cases/{case_id}/runs/{run_name}")
    def session(conn: Db, case_id: str, run_name: str) -> dict:
        """One run's answer to a case and the steps that led to it (no ground truth)."""
        row = conn.execute("""
            SELECT p.run, r.params, p.services, p.indicators, p.fault, p.evidence, p.error,
                   p.seconds, p.tool_calls, p.refused_calls, p.cost_usd,
                   p.info -> 'root_causes' AS root_causes, p.info -> 'turns' AS turns
            FROM predictions p JOIN runs r ON r.name = p.run
            WHERE p.case_id = %s AND p.run = %s""", (case_id, run_name)).fetchone()
        if row is None:
            raise HTTPException(404, f"run {run_name} has no prediction for {case_id}")
        row["steps"] = conn.execute("""
            SELECT seq, kind, tool, input, output, is_error FROM steps
            WHERE case_id = %s AND run = %s ORDER BY seq""", (case_id, run_name)).fetchall()
        # incident reports hold no ground truth either: they come from the investigation
        row["reports"] = conn.execute("""
            SELECT reporter, report FROM reports WHERE case_id = %s AND run = %s
            ORDER BY reporter""", (case_id, run_name)).fetchall()
        return _clean(row)

    # incident tickets opened from the answers (aiops.dashboard.tickets)
    app.include_router(tickets_router(_clean))

    if static_dir is not None and (static_dir / "index.html").is_file():
        root = static_dir.resolve()

        @app.get("/{path:path}", include_in_schema=False)
        def front_end(path: str) -> FileResponse:
            """The built React app; any path that is not a file is one of its pages."""
            if path.startswith("api/"):
                raise HTTPException(404)
            file = (root / path).resolve()
            if path and file.is_file() and file.is_relative_to(root):
                return FileResponse(file)
            return FileResponse(root / "index.html")

    return app


def _select(conn: psycopg.Connection, split: str, per_group: int | None,
            datasets: list[str] | None) -> list[str]:
    """Case ids of the selection, as aiops-eval selects them (--split, --per-group, -d)."""
    return [row["case_id"] for row in conn.execute("""
        SELECT case_id FROM cases
        WHERE (%(split)s = 'all' OR split = %(split)s)
          AND (%(per_group)s::int IS NULL OR group_index < %(per_group)s::int)
          AND (%(datasets)s::text[] IS NULL OR dataset = ANY(%(datasets)s::text[]))
        ORDER BY case_id""", {"split": split, "per_group": per_group, "datasets": datasets})]


def _known_runs(conn: psycopg.Connection, names: list[str]) -> None:
    if not names:
        raise HTTPException(422, "name at least one run")
    wanted = list(dict.fromkeys(part for name in names for part in parts(name)))
    known = {r["name"] for r in conn.execute("SELECT name FROM runs WHERE name = ANY(%s)",
                                             (wanted,))}
    missing = [n for n in wanted if n not in known]
    if missing:
        raise HTTPException(404, f"no run {', '.join(missing)}")


def _clean(value: Any) -> Any:
    """JSON-safe: NaN becomes null, numpy numbers plain ones."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
