"""Incident tickets: an RCA answer turned into work an on-call engineer follows to the end.

A ticket is opened from one run's answer to one case. It keeps a copy of the diagnosis
(the ranked root causes, the fault type, the evidence, and the incident report when there
is one), so it stands on its own: loading a run again replaces the run's rows, and never
touches its tickets. The report's remediation and verification steps become the ticket's
checklist.

A ticket moves through ``open -> investigating -> mitigated -> resolved -> closed`` (see
:data:`TRANSITIONS`); every change, comment and step checked is an event of its timeline,
with who made it.

Like the case pages, a ticket holds what an investigator knows, never the ground truth.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from aiops.dashboard.db import connect


STATUSES = ["open", "investigating", "mitigated", "resolved", "closed"]
# where a ticket can go from each status; closing an unresolved one needs a reason
TRANSITIONS = {
    "open": ["investigating", "mitigated", "resolved", "closed"],
    "investigating": ["mitigated", "resolved", "open"],
    "mitigated": ["resolved", "investigating"],
    "resolved": ["closed", "open"],
    "closed": ["open"],
}
SEVERITIES = ["sev1", "sev2", "sev3", "sev4"]
REPORTER_ORDER = ["report-sonnet-5-5-medium"]  # the report a ticket copies, first found
NAME = r"^[\w .@-]{1,60}$"


class TicketError(ValueError):
    """A ticket change that the rules don't allow (HTTP 409)."""


def initial_severity(report: dict | None, entry_points: set[str]) -> str:
    """sev2 when a user-facing service (an entry point) or three or more services show
    symptoms, sev3 otherwise, sev4 when the report lists no impact; sev3 without a report.
    sev1 is left to people."""
    if not report:
        return "sev3"
    impacted = {i["service"] for i in report.get("impact") or []}
    if not impacted:
        return "sev4"
    return "sev2" if impacted & entry_points or len(impacted) >= 3 else "sev3"


def _entry_points(system: str) -> set[str]:
    from aiops.knowledge.service import KnowledgeBase

    try:
        entry = KnowledgeBase().service_topology(system).get("entry_points") or []
    except Exception:  # noqa: BLE001 (a system the topology doesn't know)
        return set()
    return {e if isinstance(e, str) else e.get("service") for e in entry} - {None}


@contextmanager
def _changing(conn: psycopg.Connection):
    """One change of a ticket: committed whole, or rolled back whole when a rule refuses it."""
    try:
        yield
    except Exception:
        conn.rollback()
        raise
    conn.commit()


def _event(cur: psycopg.Cursor, ticket_id: int, actor: str, event: str, body: str | None = None,
           **data: Any) -> None:
    """One entry of a ticket's timeline: ``event`` is its kind, ``data`` its details."""
    cur.execute("INSERT INTO ticket_events (ticket_id, actor, kind, body, data) "
                "VALUES (%s, %s, %s, %s, %s)", (ticket_id, actor, event, body, Jsonb(data)))


def open_ticket(conn: psycopg.Connection, run: str, case_id: str, *, actor: str,
                assignee: str | None = None, severity: str | None = None,
                title: str | None = None) -> int:
    """Open a ticket from ``run``'s answer to ``case_id``; returns its id. Raises KeyError
    when there is no such answer, TicketError when it failed or already has a ticket."""
    with _changing(conn):
        answer = conn.execute("""
            SELECT p.services, p.fault, p.evidence, p.error, p.info -> 'root_causes' AS root_causes,
                   c.system, c.dataset
            FROM predictions p JOIN cases c USING (case_id)
            WHERE p.run = %s AND p.case_id = %s""", (run, case_id)).fetchone()
        if answer is None:
            raise KeyError(f"run {run} has no answer for {case_id}")
        if answer["error"] or not answer["services"]:
            raise TicketError(f"run {run} gave no answer for {case_id}: nothing to open a ticket on")
        existing = conn.execute("SELECT id FROM tickets WHERE run = %s AND case_id = %s",
                                (run, case_id)).fetchone()
        if existing:
            raise TicketError(f"ticket #{existing['id']} is already open on this answer")
        reports = {r["reporter"]: r["report"] for r in conn.execute(
            "SELECT reporter, report FROM reports WHERE run = %s AND case_id = %s ORDER BY reporter",
            (run, case_id))}
        reporter = next((r for r in REPORTER_ORDER if r in reports), next(iter(reports), None))
        report = reports.get(reporter)
        causes = answer["root_causes"] or [{"service": s, "metric": "unknown"}
                                           for s in answer["services"]]
        rc = (report or {}).get("root_cause") or {}
        service = rc.get("service") or causes[0]["service"]
        fault = rc.get("fault_type") or answer["fault"]
        if severity is not None and severity not in SEVERITIES:
            raise TicketError(f"severity must be one of {SEVERITIES}")
        severity = severity or initial_severity(report, _entry_points(answer["system"]))
        summary = (report or {}).get("summary") or answer["evidence"] or "(no evidence given)"
        title = title or (f"{service}: suspected {fault} fault" if fault and fault != "unknown"
                          else f"{service}: suspected root cause")
        diagnosis = {"causes": causes, "fault": answer["fault"], "evidence": answer["evidence"],
                     "reporter": reporter, "report": report}
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO tickets (title, case_id, run, system, service, fault_type, confidence,
                                     severity, assignee, summary, diagnosis)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                        (title, case_id, run, answer["system"], service, fault, rc.get("confidence"),
                         severity, assignee or None, summary, Jsonb(diagnosis)))
            ticket_id = cur.fetchone()["id"]
            steps = [("remediation", s["action"], s.get("why"), s.get("risk"))
                     for s in (report or {}).get("remediation") or []]
            steps += [("verification", v, None, None) for v in (report or {}).get("verification") or []]
            cur.executemany("INSERT INTO ticket_steps (ticket_id, seq, kind, text, why, risk) "
                            "VALUES (%s, %s, %s, %s, %s, %s)",
                            [(ticket_id, i, *s) for i, s in enumerate(steps, 1)])
            _event(cur, ticket_id, actor, "created", f"opened from {run}'s answer", run=run,
                   severity=severity, assignee=assignee or None)
        return ticket_id


def update_ticket(conn: psycopg.Connection, ticket_id: int, *, actor: str,
                  status: str | None = None, assignee: str | None = None,
                  severity: str | None = None, title: str | None = None,
                  note: str | None = None) -> None:
    """Change a ticket, recording each change as an event. ``assignee=""`` unassigns."""
    with _changing(conn):
        ticket = conn.execute("SELECT * FROM tickets WHERE id = %s FOR UPDATE",
                              (ticket_id,)).fetchone()
        if ticket is None:
            raise KeyError(f"no ticket #{ticket_id}")
        note = (note or "").strip() or None
        with conn.cursor() as cur:
            if status is not None and status != ticket["status"]:
                if status not in STATUSES:
                    raise TicketError(f"status must be one of {STATUSES}")
                if status not in TRANSITIONS[ticket["status"]]:
                    raise TicketError(f"a ticket that is {ticket['status']} can't become {status}; "
                                      f"it can become {', '.join(TRANSITIONS[ticket['status']])}")
                if status == "closed" and ticket["status"] != "resolved" and not note:
                    raise TicketError("closing a ticket that wasn't resolved needs a reason")
                cur.execute("UPDATE tickets SET status = %s, resolved = CASE WHEN %s = 'resolved' "
                            "THEN now() WHEN %s = 'open' THEN NULL ELSE resolved END WHERE id = %s",
                            (status, status, status, ticket_id))
                _event(cur, ticket_id, actor, "status", note, **{"from": ticket["status"],
                                                                "to": status})
                note = None  # the note went with the status change
            if assignee is not None and (assignee or None) != ticket["assignee"]:
                cur.execute("UPDATE tickets SET assignee = %s WHERE id = %s",
                            (assignee or None, ticket_id))
                _event(cur, ticket_id, actor, "assigned", None, **{"from": ticket["assignee"],
                                                                  "to": assignee or None})
            if severity is not None and severity != ticket["severity"]:
                if severity not in SEVERITIES:
                    raise TicketError(f"severity must be one of {SEVERITIES}")
                cur.execute("UPDATE tickets SET severity = %s WHERE id = %s", (severity, ticket_id))
                _event(cur, ticket_id, actor, "severity", None, **{"from": ticket["severity"],
                                                                  "to": severity})
            if title is not None and title.strip() and title.strip() != ticket["title"]:
                cur.execute("UPDATE tickets SET title = %s WHERE id = %s", (title.strip(), ticket_id))
                _event(cur, ticket_id, actor, "title", None, **{"from": ticket["title"],
                                                               "to": title.strip()})
            if note:
                _event(cur, ticket_id, actor, "comment", note)
            cur.execute("UPDATE tickets SET updated = now() WHERE id = %s", (ticket_id,))


def comment(conn: psycopg.Connection, ticket_id: int, *, actor: str, body: str) -> None:
    update_ticket(conn, ticket_id, actor=actor, note=body)


def check_step(conn: psycopg.Connection, ticket_id: int, seq: int, *, actor: str,
               done: bool) -> None:
    with _changing(conn):
        step = conn.execute("SELECT * FROM ticket_steps WHERE ticket_id = %s AND seq = %s",
                            (ticket_id, seq)).fetchone()
        if step is None:
            raise KeyError(f"ticket #{ticket_id} has no step {seq}")
        if step["done"] == done:
            return
        with conn.cursor() as cur:
            cur.execute("UPDATE ticket_steps SET done = %s, done_by = %s, done_at = "
                        "CASE WHEN %s THEN now() END WHERE ticket_id = %s AND seq = %s",
                        (done, actor if done else None, done, ticket_id, seq))
            _event(cur, ticket_id, actor, "step", step["text"], seq=seq, done=done)
            cur.execute("UPDATE tickets SET updated = now() WHERE id = %s", (ticket_id,))


def add_step(conn: psycopg.Connection, ticket_id: int, *, actor: str, kind: str,
             text: str) -> int:
    with _changing(conn):
        if kind not in ("remediation", "verification"):
            raise TicketError("a step is a remediation or a verification step")
        if conn.execute("SELECT 1 FROM tickets WHERE id = %s", (ticket_id,)).fetchone() is None:
            raise KeyError(f"no ticket #{ticket_id}")
        with conn.cursor() as cur:
            cur.execute("SELECT coalesce(max(seq), 0) + 1 AS seq FROM ticket_steps "
                        "WHERE ticket_id = %s", (ticket_id,))
            seq = cur.fetchone()["seq"]
            cur.execute("INSERT INTO ticket_steps (ticket_id, seq, kind, text) VALUES (%s, %s, %s, %s)",
                        (ticket_id, seq, kind, text.strip()))
            _event(cur, ticket_id, actor, "step added", text.strip(), seq=seq, kind=kind)
            cur.execute("UPDATE tickets SET updated = now() WHERE id = %s", (ticket_id,))
        return seq


LIST_COLUMNS = """t.id, t.title, t.case_id, t.run, t.system, t.service, t.fault_type, t.confidence,
                  t.severity, t.status, t.assignee, t.created, t.updated, t.resolved,
                  count(s.seq) AS steps, count(s.seq) FILTER (WHERE s.done) AS steps_done"""


def list_tickets(conn: psycopg.Connection, *, status: list[str] | None = None,
                 severity: list[str] | None = None, assignee: str | None = None,
                 service: str | None = None, case_id: str | None = None,
                 run: str | None = None, q: str | None = None) -> dict:
    """The tickets that match, newest change first, and how many there are per status."""
    where, params = [], {}
    for column, value in (("t.status", status), ("t.severity", severity)):
        if value:
            where.append(f"{column} = ANY(%({column[2:]})s)")
            params[column[2:]] = value
    if assignee is not None:
        where.append("t.assignee IS NULL" if assignee == "" else "t.assignee = %(assignee)s")
        params["assignee"] = assignee
    for column, value in (("service", service), ("case_id", case_id), ("run", run)):
        if value:
            where.append(f"t.{column} = %({column})s")
            params[column] = value
    if q:
        where.append("(t.title ILIKE %(q)s OR t.summary ILIKE %(q)s OR t.service ILIKE %(q)s "
                     "OR t.case_id ILIKE %(q)s OR CAST(t.id AS text) = %(id)s)")
        params.update(q=f"%{q}%", id=q.lstrip("#"))
    rows = conn.execute(f"""
        SELECT {LIST_COLUMNS} FROM tickets t
        LEFT JOIN ticket_steps s ON s.ticket_id = t.id AND s.kind = 'remediation'
        {'WHERE ' + ' AND '.join(where) if where else ''}
        GROUP BY t.id ORDER BY t.updated DESC, t.id DESC""", params).fetchall()
    counts = {s: 0 for s in STATUSES}
    counts.update({r["status"]: r["n"] for r in conn.execute(
        "SELECT status, count(*) AS n FROM tickets GROUP BY status")})
    return {"tickets": rows, "counts": counts}


def get_ticket(conn: psycopg.Connection, ticket_id: int) -> dict:
    ticket = conn.execute("SELECT * FROM tickets WHERE id = %s", (ticket_id,)).fetchone()
    if ticket is None:
        raise KeyError(f"no ticket #{ticket_id}")
    ticket["steps"] = conn.execute(
        "SELECT seq, kind, text, why, risk, done, done_by, done_at FROM ticket_steps "
        "WHERE ticket_id = %s ORDER BY seq", (ticket_id,)).fetchall()
    ticket["events"] = conn.execute(
        "SELECT id, at, actor, kind, body, data FROM ticket_events WHERE ticket_id = %s "
        "ORDER BY id", (ticket_id,)).fetchall()
    ticket["next_statuses"] = TRANSITIONS[ticket["status"]]
    return ticket


# --------------------------------------------------------------------------- the HTTP API

class NewTicket(BaseModel):
    run: str
    case_id: str
    actor: str = Field(pattern=NAME)
    assignee: str | None = Field(None, pattern=NAME)
    severity: str | None = None
    title: str | None = Field(None, max_length=200)


class TicketChange(BaseModel):
    actor: str = Field(pattern=NAME)
    status: str | None = None
    assignee: str | None = Field(None, pattern=r"^([\w .@-]{1,60})?$")  # "" unassigns
    severity: str | None = None
    title: str | None = Field(None, max_length=200)
    note: str | None = Field(None, max_length=5000)


class Comment(BaseModel):
    actor: str = Field(pattern=NAME)
    body: str = Field(min_length=1, max_length=5000)


class StepCheck(BaseModel):
    actor: str = Field(pattern=NAME)
    done: bool


class NewStep(BaseModel):
    actor: str = Field(pattern=NAME)
    kind: str = "remediation"
    text: str = Field(min_length=1, max_length=1000)


def _conn(request: Request):
    with connect(request.app.state.database_url, request.app.state.demo) as conn:
        yield conn


def router(clean) -> APIRouter:
    """The tickets' endpoints, under /api/tickets; ``clean`` makes rows JSON-safe."""
    api = APIRouter(prefix="/api/tickets", tags=["tickets"])
    Conn = psycopg.Connection

    def call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except KeyError as missing:
            raise HTTPException(404, str(missing.args[0])) from None
        except TicketError as rule:
            raise HTTPException(409, str(rule)) from None

    @api.get("")
    def tickets(conn: Conn = Depends(_conn), status: list[str] = Query([]),
                severity: list[str] = Query([]), assignee: str | None = None,
                service: str | None = None, case_id: str | None = None, run: str | None = None,
                q: str | None = Query(None, max_length=200)) -> dict:
        """Tickets matching every filter given (``assignee=`` with no value: unassigned)."""
        return clean(list_tickets(conn, status=status, severity=severity, assignee=assignee,
                                  service=service, case_id=case_id, run=run,
                                  q=(q or "").strip() or None))

    @api.post("", status_code=201)
    def create(new: NewTicket, conn: Conn = Depends(_conn)) -> dict:
        """Open a ticket from one run's answer to one case."""
        ticket_id = call(open_ticket, conn, new.run, new.case_id, actor=new.actor,
                         assignee=new.assignee, severity=new.severity, title=new.title)
        return clean(get_ticket(conn, ticket_id))

    @api.get("/{ticket_id}")
    def ticket(ticket_id: int, conn: Conn = Depends(_conn)) -> dict:
        """A ticket, its checklist, its timeline, and the statuses it can move to."""
        return clean(call(get_ticket, conn, ticket_id))

    @api.patch("/{ticket_id}")
    def change(ticket_id: int, update: TicketChange, conn: Conn = Depends(_conn)) -> dict:
        """Change the status, assignee, severity or title; ``note`` goes with it."""
        call(update_ticket, conn, ticket_id, **update.model_dump())
        return clean(get_ticket(conn, ticket_id))

    @api.post("/{ticket_id}/comments", status_code=201)
    def add_comment(ticket_id: int, new: Comment, conn: Conn = Depends(_conn)) -> dict:
        call(comment, conn, ticket_id, actor=new.actor, body=new.body.strip())
        return clean(get_ticket(conn, ticket_id))

    @api.patch("/{ticket_id}/steps/{seq}")
    def step(ticket_id: int, seq: int, check: StepCheck, conn: Conn = Depends(_conn)) -> dict:
        call(check_step, conn, ticket_id, seq, actor=check.actor, done=check.done)
        return clean(get_ticket(conn, ticket_id))

    @api.post("/{ticket_id}/steps", status_code=201)
    def new_step(ticket_id: int, new: NewStep, conn: Conn = Depends(_conn)) -> dict:
        call(add_step, conn, ticket_id, actor=new.actor, kind=new.kind, text=new.text)
        return clean(get_ticket(conn, ticket_id))

    return api


def open_tickets(conn: psycopg.Connection, run: str, case_ids: list[str] | None = None, *,
                 actor: str = "aiops-dashboard", assignee: str | None = None) -> dict:
    """Open a ticket on each answer of ``run`` (or of the given cases) that has none yet."""
    rows = conn.execute("""
        SELECT p.case_id FROM predictions p
        WHERE p.run = %s AND p.error IS NULL AND cardinality(p.services) > 0
          AND (%s::text[] IS NULL OR p.case_id = ANY(%s::text[]))
          AND NOT EXISTS (SELECT 1 FROM tickets t WHERE t.run = p.run AND t.case_id = p.case_id)
        ORDER BY p.case_id""", (run, case_ids, case_ids)).fetchall()
    if not rows and conn.execute("SELECT 1 FROM runs WHERE name = %s", (run,)).fetchone() is None:
        raise KeyError(f"no run {run} in the database: ingest it first")
    opened = [open_ticket(conn, run, r["case_id"], actor=actor, assignee=assignee) for r in rows]
    return {"opened": len(opened), "ids": opened}

