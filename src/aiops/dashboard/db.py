"""The dashboard's PostgreSQL database: where it is, and its tables."""

from __future__ import annotations

import os

import psycopg
from psycopg.rows import dict_row

DEFAULT_URL = "postgresql://localhost/aiops"

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id            text PRIMARY KEY,
    dataset            text NOT NULL,
    system             text NOT NULL,
    split              text NOT NULL CHECK (split IN ('dev', 'test')),
    -- position in its (split, root-cause service, fault) group, in id order: 0 is the
    -- case that --per-group 1 selects
    group_index        integer NOT NULL,
    sources            text[] NOT NULL,
    candidates         text[] NOT NULL,
    duration_s         integer NOT NULL,
    alert_s            integer NOT NULL,  -- seconds from the start of the case to the alert
    -- ground truth
    root_cause_service text NOT NULL,
    fault              text NOT NULL,
    fault_type         text NOT NULL,
    fault_description  text NOT NULL,
    indicator          text
);
CREATE INDEX IF NOT EXISTS cases_dataset ON cases (dataset);

CREATE TABLE IF NOT EXISTS runs (
    name     text PRIMARY KEY,
    method   text NOT NULL,
    params   jsonb NOT NULL,
    updated  timestamptz,
    ingested timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS predictions (
    run           text NOT NULL REFERENCES runs (name) ON DELETE CASCADE,
    case_id       text NOT NULL REFERENCES cases (case_id),
    services      text[] NOT NULL,
    indicators    text[] NOT NULL,
    fault         text,
    evidence      text,
    error         text,
    seconds       double precision,
    tool_calls    double precision,
    refused_calls double precision,
    cost_usd      double precision,
    info          jsonb NOT NULL,
    -- as scored by aiops.evaluation.scoring.score_cases
    rank          double precision,  -- of the true root-cause service; null: not ranked
    rank_fine     double precision,
    chance_ac1    double precision NOT NULL,
    PRIMARY KEY (run, case_id)
);
CREATE INDEX IF NOT EXISTS predictions_case ON predictions (case_id);

CREATE TABLE IF NOT EXISTS steps (
    run      text NOT NULL,
    case_id  text NOT NULL,
    seq      integer NOT NULL,
    kind     text NOT NULL CHECK (kind IN ('call', 'note', 'answer')),
    tool     text,       -- as called, e.g. mcp__aiops-monitoring__detect_anomalies
    input    jsonb,
    output   text,       -- what the tool returned
    is_error boolean NOT NULL DEFAULT false,
    PRIMARY KEY (run, case_id, seq),
    FOREIGN KEY (run, case_id) REFERENCES predictions (run, case_id) ON DELETE CASCADE
);

-- LLM-as-a-judge (aiops-eval judge): what a judge found of an answer; it holds the truth too
CREATE TABLE IF NOT EXISTS judgments (
    run                  text NOT NULL,
    case_id              text NOT NULL,
    judge                text NOT NULL,
    verdict              text,
    answer_right         boolean,
    root_cause_reasoning text,
    fault_type_reasoning text,
    mechanism            text,
    relies_on_prior      boolean,
    claims               jsonb,
    rationale            text,
    error                text,
    cost_usd             double precision,
    PRIMARY KEY (run, case_id, judge),
    FOREIGN KEY (run, case_id) REFERENCES predictions (run, case_id) ON DELETE CASCADE
);

-- Incident reports (aiops-eval report): written from the investigation, without the truth
CREATE TABLE IF NOT EXISTS reports (
    run      text NOT NULL,
    case_id  text NOT NULL,
    reporter text NOT NULL,
    report   jsonb NOT NULL,
    cost_usd double precision,
    PRIMARY KEY (run, case_id, reporter),
    FOREIGN KEY (run, case_id) REFERENCES predictions (run, case_id) ON DELETE CASCADE
);

-- Incident tickets (aiops.dashboard.tickets).
-- Tickets are people's records: no foreign key to a run, whose rows a new ingest replaces
CREATE TABLE IF NOT EXISTS tickets (
    id         bigserial PRIMARY KEY,
    title      text NOT NULL,
    case_id    text NOT NULL REFERENCES cases (case_id),
    run        text,          -- the run whose answer opened it, if any
    system     text NOT NULL,
    service    text NOT NULL, -- the suspected root cause
    fault_type text,
    confidence text CHECK (confidence IN ('high', 'medium', 'low')),
    severity   text NOT NULL CHECK (severity IN ('sev1', 'sev2', 'sev3', 'sev4')),
    status     text NOT NULL DEFAULT 'open'
               CHECK (status IN ('open', 'investigating', 'mitigated', 'resolved', 'closed')),
    assignee   text,
    summary    text NOT NULL,
    diagnosis  jsonb NOT NULL, -- the answer and its report, as they were when it was opened
    created    timestamptz NOT NULL DEFAULT now(),
    updated    timestamptz NOT NULL DEFAULT now(),
    resolved   timestamptz
);
CREATE UNIQUE INDEX IF NOT EXISTS tickets_answer ON tickets (run, case_id) WHERE run IS NOT NULL;
CREATE INDEX IF NOT EXISTS tickets_status ON tickets (status);

CREATE TABLE IF NOT EXISTS ticket_steps (
    ticket_id bigint NOT NULL REFERENCES tickets (id) ON DELETE CASCADE,
    seq       integer NOT NULL,
    kind      text NOT NULL CHECK (kind IN ('remediation', 'verification')),
    text      text NOT NULL,
    why       text,
    risk      text CHECK (risk IN ('low', 'medium', 'high')),
    done      boolean NOT NULL DEFAULT false,
    done_by   text,
    done_at   timestamptz,
    PRIMARY KEY (ticket_id, seq)
);

CREATE TABLE IF NOT EXISTS ticket_events (
    id        bigserial PRIMARY KEY,
    ticket_id bigint NOT NULL REFERENCES tickets (id) ON DELETE CASCADE,
    at        timestamptz NOT NULL DEFAULT now(),
    actor     text NOT NULL,
    kind      text NOT NULL
              CHECK (kind IN ('created', 'status', 'assigned', 'severity', 'title', 'comment',
                              'step', 'step added')),
    body      text,
    data      jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ticket_events_ticket ON ticket_events (ticket_id, id);
"""


def database_url(url: str | None = None) -> str:
    """``url``, or $AIOPS_DATABASE_URL, or a local database named aiops."""
    return url or os.environ.get("AIOPS_DATABASE_URL") or DEFAULT_URL


def connect(url: str | None = None, read_only: bool = False) -> psycopg.Connection:
    """A connection whose rows come back as dicts. A read-only one starts every
    transaction READ ONLY, so the server refuses any write on it."""
    conn = psycopg.connect(database_url(url), row_factory=dict_row)
    if read_only:
        conn.read_only = True  # BEGIN READ ONLY
    return conn


def create_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    conn.commit()
