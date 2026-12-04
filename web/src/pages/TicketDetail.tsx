import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { ACTOR, useActor } from "../actor";
import {
  api,
  SEVERITIES,
  type Severity,
  type TicketChange,
  type TicketDetail as Ticket,
  type TicketEvent,
  type TicketStatus,
  type TicketStep,
} from "../api";
import { ago, SeverityLabel, StatusLabel } from "../components/tickets";
import { useConfig } from "../config";
import { useApi } from "../useApi";
import { Answer, ReportCard } from "./CaseReplay";

// what the button that moves a ticket to a status says, from where it is
function actionLabel(from: TicketStatus, to: TicketStatus): string {
  if (to === "open") return from === "investigating" ? "Back to open" : "Reopen";
  return { investigating: "Start investigating", mitigated: "Mark mitigated", resolved: "Resolve",
           closed: "Close" }[to];
}

export function TicketDetail() {
  const id = Number(useParams().id);
  const loaded = useApi(() => api.ticket(id), `ticket-${id}`);
  const [ticket, setTicket] = useState<Ticket | null>(null);
  const [actor, setActor] = useActor();
  const { demo } = useConfig();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");

  useEffect(() => {
    if (loaded.data) setTicket(loaded.data);
  }, [loaded.data]);

  if (loaded.error) return <div className="card error-box">{loaded.error}</div>;
  if (!ticket) return <div className="card empty">Loading…</div>;
  const t = ticket;
  const canAct = ACTOR.test(actor);

  async function act(change: () => Promise<Ticket>, after?: () => void) {
    if (!canAct) {
      setError("Enter your name first: every change goes into the timeline with it.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setTicket(await change());
      after?.();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const change = (c: TicketChange, after?: () => void) =>
    act(() => api.changeTicket(t.id, actor, c), after);

  const remediation = t.steps.filter((s) => s.kind === "remediation");
  const verification = t.steps.filter((s) => s.kind === "verification");

  return (
    <>
      <div className="page-head">
        <p className="note">
          <Link to="/tickets">Tickets</Link> / #{t.id}
        </p>
        <Title ticket={t} readOnly={demo} disabled={busy || !canAct}
               onRename={(title) => change({ title })} />
        <div className="case-head">
          <SeverityLabel severity={t.severity} />
          <StatusLabel status={t.status} />
          <span>
            Assignee: <strong>{t.assignee ?? "nobody"}</strong>
          </span>
          <span>
            Case{" "}
            <Link to={`/cases/${t.case_id}${t.run ? `?run=${encodeURIComponent(t.run)}` : ""}`}>
              {t.case_id}
            </Link>{" "}
            ({t.system})
          </span>
          {t.run && (
            <span>
              Opened from <strong>{t.run}</strong>
            </span>
          )}
          <span title={new Date(t.created).toLocaleString()}>opened {ago(t.created)}</span>
          {t.resolved && (
            <span title={new Date(t.resolved).toLocaleString()}>resolved {ago(t.resolved)}</span>
          )}
        </div>
      </div>

      {demo ? (
        <section className="card note" style={{ marginBottom: 16 }}>
          An example ticket. It was opened on an agent's real answer, then worked by made-up
          people to show how a ticket moves: its status, checklist and timeline. Changing it is
          off in this demo.
        </section>
      ) : (
        <section className="card stack" style={{ marginBottom: 16 }}>
          <div className="filters" style={{ margin: 0 }}>
            <label className="field">
              You
              <input
                className="input"
                value={actor}
                onChange={(e) => setActor(e.target.value)}
                placeholder="your name"
                aria-invalid={!!actor && !canAct}
              />
            </label>
            <label className="field">
              Severity
              <select
                value={t.severity}
                disabled={busy || !canAct}
                onChange={(e) => change({ severity: e.target.value as Severity })}
              >
                {SEVERITIES.map((s) => (
                  <option key={s} value={s}>
                    {s.toUpperCase()}
                  </option>
                ))}
              </select>
            </label>
            <Assign
              current={t.assignee}
              me={canAct ? actor : null}
              disabled={busy || !canAct}
              onAssign={(assignee) => change({ assignee })}
            />
          </div>
          <textarea
            className="input"
            rows={2}
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="A note: it goes with the status change, or posts as a comment. Closing a ticket that wasn't resolved needs one."
            aria-label="Note"
          />
          <div className="replay-controls">
            {t.next_statuses.map((to) => (
              <button
                key={to}
                className={`button${to === "resolved" ? " primary" : ""}`}
                disabled={busy || !canAct}
                onClick={() => change({ status: to, note: note.trim() || undefined }, () => setNote(""))}
              >
                {actionLabel(t.status, to)}
              </button>
            ))}
            <span style={{ flex: 1 }} />
            <button
              className="button"
              disabled={busy || !canAct || !note.trim()}
              onClick={() => act(() => api.comment(t.id, actor, note.trim()), () => setNote(""))}
            >
              Comment
            </button>
          </div>
          {!canAct && (
            <p className="note">Enter your name to change the ticket: every change is recorded with it.</p>
          )}
          {error && <p className="bad">{error}</p>}
        </section>
      )}

      <div className="grid-2">
        <div className="stack">
          <section className="card">
            <h2>Diagnosis</h2>
            <p className="note" style={{ marginBottom: 8 }}>
              As the RCA found it when the ticket was opened
              {t.diagnosis.reporter ? `, with the incident report of ${t.diagnosis.reporter}` : ""}.
            </p>
            <div>
              Suspected root cause: <strong>{t.service}</strong>
              {t.fault_type ? (
                <>
                  , <strong>{t.fault_type}</strong> fault
                </>
              ) : null}
              {t.confidence && (
                <span className={t.confidence === "high" ? "ok" : t.confidence === "low" ? "bad" : ""}>
                  {" "}
                  (confidence {t.confidence})
                </span>
              )}
            </div>
            <p className="evidence">{t.summary}</p>
            {t.diagnosis.report?.root_cause.confidence_reason && (
              <p className="note" style={{ marginTop: 6 }}>
                Why {t.confidence} confidence: {t.diagnosis.report.root_cause.confidence_reason}
              </p>
            )}
            <details className="step-output">
              <summary>The answer: ranked causes and evidence</summary>
              <Answer
                causes={t.diagnosis.causes}
                services={t.diagnosis.causes.map((c) => c.service)}
                fault={t.diagnosis.fault}
                evidence={t.diagnosis.evidence}
              />
            </details>
            {t.diagnosis.report && t.diagnosis.reporter && (
              <details className="step-output">
                <summary>The full incident report</summary>
                <ReportCard reporter={t.diagnosis.reporter} report={t.diagnosis.report} />
              </details>
            )}
          </section>
          <Checklist
            title="Remediation"
            steps={remediation}
            disabled={busy || !canAct}
            readOnly={demo}
            onCheck={(s, done) => act(() => api.checkStep(t.id, s.seq, actor, done))}
            onAdd={(text) => act(() => api.addStep(t.id, actor, "remediation", text))}
          />
          <Checklist
            title="Verification"
            steps={verification}
            disabled={busy || !canAct}
            readOnly={demo}
            onCheck={(s, done) => act(() => api.checkStep(t.id, s.seq, actor, done))}
            onAdd={(text) => act(() => api.addStep(t.id, actor, "verification", text))}
          />
        </div>
        <section className="card">
          <h2>Timeline</h2>
          <ol className="timeline">
            {t.events.map((e) => (
              <li key={e.id}>
                <div>
                  <strong>{e.actor}</strong> {describe(e)}
                  <span className="note" title={new Date(e.at).toLocaleString()}>
                    {" "}
                    · {ago(e.at)}
                  </span>
                </div>
                {e.body && e.kind !== "step" && e.kind !== "step added" && e.kind !== "created" && (
                  <blockquote>{e.body}</blockquote>
                )}
              </li>
            ))}
          </ol>
        </section>
      </div>
    </>
  );
}

function describe(e: TicketEvent): string {
  const d = e.data as Record<string, string | boolean | null>;
  switch (e.kind) {
    case "created":
      return d.run ? `opened the ticket from ${d.run}'s answer` : "opened the ticket";
    case "status":
      return `moved it from ${d.from} to ${d.to}`;
    case "assigned":
      return d.to ? `assigned it to ${d.to}` : "unassigned it";
    case "severity":
      return `changed the severity from ${String(d.from).toUpperCase()} to ${String(d.to).toUpperCase()}`;
    case "title":
      return `renamed it to "${d.to}"`;
    case "comment":
      return "commented";
    case "step":
      return `${d.done ? "checked" : "unchecked"} "${e.body}"`;
    case "step added":
      return `added a ${d.kind} step: "${e.body}"`;
  }
}

function Title(props: {
  ticket: Ticket;
  readOnly: boolean;
  disabled: boolean;
  onRename: (title: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(props.ticket.title);
  if (!editing) {
    return (
      <h1 style={{ display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
        #{props.ticket.id} {props.ticket.title}
        {!props.readOnly && (
          <button
            className="link-button"
            style={{ fontSize: 13 }}
            disabled={props.disabled}
            onClick={() => {
              setText(props.ticket.title);
              setEditing(true);
            }}
          >
            Rename
          </button>
        )}
      </h1>
    );
  }
  return (
    <form
      className="filters"
      onSubmit={(e) => {
        e.preventDefault();
        if (text.trim()) props.onRename(text.trim());
        setEditing(false);
      }}
    >
      <input className="input" style={{ flex: 1, minWidth: 240 }} value={text} autoFocus
             onChange={(e) => setText(e.target.value)} aria-label="Title" maxLength={200} />
      <button className="button primary" type="submit">Save</button>
      <button className="button" type="button" onClick={() => setEditing(false)}>Cancel</button>
    </form>
  );
}

function Assign(props: {
  current: string | null;
  me: string | null;
  disabled: boolean;
  onAssign: (assignee: string) => void;
}) {
  const [name, setName] = useState("");
  return (
    <form
      className="field"
      onSubmit={(e) => {
        e.preventDefault();
        if (ACTOR.test(name.trim())) props.onAssign(name.trim());
        setName("");
      }}
    >
      Assign to
      <input className="input" value={name} onChange={(e) => setName(e.target.value)}
             placeholder="a name" aria-label="Assign to" style={{ width: 120 }} />
      <button className="button" type="submit" disabled={props.disabled || !ACTOR.test(name.trim())}>
        Assign
      </button>
      {props.me && props.current !== props.me && (
        <button className="button" type="button" disabled={props.disabled}
                onClick={() => props.onAssign(props.me!)}>
          Take it
        </button>
      )}
      {props.current && (
        <button className="button" type="button" disabled={props.disabled}
                onClick={() => props.onAssign("")}>
          Unassign
        </button>
      )}
    </form>
  );
}

function Checklist(props: {
  title: string;
  steps: TicketStep[];
  disabled: boolean;
  readOnly: boolean;
  onCheck: (step: TicketStep, done: boolean) => void;
  onAdd: (text: string) => void;
}) {
  const [text, setText] = useState("");
  const done = props.steps.filter((s) => s.done).length;
  return (
    <section className="card">
      <div className="card-head">
        <h2>{props.title}</h2>
        <span className="note">
          {props.steps.length ? `${done} of ${props.steps.length} done` : "no steps"}
        </span>
      </div>
      <ul className="checklist">
        {props.steps.map((s) => (
          <li key={s.seq} className={s.done ? "done" : ""}>
            <label>
              <input type="checkbox" checked={s.done} disabled={props.disabled || props.readOnly}
                     onChange={(e) => props.onCheck(s, e.target.checked)} />
              <span>
                <strong>{s.text}</strong> {s.why}
                {s.risk && (
                  <span className={s.risk === "low" ? "note" : "bad"}> (risk {s.risk})</span>
                )}
                {s.done && s.done_by && (
                  <span className="note" style={{ display: "block", fontSize: 12 }}>
                    done by {s.done_by}
                    {s.done_at ? `, ${ago(s.done_at)}` : ""}
                  </span>
                )}
              </span>
            </label>
          </li>
        ))}
      </ul>
      {!props.readOnly && (
        <form
          className="filters"
          style={{ margin: "10px 0 0" }}
          onSubmit={(e) => {
            e.preventDefault();
            if (text.trim()) props.onAdd(text.trim());
            setText("");
          }}
        >
          <input className="input" style={{ flex: 1 }} value={text} onChange={(e) => setText(e.target.value)}
                 placeholder={`Add a ${props.title.toLowerCase()} step`} maxLength={1000}
                 aria-label={`New ${props.title.toLowerCase()} step`} />
          <button className="button" type="submit" disabled={props.disabled || !text.trim()}>
            Add
          </button>
        </form>
      )}
    </section>
  );
}
