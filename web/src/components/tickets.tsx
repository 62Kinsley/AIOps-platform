// Pieces of the tickets pages that other pages use too: labels, and the button that opens a
// ticket on an answer.

import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { ACTOR, useActor } from "../actor";
import { api, type Severity, type TicketStatus } from "../api";
import { useConfig } from "../config";
import { useApi } from "../useApi";

const SEVERITY: Record<Severity, { mark: string; label: string; className: string }> = {
  sev1: { mark: "▲▲", label: "SEV1", className: "bad" },
  sev2: { mark: "▲", label: "SEV2", className: "bad" },
  sev3: { mark: "●", label: "SEV3", className: "" },
  sev4: { mark: "○", label: "SEV4", className: "note" },
};

/** A severity, as text with a mark: never color alone. */
export function SeverityLabel({ severity }: { severity: Severity }) {
  const s = SEVERITY[severity];
  return (
    <span className={`sev ${s.className}`} title={`severity ${s.label}`}>
      <span className="mark" aria-hidden>
        {s.mark}
      </span>{" "}
      {s.label}
    </span>
  );
}

const STATUS_MARK: Record<TicketStatus, string> = {
  open: "○",
  investigating: "◔",
  mitigated: "◑",
  resolved: "✓",
  closed: "■",
};

export function StatusLabel({ status }: { status: TicketStatus }) {
  return (
    <span className={`badge status-${status}`}>
      <span aria-hidden>{STATUS_MARK[status]}</span> {status}
    </span>
  );
}

/** "3 min ago", "2 h ago", or the date. */
export function ago(iso: string, now: number = Date.now()): string {
  const s = Math.max(0, (now - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

/** The ticket of a run's answer to a case: a link to it, or a button that opens one. */
export function TicketButton({ run, caseId }: { run: string; caseId: string }) {
  const navigate = useNavigate();
  const { demo } = useConfig();
  const [actor, setActor] = useActor();
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const existing = useApi(() => api.tickets({ run, case_id: caseId }), `ticket-${run}-${caseId}`);
  const ticket = existing.data?.tickets[0];

  if (existing.loading && !existing.data) return null;
  if (ticket) {
    return (
      <span className="ticket-link">
        <Link to={`/tickets/${ticket.id}`}>Ticket #{ticket.id}</Link>{" "}
        <StatusLabel status={ticket.status} />
      </span>
    );
  }
  if (demo) return null; // opening one is a change
  const valid = ACTOR.test(actor);

  async function open() {
    if (!valid) {
      setAsking(true);
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const created = await api.openTicket(run, caseId, actor);
      navigate(`/tickets/${created.id}`);
    } catch (e) {
      setError((e as Error).message);
      setBusy(false);
    }
  }

  return (
    <span className="ticket-link">
      {asking && !valid && (
        <input
          className="input"
          autoFocus
          placeholder="Your name"
          value={actor}
          onChange={(e) => setActor(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && ACTOR.test(actor) && open()}
          aria-label="Your name, for the ticket's timeline"
        />
      )}
      <button className="button" onClick={open} disabled={busy || (asking && !valid)}>
        {busy ? "Opening…" : "Open a ticket"}
      </button>
      {error && <span className="bad">{error}</span>}
    </span>
  );
}
