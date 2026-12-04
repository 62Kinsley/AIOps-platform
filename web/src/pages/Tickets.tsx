import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { api, SEVERITIES, STATUSES, type TicketStatus } from "../api";
import { ago, SeverityLabel, StatusLabel } from "../components/tickets";
import { useConfig } from "../config";
import { useApi } from "../useApi";

// the status filter: the active ones by default
const VIEWS: { key: string; label: string; statuses: TicketStatus[] }[] = [
  { key: "active", label: "Active", statuses: ["open", "investigating", "mitigated"] },
  ...STATUSES.map((s) => ({ key: s, label: s[0].toUpperCase() + s.slice(1), statuses: [s] })),
  { key: "all", label: "All", statuses: [] },
];

export function Tickets() {
  const [search, setSearch] = useSearchParams();
  const { demo } = useConfig();
  const view = VIEWS.find((v) => v.key === search.get("view")) ?? VIEWS[0];
  const severity = search.get("severity") ?? "";
  const assignee = search.get("assignee"); // "" = unassigned, null = anyone
  const [text, setText] = useState(search.get("q") ?? "");
  const q = search.get("q") ?? "";

  function set(key: string, value: string | null) {
    const next = new URLSearchParams(search);
    if (value === null) next.delete(key);
    else next.set(key, value);
    setSearch(next, { replace: true });
  }

  const filters = {
    status: view.statuses,
    severity: severity ? [severity] : [],
    assignee,
    q: q || null,
  };
  const list = useApi(() => api.tickets(filters), JSON.stringify(filters));
  const counts = list.data?.counts;
  const tickets = list.data?.tickets ?? [];
  const total = counts ? Object.values(counts).reduce((a, b) => a + b, 0) : 0;
  const active = counts ? counts.open + counts.investigating + counts.mitigated : 0;

  return (
    <>
      <div className="page-head">
        <h1>Tickets</h1>
        <p className="subtitle">
          Incidents opened from the RCA answers. Each keeps the diagnosis as it was when it was
          opened, a checklist from its incident report, and a timeline of who did what. Like a
          case's page, a ticket shows what the investigation found, not the ground truth.
        </p>
        {demo && (
          <p className="subtitle">
            The tickets here are examples: opened on the agents' real answers, then worked by
            made-up people to show how a ticket moves.
          </p>
        )}
      </div>

      <div className="filters">
        <div className="chips" role="group" aria-label="Status">
          {VIEWS.map((v) => {
            const n = !counts
              ? null
              : v.key === "active"
                ? active
                : v.key === "all"
                  ? total
                  : counts[v.key as TicketStatus];
            return (
              <button
                key={v.key}
                className="chip"
                aria-pressed={v.key === view.key}
                onClick={() => set("view", v.key === "active" ? null : v.key)}
              >
                {v.label}
                {n !== null && <span className="note">{n}</span>}
              </button>
            );
          })}
        </div>
      </div>
      <div className="filters">
        <label className="field">
          Severity
          <select value={severity} onChange={(e) => set("severity", e.target.value || null)}>
            <option value="">Any</option>
            {SEVERITIES.map((s) => (
              <option key={s} value={s}>
                {s.toUpperCase()}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Assignee
          <select
            value={assignee === null ? "*" : assignee === "" ? "-" : "name"}
            onChange={(e) =>
              set("assignee", e.target.value === "*" ? null : e.target.value === "-" ? "" : assignee || "")
            }
          >
            <option value="*">Anyone</option>
            <option value="-">Unassigned</option>
            {assignee && <option value="name">{assignee}</option>}
          </select>
        </label>
        <form
          className="field"
          onSubmit={(e) => {
            e.preventDefault();
            set("q", text.trim() || null);
          }}
        >
          <input
            className="input"
            type="search"
            placeholder="Search: title, service, case, #id"
            value={text}
            onChange={(e) => setText(e.target.value)}
            aria-label="Search the tickets"
          />
        </form>
      </div>

      {list.error && <div className="card error-box">{list.error}</div>}
      <section className={`card${list.loading ? " loading" : ""}`}>
        {list.data && !tickets.length ? (
          <div className="empty">
            {total ? (
              "No ticket matches these filters."
            ) : (
              <>
                No tickets yet. Open one from a case's replay, under an agent's answer, or from
                the command line: <code>aiops-dashboard tickets RUN</code>.
              </>
            )}
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th className="num">#</th>
                  <th>Severity</th>
                  <th>Title</th>
                  <th>Status</th>
                  <th>Assignee</th>
                  <th className="num">Checklist</th>
                  <th>Case</th>
                  <th>Updated</th>
                </tr>
              </thead>
              <tbody>
                {tickets.map((t) => (
                  <tr key={t.id}>
                    <td className="num">
                      <Link to={`/tickets/${t.id}`}>{t.id}</Link>
                    </td>
                    <td>
                      <SeverityLabel severity={t.severity} />
                    </td>
                    <td style={{ whiteSpace: "normal", minWidth: 220 }}>
                      <Link to={`/tickets/${t.id}`}>{t.title}</Link>
                      <div className="note" style={{ fontSize: 12 }}>
                        {t.system}
                        {t.confidence ? ` · confidence ${t.confidence}` : ""}
                      </div>
                    </td>
                    <td>
                      <StatusLabel status={t.status} />
                    </td>
                    <td>
                      {t.assignee ? (
                        <button className="link-button" onClick={() => set("assignee", t.assignee)}>
                          {t.assignee}
                        </button>
                      ) : (
                        <span className="note">–</span>
                      )}
                    </td>
                    <td className="num">{t.steps ? `${t.steps_done} / ${t.steps}` : "–"}</td>
                    <td>
                      <Link to={`/cases/${t.case_id}`}>{t.case_id}</Link>
                    </td>
                    <td title={new Date(t.updated).toLocaleString()}>{ago(t.updated)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
