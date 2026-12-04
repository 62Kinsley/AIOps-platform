import { useEffect, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";

import { api, type Judgment, type Report, type RunResult, type Session, type Step, type Truth } from "../api";
import { Outcome } from "../components/charts";
import { TicketButton } from "../components/tickets";
import { count, dollars, duration, seconds } from "../format";
import { isAgent, paramsOf, runLabel, toolName, toolServer } from "../runs";
import { useApi } from "../useApi";

// per model, the current version's answer: v4 (case ids that don't name the dataset) where
// the case has one, else v3
const PREFERRED = ["opus", "sonnet", "haiku"].map((model) =>
  ["v4", "v3"].map((version) => `agent-${model}-5-5-medium-${version}`));
const MAX_RUNS = 3;
const STEP_MS = 900;

export function CaseReplay() {
  const { caseId = "" } = useParams();
  // ?step=N opens the replay at step N (?step=all: every step)
  const [search] = useSearchParams();
  const start = search.get("step") === "all" ? Infinity : Number(search.get("step")) || 0;
  const info = useApi(() => api.case(caseId), `case-${caseId}`);
  const runs = useApi(api.runs, "runs");
  const [picked, setPicked] = useState<string[] | null>(null);
  const [truth, setTruth] = useState<Truth | null>(null);
  const [shown, setShown] = useState(start);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    setPicked(null);
    setTruth(null);
    setShown(start);
    setPlaying(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [caseId]);

  const agentRuns = (info.data?.runs ?? []).filter(isAgent);
  // ?run=NAME opens the case on that run (a ticket links here so)
  const asked = search.getAll("run").filter((r) => agentRuns.includes(r));
  const defaults = asked.length
    ? asked
    : PREFERRED.flatMap((versions) => versions.find((r) => agentRuns.includes(r)) ?? []);
  const chosen = picked ?? (defaults.length ? defaults : agentRuns.slice(0, 1));
  const sessions = useApi(
    () => Promise.all(chosen.map((r) => api.session(caseId, r))),
    JSON.stringify([caseId, chosen]),
  );
  const label = (name: string) => runLabel(name, paramsOf(runs.data ?? [], name));
  const longest = Math.max(0, ...(sessions.data ?? []).map((s) => s.steps.length));

  useEffect(() => {
    if (!playing) return;
    if (shown >= longest) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => setShown((n) => n + 1), STEP_MS);
    return () => clearTimeout(timer);
  }, [playing, shown, longest]);

  function toggle(name: string) {
    if (chosen.includes(name)) setPicked(chosen.filter((r) => r !== name));
    else if (chosen.length < MAX_RUNS) setPicked([...chosen, name]);
    setShown(0);
    setPlaying(false);
  }

  async function reveal() {
    setTruth(await api.truth(caseId));
  }

  // ?reveal=1 opens the case with its answer shown
  useEffect(() => {
    if (search.get("reveal")) reveal();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [caseId]);

  if (info.error) return <div className="card error-box">{info.error}</div>;
  const c = info.data;

  return (
    <>
      <div className="page-head">
        <p className="note">
          <Link to="/cases">Cases</Link> / {caseId}
        </p>
        <h1>Incident {caseId}</h1>
        {c && (
          <div className="case-head">
            <span>
              <strong>{c.system}</strong> ({c.dataset}, {c.split} split)
            </span>
            <span>
              Telemetry: <strong>{c.sources.join(", ")}</strong>
            </span>
            <span>
              Window <strong>{duration(c.duration_s)}</strong>, alert after{" "}
              <strong>{duration(c.alert_s)}</strong>
            </span>
            <span>
              <strong>{c.candidates.length}</strong> candidate services
            </span>
          </div>
        )}
      </div>

      <section className="card stack" style={{ marginBottom: 16 }}>
        <div className="filters" style={{ margin: 0 }}>
          <span className="note">Agent runs (up to {MAX_RUNS}):</span>
          <div className="chips">
            {agentRuns.map((r) => (
              <button
                key={r}
                className="chip"
                aria-pressed={chosen.includes(r)}
                disabled={!chosen.includes(r) && chosen.length >= MAX_RUNS}
                onClick={() => toggle(r)}
              >
                {label(r)}
              </button>
            ))}
            {!agentRuns.length && <span className="note">No agent has run this case.</span>}
          </div>
        </div>
        <div className="replay-controls">
          <button
            className="button primary"
            disabled={!longest}
            onClick={() => {
              if (shown >= longest) setShown(0);
              setPlaying(!playing);
            }}
          >
            {playing ? "Pause" : shown >= longest && longest ? "Replay" : "Play"}
          </button>
          <button
            className="button"
            disabled={shown >= longest}
            onClick={() => {
              setPlaying(false);
              setShown((n) => n + 1);
            }}
          >
            Next step
          </button>
          <button
            className="button"
            disabled={shown >= longest}
            onClick={() => {
              setPlaying(false);
              setShown(longest);
            }}
          >
            Show all
          </button>
          <span className="note">
            Step {Math.min(shown, longest)} of {longest}
          </span>
          <span style={{ flex: 1 }} />
          <button className="button" onClick={reveal} disabled={!!truth}>
            {truth ? "Answer revealed" : "Reveal the answer"}
          </button>
        </div>
        {truth && <TruthPanel truth={truth} label={label} />}
      </section>

      {sessions.error && <div className="card error-box">{sessions.error}</div>}
      <div className={`sessions${sessions.loading ? " loading" : ""}`}>
        {(sessions.data ?? []).map((s) => (
          <SessionColumn
            key={s.run}
            session={s}
            caseId={caseId}
            label={label(s.run)}
            shown={shown}
            result={truth?.results[s.run]}
            judgments={truth?.judgments?.[s.run]}
          />
        ))}
      </div>
    </>
  );
}

export function TruthPanel({ truth, label }: { truth: Truth; label: (name: string) => string }) {
  const baselines = Object.entries(truth.results).filter(([run]) => !isAgent(run));
  return (
    <div className="truth">
      <div>
        Root cause: <strong>{truth.root_cause_service}</strong>, {truth.fault_description} (fault
        type <strong>{truth.fault_type}</strong>
        {truth.indicator ? `, indicator ${truth.indicator}` : ""})
      </div>
      {baselines.map(([run, r]) => (
        <div key={run} className="note">
          {label(run)} ranked it {r.rank === null ? "nowhere in its top 20" : `#${r.rank}`}.
        </div>
      ))}
    </div>
  );
}

function SessionColumn(props: {
  session: Session;
  caseId: string;
  label: string;
  shown: number;
  result: RunResult | undefined;
  judgments: Judgment[] | undefined;
}) {
  const { session, shown, result } = props;
  const steps = session.steps.slice(0, shown);
  return (
    <section className="card">
      <div className="session-head">
        <h2>{props.label}</h2>
        <span className="note">
          {count(session.tool_calls, 0)} tool calls, {seconds(session.seconds)},{" "}
          {dollars(session.cost_usd)}
          {session.refused_calls ? `, ${session.refused_calls} refused` : ""}
        </span>
        {result && (
          <span>
            <Outcome
              right={result.rank === 1}
              label={result.rank === null ? "root cause not ranked" : `root cause #${result.rank}`}
            />
            {" · "}
            <Outcome right={result.fault_right} label={`fault: ${result.fault ?? "none"}`} />
          </span>
        )}
      </div>
      {session.error && <div className="error-box">{session.error}</div>}
      {!session.error && session.services.length > 0 && (
        <div style={{ margin: "4px 0 8px" }}>
          <TicketButton run={session.run} caseId={props.caseId} />
        </div>
      )}
      <ol className="steps">
        {steps.map((step, i) =>
          step.kind === "answer" ? (
            <li key={step.seq}>
              <Answer
                causes={session.root_causes}
                services={session.services}
                fault={session.fault}
                evidence={session.evidence}
              />
            </li>
          ) : (
            <StepCard key={step.seq} step={step} number={i + 1} />
          ),
        )}
      </ol>
      {!steps.length && <p className="note">Press Play to replay the investigation.</p>}
      {shown >= session.steps.length &&
        (session.reports ?? []).map((r) => (
          <ReportCard key={r.reporter} reporter={r.reporter} report={r.report} />
        ))}
      {(props.judgments ?? []).map((j) => (
        <JudgeCard key={j.judge} judgment={j} />
      ))}
    </section>
  );
}

const CHECK = { supported: "✓", contradicted: "✗", not_found: "?" } as const;

/** The incident report written after the investigation: its claims checked against the tool
 * outputs, the remediation and how to verify it. It holds no ground truth. */
export function ReportCard({ reporter, report }: { reporter: string; report: Report }) {
  const rc = report.root_cause;
  const supported = report.evidence.filter((e) => e.check === "supported").length;
  return (
    <div className="answer" style={{ marginTop: 8 }}>
      <div>
        <strong>Incident report</strong> <span className="note">({reporter})</span>:{" "}
        <strong>{rc.service}</strong>, {rc.fault_type} fault{" "}
        <span className={rc.confidence === "high" ? "ok" : rc.confidence === "low" ? "bad" : ""}>
          (confidence {rc.confidence})
        </span>
      </div>
      <p className="evidence">{report.summary}</p>
      <div className="panel-title" style={{ marginTop: 8 }}>Remediation</div>
      <ol style={{ margin: "4px 0 0", paddingLeft: 20, fontSize: 13 }}>
        {report.remediation.map((step, i) => (
          <li key={i}>
            <strong>{step.action}</strong> {step.why}{" "}
            <span className={step.risk === "low" ? "note" : "bad"}>(risk {step.risk})</span>
          </li>
        ))}
      </ol>
      <details className="step-output">
        <summary>Verification</summary>
        <ul style={{ margin: "6px 0 0", paddingLeft: 18, fontSize: 13 }}>
          {report.verification.map((v, i) => <li key={i}>{v}</li>)}
        </ul>
      </details>
      <details className="step-output">
        <summary>
          Evidence: {supported} of {report.evidence.length} claims found in the tool outputs
        </summary>
        <ul style={{ margin: "6px 0 0", paddingLeft: 18, fontSize: 13 }}>
          {report.evidence.map((e, i) => (
            <li key={i}>
              <span className={e.check === "supported" ? "ok" : "bad"}>
                <span className="mark" aria-hidden>{CHECK[e.check]}</span>{" "}
                {e.check.replace("_", " ")}
              </span>
              : {e.claim}
              {e.calls.length > 0 && <span className="note"> (calls {e.calls.join(", ")})</span>}
              {e.check !== "supported" && e.note && <span className="note"> ({e.note})</span>}
            </li>
          ))}
        </ul>
      </details>
      <details className="step-output">
        <summary>Timeline, impact and what was ruled out</summary>
        <div className="table-wrap" style={{ marginTop: 6 }}>
          <table>
            <thead><tr><th className="num">t (s)</th><th>Service</th><th>Event</th></tr></thead>
            <tbody>
              {report.timeline.map((e, i) => (
                <tr key={i}>
                  <td className="num">{e.t_s}</td>
                  <td>{e.service}</td>
                  <td style={{ whiteSpace: "normal" }}>{e.event}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <ul style={{ margin: "6px 0 0", paddingLeft: 18, fontSize: 13 }}>
          {report.impact.map((x, i) => <li key={`i${i}`}><strong>{x.service}</strong>: {x.symptom}</li>)}
          {report.ruled_out.map((x, i) => (
            <li key={`r${i}`}>Ruled out <strong>{x.service}</strong>: {x.reason}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

const VERDICTS: Record<string, { label: string; right: boolean | null }> = {
  right_for_right_reasons: { label: "right for the right reasons", right: true },
  right_for_weak_reasons: { label: "right, but weakly argued", right: null },
  right_for_wrong_reasons: { label: "right for the wrong reasons", right: false },
  wrong_answer: { label: "wrong answer", right: false },
};
const SUPPORT = { supported: "✓", contradicted: "✗", not_found: "?" } as const;

/** What an LLM judge found of the answer: shown only once the truth is revealed. */
export function JudgeCard({ judgment }: { judgment: Judgment }) {
  const verdict = VERDICTS[judgment.verdict] ?? { label: judgment.verdict, right: null };
  const supported = judgment.claims.filter((c) => c.support === "supported").length;
  return (
    <div className="answer" style={{ marginTop: 8 }}>
      <div>
        <strong>Judge</strong> <span className="note">({judgment.judge})</span>:{" "}
        <span className={verdict.right === true ? "ok" : verdict.right === false ? "bad" : ""}>
          <span className="mark" aria-hidden>
            {verdict.right === true ? "✓" : verdict.right === false ? "✗" : "~"}
          </span>{" "}
          {verdict.label}
        </span>
      </div>
      <div className="note" style={{ fontSize: 12 }}>
        root cause {judgment.root_cause_reasoning} · fault type {judgment.fault_type_reasoning} ·
        mechanism {judgment.mechanism}
        {judgment.relies_on_prior ? " · relies on prior knowledge" : ""}
      </div>
      <p className="evidence">{judgment.rationale}</p>
      <details className="step-output">
        <summary>
          Claims: {supported} of {judgment.claims.length} found in the tool outputs
        </summary>
        <ul style={{ margin: "6px 0 0", paddingLeft: 18, fontSize: 13 }}>
          {judgment.claims.map((c, i) => (
            <li key={i}>
              <span className={c.support === "supported" ? "ok" : "bad"}>
                <span className="mark" aria-hidden>{SUPPORT[c.support]}</span>{" "}
                {c.support.replace("_", " ")}
              </span>
              : {c.claim} {c.note && <span className="note">({c.note})</span>}
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}

export function StepCard({ step, number }: { step: Step; number: number }) {
  if (step.kind === "note") {
    return (
      <li className="step">
        <div className="step-title">
          <span className="step-num">{number}</span>
          <span className="note">The model wrote:</span>
        </div>
        <p style={{ margin: "4px 0 0" }}>{step.output}</p>
      </li>
    );
  }
  const refused = !!step.output?.includes("No such tool available");
  const args = Object.entries(step.input ?? {}).filter(([k]) => k !== "case_id");
  return (
    <li className={`step${step.is_error ? " error" : ""}`}>
      <div className="step-title">
        <span className="step-num">{number}</span>
        <span className="step-tool">{toolName(step.tool)}</span>
        <span className="badge">{toolServer(step.tool)}</span>
        {refused && <span className="bad">✗ refused: the session has no such tool</span>}
        {step.is_error && !refused && <span className="bad">✗ tool error</span>}
        {step.running && <span className="note">running…</span>}
      </div>
      {args.length > 0 && (
        <div className="step-args">
          {args.map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`).join("  ")}
        </div>
      )}
      {step.output && !refused && (
        <details className="step-output">
          <summary>Result, {(step.output.length / 1024).toFixed(1)} KB</summary>
          <pre>{pretty(step.output)}</pre>
        </details>
      )}
    </li>
  );
}

export function Answer(props: {
  causes: { service: string; metric: string }[] | null | undefined;
  services: string[];
  fault: string | null | undefined;
  evidence: string | null | undefined;
}) {
  const causes = props.causes ?? props.services.map((service) => ({ service, metric: "unknown" }));
  return (
    <div className="answer">
      <strong>Answer</strong>
      <ol>
        {causes.map((c, i) => (
          <li key={`${c.service}-${i}`}>
            {c.service} <span className="note">({c.metric})</span>
          </li>
        ))}
      </ol>
      <div>
        Fault type: <strong>{props.fault ?? "none"}</strong>
      </div>
      {props.evidence && <p className="evidence">{props.evidence}</p>}
    </div>
  );
}

function pretty(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}
