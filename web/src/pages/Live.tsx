import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";

import {
  api,
  type CaseRow,
  type LiveAnswer,
  type LiveEvent,
  type LiveInfo,
  type Step,
  type Truth,
} from "../api";
import { dollars, seconds } from "../format";
import { paramsOf, runLabel } from "../runs";
import { useApi } from "../useApi";
import { Answer, StepCard, TruthPanel } from "./CaseReplay";
import { TicketButton } from "../components/tickets";

const MODEL_NAMES: Record<string, string> = {
  "claude-haiku-5-5": "Haiku 5.5",
  "claude-sonnet-5-5": "Sonnet 5.5",
  "claude-opus-5-5": "Opus 5.5",
};

export function Live() {
  const status = useApi(api.liveStatus, "live-status");
  const overview = useApi(api.overview, "overview");
  const runs = useApi(api.runs, "runs");
  const [dataset, setDataset] = useState("RE2-OB");
  const cases = useApi(
    () => api.cases([], { split: "test", perGroup: null, datasets: [dataset] }),
    `live-cases-${dataset}`,
  );
  const [caseId, setCaseId] = useState("");
  const [model, setModel] = useState("claude-haiku-5-5");
  const [effort, setEffort] = useState("medium");
  const [session, setSession] = useState<LiveInfo | null>(null);
  const [steps, setSteps] = useState<Step[]>([]);
  const [done, setDone] = useState<{ error: string | null; answer: LiveAnswer } | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [truth, setTruth] = useState<Truth | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const source = useRef<EventSource | null>(null);

  // the case list of the chosen dataset: pick one when it changes
  useEffect(() => {
    const list = cases.data ?? [];
    if (list.length && !list.some((c) => c.case_id === caseId)) setCaseId(list[0].case_id);
  }, [cases.data]);

  // a session already running (from another tab, say): follow it
  useEffect(() => {
    const active = status.data?.active;
    if (active && !session) follow(active);
  }, [status.data]);

  useEffect(() => () => source.current?.close(), []);

  const running = !!session && !done;
  useEffect(() => {
    if (!running) return;
    const begun = Date.now();
    const timer = setInterval(() => setElapsed((Date.now() - begun) / 1000), 500);
    return () => clearInterval(timer);
  }, [running, session?.id]);

  // what a case costs with each model, from the runs so far
  const costs = useMemo(() => {
    const byModel: Record<string, number[]> = {};
    for (const r of runs.data ?? []) {
      const m = r.params?.model;
      if (typeof m === "string" && r.cost_usd !== null && r.params?.effort === "medium") {
        (byModel[m] ??= []).push(r.cost_usd);
      }
    }
    return Object.fromEntries(
      Object.entries(byModel).map(([m, v]) => [m, v.reduce((a, b) => a + b, 0) / v.length]),
    );
  }, [runs.data]);

  function follow(info: LiveInfo) {
    source.current?.close();
    setSession(info);
    setSteps([]);
    setDone(null);
    setTruth(null);
    setElapsed(0);
    const events = api.liveEvents(info.id);
    source.current = events;
    events.onmessage = (message) => {
      const event = JSON.parse(message.data) as LiveEvent;
      if (event.type === "step") {
        setSteps((list) => {
          const rest = list.filter((s) => s.seq !== event.step.seq);
          return [...rest, event.step].sort((a, b) => a.seq - b.seq);
        });
      } else if (event.type === "done") {
        setDone({ error: event.error, answer: event.answer });
        events.close();
      }
    };
    events.onerror = () => {
      if (events.readyState === EventSource.CLOSED) setFailure("lost the connection to the session");
    };
  }

  async function start() {
    setFailure(null);
    try {
      follow(await api.liveStart(caseId, model, effort));
    } catch (error) {
      setFailure((error as Error).message);
    }
  }

  function random() {
    const list = cases.data ?? [];
    if (list.length) setCaseId(list[Math.floor(Math.random() * list.length)].case_id);
  }

  const label = (name: string) => runLabel(name, paramsOf(runs.data ?? [], name));
  const answer = done?.answer;
  let number = 0;

  return (
    <>
      <div className="page-head">
        <h1>Live run</h1>
        <p className="subtitle">
          Runs the agent on one case now, through <code>claude -p</code> with the same seven tools
          and isolation as the evaluation. It uses your plan's quota; one session at a time. The
          run is recorded and appears in the replay view.
        </p>
      </div>

      {status.data && !status.data.enabled && (
        <div className="card error-box">
          Live sessions are off: start the server with a data directory.
        </div>
      )}

      <section className="card" style={{ marginBottom: 16 }}>
        <div className="filters" style={{ margin: 0 }}>
          <label className="field">
            Dataset
            <select value={dataset} onChange={(e) => setDataset(e.target.value)} disabled={running}>
              {overview.data?.datasets.map((d) => (
                <option key={d.dataset}>{d.dataset}</option>
              ))}
            </select>
          </label>
          <label className="field">
            Case
            <select value={caseId} onChange={(e) => setCaseId(e.target.value)} disabled={running}>
              {(cases.data ?? []).map((c: CaseRow) => (
                <option key={c.case_id}>{c.case_id}</option>
              ))}
            </select>
          </label>
          <button className="button" onClick={random} disabled={running}>
            Random case
          </button>
          <label className="field">
            Model
            <select value={model} onChange={(e) => setModel(e.target.value)} disabled={running}>
              {(status.data?.models ?? Object.keys(MODEL_NAMES)).map((m) => (
                <option key={m} value={m}>
                  {MODEL_NAMES[m] ?? m}
                  {costs[m] !== undefined ? ` (about ${dollars(costs[m])} a case)` : ""}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Effort
            <select value={effort} onChange={(e) => setEffort(e.target.value)} disabled={running}>
              {(status.data?.efforts ?? ["low", "medium", "high"]).map((e) => (
                <option key={e}>{e}</option>
              ))}
            </select>
          </label>
          <button
            className="button primary"
            onClick={start}
            disabled={running || !caseId || !status.data?.enabled}
          >
            {running ? "Running…" : "Start"}
          </button>
        </div>
        {failure && <p className="bad">{failure}</p>}
      </section>

      {session && (
        <section className="card">
          <div className="card-head">
            <div>
              <h2>
                {label(session.run)} on{" "}
                <Link to={`/cases/${session.case_id}`}>{session.case_id}</Link>
              </h2>
              <p className="note">
                {running
                  ? `Running, ${seconds(elapsed)}`
                  : answer
                    ? `${answer.tool_calls ?? 0} tool calls, ${seconds(answer.seconds)}, ${dollars(
                        answer.cost_usd,
                      )}`
                    : "Ended"}
              </p>
            </div>
            {done && (
              <button
                className="button"
                disabled={!!truth}
                onClick={async () => setTruth(await api.truth(session.case_id))}
              >
                {truth ? "Answer revealed" : "Reveal the answer"}
              </button>
            )}
          </div>
          {truth && (
            <div style={{ marginBottom: 12 }}>
              <TruthPanel
                truth={{
                  ...truth,
                  results: Object.fromEntries(
                    Object.entries(truth.results).filter(([r]) => r === session.run),
                  ),
                }}
                label={label}
              />
            </div>
          )}
          {done?.error && <p className="bad">{done.error}</p>}
          <ol className="steps">
            {steps.map((step) =>
              step.kind === "answer" ? null : (
                <StepCard key={step.seq} step={step} number={++number} />
              ),
            )}
          </ol>
          {answer?.services && done && !done.error && (
            <div style={{ marginTop: 8 }}>
              <TicketButton run={session.run} caseId={session.case_id} />
            </div>
          )}
          {answer?.services && (
            <div style={{ marginTop: 8 }}>
              <Answer
                causes={answer.root_causes}
                services={answer.services}
                fault={answer.fault}
                evidence={answer.evidence}
              />
            </div>
          )}
          {running && !steps.length && <p className="note">Starting the session…</p>}
        </section>
      )}
    </>
  );
}
