import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";

import {
  api,
  type CaseRow,
  type ChatEvent,
  type ChatInfo,
  type LiveAnswer,
  type Step,
  type Truth,
} from "../api";
import { seconds } from "../format";
import { toolName } from "../runs";
import { useApi } from "../useApi";

const MODEL_NAMES: Record<string, string> = {
  "claude-haiku-5-5": "Haiku 5.5",
  "claude-sonnet-5-5": "Sonnet 5.5",
  "claude-opus-5-5": "Opus 5.5",
};

interface Turn {
  turn: number;
  text: string;
  steps: Step[];
  reply?: { text: string; answer: LiveAnswer };
}

/** The conversation, from the chat's events: one turn per message of the engineer. */
function turnsOf(events: ChatEvent[]): Turn[] {
  const turns: Turn[] = [];
  for (const event of events) {
    if (event.type === "user") turns.push({ turn: event.turn, text: event.text, steps: [] });
    const turn = turns.find((t) => "turn" in event && t.turn === event.turn);
    if (!turn) continue;
    if (event.type === "step") {
      turn.steps = [...turn.steps.filter((s) => s.seq !== event.step.seq), event.step].sort(
        (a, b) => a.seq - b.seq,
      );
    } else if (event.type === "reply") {
      turn.reply = { text: event.reply, answer: event.answer };
    }
  }
  return turns;
}

/** What the screen shows now, for a recording without sound (?captions). */
function caption(turns: Turn[], busy: boolean, truth: Truth | null): string {
  const first = turns[0]?.reply?.answer;
  if (!turns.length) {
    return "1 · An on-call engineer asks the RCA agent about an incident. The agent is told only the incident's public id.";
  }
  if (turns.length === 1 && busy) {
    return "2 · The agent investigates through seven read-only tools: overview, anomaly detection, metrics, logs, traces, topology and runbooks.";
  }
  if (turns.length === 1 && !truth) {
    return "3 · The agent answers: the root-cause service, the fault type and the evidence for them.";
  }
  if (turns.length === 1 && truth && first) {
    const right = first.root_causes?.[0]?.service === truth.root_cause_service;
    return right
      ? "4 · The ground truth, which the agent never sees, confirms the root cause."
      : "4 · The ground truth, which the agent never sees, shows that the root cause was missed.";
  }
  return busy
    ? "5 · A follow-up question continues the same conversation, with the same tools."
    : "5 · The agent answers the follow-up from its evidence, and checks more where it needs to.";
}

export function Chat() {
  const [search] = useSearchParams();
  const captions = search.get("captions") !== null;
  const status = useApi(api.chatStatus, "chat-status");
  const overview = useApi(api.overview, "overview");
  const [dataset, setDataset] = useState("RE2-OB");
  const cases = useApi(
    () => api.cases([], { split: "test", perGroup: null, datasets: [dataset] }),
    `chat-cases-${dataset}`,
  );
  const [caseId, setCaseId] = useState("");
  const [model, setModel] = useState("claude-opus-5-5");
  const [effort, setEffort] = useState("medium");
  const [chat, setChat] = useState<ChatInfo | null>(null);
  const [events, setEvents] = useState<ChatEvent[]>([]);
  const [draft, setDraft] = useState("");
  const [failure, setFailure] = useState<string | null>(null);
  const [truth, setTruth] = useState<Truth | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const source = useRef<EventSource | null>(null);
  const end = useRef<HTMLDivElement | null>(null);

  const incident = useApi(
    () => (caseId ? api.chatIncident(caseId) : Promise.resolve(null)),
    `chat-incident-${caseId}`,
  );

  // the case list of the chosen dataset: pick one when it changes
  useEffect(() => {
    const list = cases.data ?? [];
    if (list.length && !list.some((c) => c.case_id === caseId)) setCaseId(list[0].case_id);
  }, [cases.data]);

  // before a chat: the first message asks what the evaluation asks
  useEffect(() => {
    if (!chat && incident.data) setDraft(incident.data.message);
  }, [incident.data, chat]);

  // a chat already open (from another tab, say): follow it
  useEffect(() => {
    const open = status.data?.open;
    if (open && !chat) follow(open);
  }, [status.data]);

  useEffect(() => () => source.current?.close(), []);

  const turns = useMemo(() => turnsOf(events), [events]);
  const closed = events.find((e) => e.type === "closed") as
    | Extract<ChatEvent, { type: "closed" }>
    | undefined;
  const last = turns[turns.length - 1];
  const busy = !!last && !last.reply && !closed;
  const first = turns[0]?.reply?.answer;

  useEffect(() => {
    if (!busy) return;
    const begun = Date.now();
    setElapsed(0);
    const timer = setInterval(() => setElapsed((Date.now() - begun) / 1000), 500);
    return () => clearInterval(timer);
  }, [busy, last?.turn]);

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [events.length]);

  function follow(info: ChatInfo) {
    source.current?.close();
    setChat(info);
    setDataset(info.case_id.split("-").slice(0, 2).join("-")); // RE2-OB-0123abcd -> RE2-OB
    setCaseId(info.case_id);
    setModel(info.model);
    setEffort(info.effort);
    setEvents([]);
    setTruth(null);
    const stream = api.chatEvents(info.id);
    source.current = stream;
    stream.onmessage = (message) => {
      const event = JSON.parse(message.data) as ChatEvent;
      setEvents((list) => [...list, event]);
      if (event.type === "closed") stream.close();
    };
    stream.onerror = () => {
      if (stream.readyState === EventSource.CLOSED) setFailure("lost the connection to the chat");
    };
  }

  async function send() {
    const text = draft.trim();
    if (!text) return;
    setFailure(null);
    try {
      if (!chat) follow(await api.chatStart(caseId, model, effort, text));
      else await api.chatSend(chat.id, text);
      setDraft("");
    } catch (error) {
      setFailure((error as Error).message);
    }
  }

  async function restart() {
    source.current?.close();
    if (chat && !closed) await api.chatClose(chat.id).catch(() => undefined);
    setChat(null);
    setEvents([]);
    setTruth(null);
    setFailure(null);
    if (incident.data) setDraft(incident.data.message);
  }

  const open = !!chat && !closed;
  const causes = first?.root_causes ?? [];
  const suggestions = first
    ? [
        causes[1] ? `Why ${causes[0].service} and not ${causes[1].service}?` : null,
        "Which services only show symptoms, and how can you tell?",
        "What should the on-call engineer do to fix it?",
      ].filter((s): s is string => !!s && !turns.some((t) => t.text === s))
    : [];

  return (
    <>
      <div className="page-head">
        <h1>Chat with the agent</h1>
        <p className="subtitle">
          Ask the RCA agent about an incident. It investigates through the same seven read-only
          tools as in the evaluation, with the same isolation, and answers with the root cause,
          the fault type and its evidence. Then ask it follow-up questions in the same
          conversation. It runs on your plan's quota.
        </p>
      </div>

      {status.data && !status.data.enabled && (
        <div className="card error-box">Chats are off: start the server with a data directory.</div>
      )}

      <section className="card" style={{ marginBottom: 16 }}>
        <div className="filters" style={{ margin: 0 }}>
          <label className="field">
            Dataset
            <select value={dataset} onChange={(e) => setDataset(e.target.value)} disabled={open}>
              {overview.data?.datasets.map((d) => (
                <option key={d.dataset}>{d.dataset}</option>
              ))}
            </select>
          </label>
          <label className="field">
            Incident
            <select value={caseId} onChange={(e) => setCaseId(e.target.value)} disabled={open}>
              {(cases.data ?? []).map((c: CaseRow) => (
                <option key={c.case_id}>{c.case_id}</option>
              ))}
            </select>
          </label>
          <label className="field">
            Model
            <select value={model} onChange={(e) => setModel(e.target.value)} disabled={open}>
              {(status.data?.models ?? Object.keys(MODEL_NAMES)).map((m) => (
                <option key={m} value={m}>
                  {MODEL_NAMES[m] ?? m}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            Effort
            <select value={effort} onChange={(e) => setEffort(e.target.value)} disabled={open}>
              {(status.data?.efforts ?? ["low", "medium", "high"]).map((e) => (
                <option key={e}>{e}</option>
              ))}
            </select>
          </label>
          {chat && (
            <button className="button" onClick={restart} disabled={busy}>
              New chat
            </button>
          )}
        </div>
        <p className="note" style={{ margin: "8px 0 0" }}>
          The agent is told only the public id
          {chat || incident.data ? (
            <>
              {" "}
              (<code>{chat?.public_id ?? incident.data?.public_id}</code>,{" "}
              {chat?.system ?? incident.data?.system})
            </>
          ) : null}
          : not the dataset, and nothing of the answer.
        </p>
      </section>

      <section className="card chat">
        <div className="chat-log">
          {!turns.length && (
            <p className="note chat-empty">
              The first message names the incident. Edit it or send it as it is.
            </p>
          )}
          {turns.map((turn, i) => (
            <div key={turn.turn} className="chat-turn">
              <div className="chat-row user">
                <div className="bubble user">
                  <div className="bubble-who">You</div>
                  {turn.text}
                </div>
              </div>
              <div className="chat-row agent">
                <div className="bubble agent">
                  <div className="bubble-who">
                    RCA agent · {MODEL_NAMES[chat?.model ?? model] ?? chat?.model}
                  </div>
                  <Investigation steps={turn.steps} />
                  {turn.reply ? (
                    <Reply
                      reply={turn.reply.text}
                      answer={turn.reply.answer}
                      previous={turns[i - 1]?.reply?.answer}
                      steps={turn.steps}
                    />
                  ) : !closed ? (
                    <p className="note chat-working">
                      <span className="pulse" aria-hidden="true" />
                      {turn.steps.length ? "Investigating" : "Reading the question"},{" "}
                      {seconds(elapsed)}
                    </p>
                  ) : null}
                </div>
              </div>
              {turn.turn === 1 && turn.reply && chat && (
                <div className="chat-truth">
                  {truth ? (
                    <TruthLine truth={truth} answer={turn.reply.answer} />
                  ) : (
                    <button
                      className="button"
                      onClick={async () => setTruth(await api.truth(chat.case_id))}
                    >
                      Reveal the ground truth
                    </button>
                  )}
                </div>
              )}
            </div>
          ))}
          {closed && (
            <p className={closed.error ? "bad" : "note"}>
              {closed.error ?? closed.note ?? "The chat has ended."} Press New chat to go on.
            </p>
          )}
        </div>

        {suggestions.length > 0 && !closed && (
          <div className="chat-suggestions">
            {suggestions.map((s) => (
              <button key={s} className="chip" onClick={() => setDraft(s)} disabled={busy}>
                {s}
              </button>
            ))}
          </div>
        )}
        <form
          className="chat-composer"
          onSubmit={(e) => {
            e.preventDefault();
            void send();
          }}
        >
          <textarea
            className="input"
            rows={2}
            value={draft}
            placeholder={open ? "Ask a follow-up question" : "Describe the incident"}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send();
              }
            }}
            disabled={busy || !!closed || !status.data?.enabled}
          />
          <button
            className="button primary"
            type="submit"
            disabled={busy || !!closed || !draft.trim() || !caseId || !status.data?.enabled}
          >
            {busy ? "Answering…" : "Send"}
          </button>
        </form>
        {failure && <p className="bad">{failure}</p>}
        {/* scrolled into view as the chat grows: room is left for the captions */}
        <div ref={end} style={{ scrollMarginBottom: captions ? 110 : 16 }} />
      </section>
      {captions && (
        <div className="chat-caption" role="status">
          {caption(turns, busy, truth)}
        </div>
      )}
    </>
  );
}

function Investigation({ steps }: { steps: Step[] }) {
  const calls = steps.filter((s) => s.kind === "call");
  if (!calls.length) return null;
  return (
    <details className="chat-steps" open={calls.some((s) => s.running)}>
      <summary>
        {calls.length} tool call{calls.length === 1 ? "" : "s"}:{" "}
        {calls.map((s) => toolName(s.tool)).join(", ")}
      </summary>
      <ol>
        {calls.map((s) => {
          const args = Object.entries(s.input ?? {}).filter(([k]) => k !== "case_id");
          return (
            <li key={s.seq} className={s.is_error ? "bad" : undefined}>
              <span className="step-tool">{toolName(s.tool)}</span>
              {args.length > 0 && (
                <span className="step-args">
                  {" "}
                  {args
                    .map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
                    .join("  ")}
                </span>
              )}
              {s.running && <span className="note"> running…</span>}
              {s.output && (
                <details className="step-output">
                  <summary>output</summary>
                  <pre>{s.output}</pre>
                </details>
              )}
            </li>
          );
        })}
      </ol>
    </details>
  );
}

function Reply(props: {
  reply: string;
  answer: LiveAnswer;
  previous: LiveAnswer | undefined; // the answer before, for a follow-up
  steps: Step[];
}) {
  const { reply, answer, previous, steps } = props;
  const causes = answer.root_causes ?? [];
  const calls = steps.filter((s) => s.kind === "call").length;
  // a follow-up shows the conclusion only when it changed
  const changed =
    !previous ||
    previous.root_causes?.[0]?.service !== causes[0]?.service ||
    previous.fault !== answer.fault;
  return (
    <>
      {reply
        .split(/\n\s*\n/)
        .filter((p) => p.trim())
        .map((p, i) => (
          <p key={i} className="bubble-text">
            {p}
          </p>
        ))}
      {causes.length > 0 && changed && (
        <div className="chat-answer">
          <div>
            {previous ? "Revised conclusion. " : ""}Root cause: <strong>{causes[0].service}</strong>{" "}
            <span className="note">({causes[0].metric})</span> · Fault type:{" "}
            <strong>{answer.fault ?? "unknown"}</strong>
          </div>
          {causes.length > 1 && (
            <div className="note">
              Then: {causes.slice(1).map((c) => c.service).join(", ")}
            </div>
          )}
        </div>
      )}
      <div className="note bubble-foot">
        {calls} tool call{calls === 1 ? "" : "s"} · {seconds(answer.seconds)}
      </div>
    </>
  );
}

function TruthLine({ truth, answer }: { truth: Truth; answer: LiveAnswer }) {
  const named = answer.root_causes?.[0]?.service ?? answer.services?.[0];
  const right = named === truth.root_cause_service;
  const fault = answer.fault === truth.fault_type;
  return (
    <div className="truth">
      Ground truth: <strong>{truth.root_cause_service}</strong>, {truth.fault_description} (fault
      type <strong>{truth.fault_type}</strong>).{" "}
      <span className={right ? "ok" : "bad"}>
        {right ? "✓ root cause ranked first" : "✗ root cause not ranked first"}
      </span>
      {" · "}
      <span className={fault ? "ok" : "bad"}>
        {fault ? "✓ fault type right" : "✗ fault type wrong"}
      </span>
    </div>
  );
}
