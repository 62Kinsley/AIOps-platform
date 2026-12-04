// The dashboard API (src/aiops/dashboard/api.py): types and fetch helpers.

export type Split = "all" | "dev" | "test";
export const METRICS = ["AC@1", "Avg@5", "fine Avg@5", "fault acc"] as const;
export type Metric = (typeof METRICS)[number];

export interface Selection {
  split: Split;
  perGroup: number | null;
  datasets?: string[];
}

export interface DatasetInfo {
  dataset: string;
  system: string;
  cases: number;
  dev: number;
  test: number;
  test_per_group: number;
}

export interface Overview {
  datasets: DatasetInfo[];
  cases: number;
  runs: number;
}

export interface RunInfo {
  name: string;
  method: string;
  params: Record<string, unknown>;
  updated: string | null;
  cases: number;
  errors: number;
  test_cases: number;
  cost_usd: number | null;
}

export interface SummaryRow {
  run: string;
  cases: number;
  "AC@1": number | null;
  "Avg@5": number | null;
  "fine Avg@5": number | null;
  "fault acc": number | null;
  MRR?: number | null;
  "joint acc"?: number | null;
  seconds: number | null;
  tool_calls: number | null;
  refused_calls: number | null;
  cost_usd: number | null;
  errors: number;
}

// a row per run: { run, <dataset or fault type>: value, ... }
export type BreakdownRow = { run: string } & Record<string, number | string | null>;

export interface Comparison {
  selected: number;
  cases: number;
  summary?: SummaryRow[];
  datasets?: string[];
  per_dataset?: Record<string, BreakdownRow[]>;
  faults?: string[];
  fault_cases?: Record<string, number>;
  by_fault?: Record<string, BreakdownRow[]>;
}

export interface RunResult {
  rank: number | null;
  fault: string | null;
  fault_right: boolean | null;
  error?: string | null;
  rank_fine?: number | null;
}

export interface CaseRow {
  case_id: string;
  dataset: string;
  system: string;
  split: string;
  group_index: number;
  root_cause_service: string;
  fault: string;
  fault_type: string;
  fault_description: string;
  indicator: string | null;
  results: Record<string, RunResult>;
}

export interface CaseInfo {
  case_id: string;
  dataset: string;
  system: string;
  split: string;
  sources: string[];
  candidates: string[];
  duration_s: number;
  alert_s: number;
  runs: string[];
}

export interface Judgment {
  judge: string;
  verdict: string;
  root_cause_reasoning: string;
  fault_type_reasoning: string;
  mechanism: string;
  relies_on_prior: boolean;
  claims: { claim: string; support: "supported" | "contradicted" | "not_found"; note: string }[];
  rationale: string;
}

export interface JudgmentSummary {
  run: string;
  judged: number;
  right_sound: number | null;
  right_weak: number | null;
  right_wrong: number | null;
  wrong: number | null;
  prior: number | null;
  claims_supported: number | null;
}

export interface Truth {
  root_cause_service: string;
  fault: string;
  fault_type: string;
  fault_description: string;
  indicator: string | null;
  results: Record<string, RunResult>;
  judgments?: Record<string, Judgment[]>; // what LLM judges found of each run's answer
}

export interface Step {
  seq: number;
  kind: "call" | "note" | "answer";
  tool: string | null;
  input: Record<string, unknown> | null;
  output: string | null;
  is_error: boolean;
  running?: boolean; // live: a call whose result has not arrived yet
}

export interface Session {
  run: string;
  params: Record<string, unknown>;
  services: string[];
  indicators: string[];
  fault: string | null;
  evidence: string | null;
  error: string | null;
  seconds: number | null;
  tool_calls: number | null;
  refused_calls: number | null;
  cost_usd: number | null;
  root_causes: { service: string; metric: string }[] | null;
  turns: number | null;
  steps: Step[];
  reports?: { reporter: string; report: Report }[];
}

/** An incident report (aiops-eval report): written from the investigation, without the truth. */
export interface Report {
  summary: string;
  root_cause: {
    service: string;
    fault_type: string;
    confidence: "high" | "medium" | "low";
    confidence_reason: string;
  };
  timeline: { t_s: number; service: string; event: string }[];
  impact: { service: string; symptom: string }[];
  evidence: {
    claim: string;
    calls: number[];
    check: "supported" | "contradicted" | "not_found";
    note: string;
  }[];
  ruled_out: { service: string; reason: string }[];
  remediation: { action: string; why: string; risk: "low" | "medium" | "high" }[];
  verification: string[];
}

type Params = Record<string, string | number | null | undefined | string[]>;

function query(params: Params): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined) continue;
    for (const item of Array.isArray(value) ? value : [value]) search.append(key, String(item));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function get<T>(path: string, params: Params = {}): Promise<T> {
  const response = await fetch(`/api${path}${query(params)}`);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // not JSON: keep the status text
    }
    throw new ApiError(response.status, detail);
  }
  return response.json() as Promise<T>;
}

function selectionParams(selection: Selection): Params {
  return { split: selection.split, per_group: selection.perGroup, dataset: selection.datasets };
}

export interface LiveInfo {
  id: string;
  case_id: string;
  model: string;
  effort: string;
  run: string;
  finished: boolean;
}

export interface LiveStatus {
  enabled: boolean;
  models: string[];
  efforts: string[];
  active: LiveInfo | null;
}

export interface LiveAnswer {
  services?: string[];
  fault?: string | null;
  evidence?: string | null;
  root_causes?: { service: string; metric: string }[] | null;
  tool_calls?: number | null;
  cost_usd?: number | null;
  seconds?: number;
}

export type LiveEvent =
  | ({ type: "started" } & LiveInfo)
  | { type: "step"; step: Step }
  | { type: "done"; error: string | null; run: string; answer: LiveAnswer };

export interface ChatInfo {
  id: string;
  case_id: string;
  public_id: string;
  system: string;
  model: string;
  effort: string;
  turns: number;
  busy: boolean;
  closed: boolean;
}

export interface ChatStatus {
  enabled: boolean;
  models: string[];
  efforts: string[];
  open: ChatInfo | null;
}

/** A case as the agent may be told of it, and a first message about it. */
export interface ChatIncident {
  case_id: string;
  public_id: string;
  system: string;
  message: string;
}

export type ChatEvent =
  | ({ type: "started" } & ChatInfo)
  | { type: "user"; turn: number; text: string }
  | { type: "step"; turn: number; step: Step }
  | { type: "reply"; turn: number; reply: string; answer: LiveAnswer }
  | { type: "closed"; error: string | null; note: string | null };

async function post<T>(path: string, body: unknown): Promise<T> {
  return send<T>("POST", path, body);
}

async function send<T>(method: "POST" | "PATCH", path: string, body: unknown): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const data = await response.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      // not JSON
    }
    throw new ApiError(response.status, detail);
  }
  return response.json() as Promise<T>;
}

export interface AnnotationItem {
  run: string;
  case_id: string;
  done: boolean;
}

export interface Annotation {
  run: string;
  case_id: string;
  annotator: string;
  verdict: string;
  evidence: string;
  notes: string;
}

export const STATUSES = ["open", "investigating", "mitigated", "resolved", "closed"] as const;
export type TicketStatus = (typeof STATUSES)[number];
export const SEVERITIES = ["sev1", "sev2", "sev3", "sev4"] as const;
export type Severity = (typeof SEVERITIES)[number];

/** A ticket as the list shows it. */
export interface TicketSummary {
  id: number;
  title: string;
  case_id: string;
  run: string | null;
  system: string;
  service: string;
  fault_type: string | null;
  confidence: "high" | "medium" | "low" | null;
  severity: Severity;
  status: TicketStatus;
  assignee: string | null;
  created: string;
  updated: string;
  resolved: string | null;
  steps: number; // remediation steps, and how many are done
  steps_done: number;
}

export interface TicketStep {
  seq: number;
  kind: "remediation" | "verification";
  text: string;
  why: string | null;
  risk: "low" | "medium" | "high" | null;
  done: boolean;
  done_by: string | null;
  done_at: string | null;
}

export interface TicketEvent {
  id: number;
  at: string;
  actor: string;
  kind: "created" | "status" | "assigned" | "severity" | "title" | "comment" | "step" | "step added";
  body: string | null;
  data: Record<string, unknown>;
}

/** A ticket with its diagnosis (copied when it was opened), checklist and timeline. */
export interface TicketDetail extends Omit<TicketSummary, "steps" | "steps_done"> {
  summary: string;
  diagnosis: {
    causes: { service: string; metric: string }[];
    fault: string | null;
    evidence: string | null;
    reporter: string | null;
    report: Report | null;
  };
  steps: TicketStep[];
  events: TicketEvent[];
  next_statuses: TicketStatus[];
}

export interface TicketFilters {
  status?: string[];
  severity?: string[];
  assignee?: string | null; // "" = unassigned
  service?: string | null;
  case_id?: string | null;
  run?: string | null;
  q?: string | null;
}

export interface TicketChange {
  status?: TicketStatus;
  assignee?: string; // "" unassigns
  severity?: Severity;
  title?: string;
  note?: string;
}

const ticketPath = (id: number) => `/tickets/${id}`;

export const api = {
  config: () => get<{ demo: boolean }>("/config"),
  overview: () => get<Overview>("/overview"),
  runs: () => get<RunInfo[]>("/runs"),
  compare: (runs: string[], selection: Selection) =>
    get<Comparison>("/compare", { run: runs, ...selectionParams(selection) }),
  cases: (runs: string[], selection: Selection) =>
    get<CaseRow[]>("/cases", { run: runs, ...selectionParams(selection) }),
  case: (caseId: string) => get<CaseInfo>(`/cases/${encodeURIComponent(caseId)}`),
  truth: (caseId: string) => get<Truth>(`/cases/${encodeURIComponent(caseId)}/truth`),
  session: (caseId: string, run: string) =>
    get<Session>(`/cases/${encodeURIComponent(caseId)}/runs/${encodeURIComponent(run)}`),
  judgments: (runs: string[]) => get<JudgmentSummary[]>("/judgments", { run: runs }),
  annotations: (annotator: string) =>
    get<{ judge: string; cases: AnnotationItem[] }>("/annotations", { annotator }),
  annotation: (run: string, caseId: string, annotator: string) =>
    get<Annotation | null>(
      `/annotations/${encodeURIComponent(run)}/${encodeURIComponent(caseId)}`,
      { annotator },
    ),
  annotate: (note: Annotation) => post<Annotation>("/annotations", note),
  liveStatus: () => get<LiveStatus>("/live"),
  liveStart: (caseId: string, model: string, effort: string) =>
    post<LiveInfo>("/live", { case_id: caseId, model, effort }),
  liveEvents: (id: string) => new EventSource(`/api/live/${encodeURIComponent(id)}/events`),
  chatStatus: () => get<ChatStatus>("/chat"),
  chatIncident: (caseId: string) =>
    get<ChatIncident>(`/chat/incidents/${encodeURIComponent(caseId)}`),
  chatStart: (caseId: string, model: string, effort: string, message: string) =>
    post<ChatInfo>("/chat", { case_id: caseId, model, effort, message }),
  chatSend: (id: string, text: string) =>
    post<ChatInfo>(`/chat/${encodeURIComponent(id)}/messages`, { text }),
  chatClose: (id: string) => post<ChatInfo>(`/chat/${encodeURIComponent(id)}/close`, {}),
  chatEvents: (id: string) => new EventSource(`/api/chat/${encodeURIComponent(id)}/events`),
  tickets: (filters: TicketFilters = {}) =>
    get<{ tickets: TicketSummary[]; counts: Record<TicketStatus, number> }>(
      "/tickets",
      filters as Params,
    ),
  ticket: (id: number) => get<TicketDetail>(ticketPath(id)),
  openTicket: (run: string, caseId: string, actor: string) =>
    post<TicketDetail>("/tickets", { run, case_id: caseId, actor }),
  changeTicket: (id: number, actor: string, change: TicketChange) =>
    send<TicketDetail>("PATCH", ticketPath(id), { actor, ...change }),
  comment: (id: number, actor: string, body: string) =>
    post<TicketDetail>(`${ticketPath(id)}/comments`, { actor, body }),
  checkStep: (id: number, seq: number, actor: string, done: boolean) =>
    send<TicketDetail>("PATCH", `${ticketPath(id)}/steps/${seq}`, { actor, done }),
  addStep: (id: number, actor: string, kind: TicketStep["kind"], text: string) =>
    post<TicketDetail>(`${ticketPath(id)}/steps`, { actor, kind, text }),
};
