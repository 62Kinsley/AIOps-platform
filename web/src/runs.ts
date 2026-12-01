// How runs are named on screen, and the comparisons offered as presets.

import type { RunInfo, Selection } from "./api";

const MODELS: Record<string, string> = {
  "claude-opus-5-5": "Opus 5.5",
  "claude-sonnet-5-5": "Sonnet 5.5",
  "claude-haiku-5-5": "Haiku 5.5",
  "claude-fable-5-2": "Fable 5.2",
};

const TOOLS: Record<string, string> = {
  search_runbooks: "runbooks",
  get_service_topology: "topology",
  search_logs: "logs",
  query_traces: "traces",
  query_metrics: "metric queries",
  detect_anomalies: "anomaly detection",
  get_incident_overview: "overview",
};

/** "Opus 5.5", "Opus 5.5 without runbooks", "Baseline", ... */
export function runLabel(name: string, params?: Record<string, unknown>): string {
  if (name === "anomaly") return "Baseline";
  if (name === "anomaly-common") return "Baseline, common metrics";
  if (name.startsWith("live-")) return `${modelName(params, name)} (live)`;
  if (!name.startsWith("agent-")) return name;
  let label = modelName(params, name);
  const without = (params?.without as string[] | undefined) ?? withoutFromName(name);
  const order = Object.keys(TOOLS);
  const taken = [...without].sort((a, b) => order.indexOf(a) - order.indexOf(b));
  if (taken.length) label += ` without ${taken.map((t) => TOOLS[t] ?? t).join(" and ")}`;
  if (name.endsWith("-v2")) label += " (draft rules)";
  else if (/-v4(-|$)/.test(name)) label += " (public ids)";
  else if (!/-v\d+(-|$)/.test(name)) label += " (first version)";
  return label;
}

function modelName(params: Record<string, unknown> | undefined, name: string): string {
  const model = typeof params?.model === "string" ? params.model : modelFromName(name);
  const effort = typeof params?.effort === "string" ? params.effort : null;
  const label = MODELS[model] ?? model;
  return effort && effort !== "medium" ? `${label}, ${effort} effort` : label;
}

function modelFromName(name: string): string {
  const match = /^(?:agent|live)-([a-z]+)-(\d+)-(\d+)/.exec(name);
  return match ? `claude-${match[1]}-${match[2]}-${match[3]}` : name;
}

function withoutFromName(name: string): string[] {
  const match = /-without-(.+)$/.exec(name);
  return match ? match[1].split("-").filter((t) => t in TOOLS) : [];
}

export function isAgent(run: string): boolean {
  return run.startsWith("agent-") || run.startsWith("live-");
}

export interface Preset {
  id: string;
  title: string;
  note: string;
  runs: string[];
  selection: Selection;
}

const SUBSET: Selection = { split: "test", perGroup: 1 };
const OPUS = "agent-opus-5-5-medium-v3";

export const PRESETS: Preset[] = [
  {
    id: "models",
    title: "Models",
    note: "The same prompt and tools on three models, against the baseline. Test subset: one case per root cause and fault.",
    runs: [OPUS, "agent-sonnet-5-5-medium-v3", "agent-haiku-5-5-medium-v3", "anomaly"],
    selection: SUBSET,
  },
  {
    id: "ablations",
    title: "Ablations",
    note: "Opus 5.5 with all seven tools, without the runbooks and without the topology.",
    runs: [OPUS, `${OPUS}-without-search_runbooks`, `${OPUS}-without-get_service_topology`],
    selection: SUBSET,
  },
  {
    id: "logs",
    title: "Logs and traces",
    note: "Opus 5.5 with and without logs and traces, on RE2 and RE3 (RE1 has metrics only).",
    runs: [OPUS, `${OPUS}-without-query_traces-search_logs`],
    selection: SUBSET,
  },
  {
    id: "case-ids",
    title: "Case ids",
    note: "RE3 with the old case ids, which named the dataset (only RE3 has code faults), and with public ids (v4).",
    runs: [OPUS, OPUS.replace("v3", "v4"), `${OPUS}-without-query_traces-search_logs`,
      `${OPUS.replace("v3", "v4")}-without-query_traces-search_logs`],
    selection: { split: "test", perGroup: 1, datasets: ["RE3-OB", "RE3-SS", "RE3-TT"] },
  },
  {
    id: "versions",
    title: "Versions",
    note: "The first version of the agent against the current one, on the whole test split.",
    runs: ["agent-opus-5-5-medium", OPUS, "anomaly"],
    selection: { split: "test", perGroup: null },
  },
];

/** The preset's runs that exist. */
export function available(preset: Preset, runs: RunInfo[]): string[] {
  const names = new Set(runs.map((r) => r.name));
  return preset.runs.filter((r) => names.has(r));
}

export function paramsOf(runs: RunInfo[], name: string): Record<string, unknown> | undefined {
  return runs.find((r) => r.name === name)?.params;
}

const SERVER = /^mcp__([^_]+(?:-[^_]+)*)__/;

/** mcp__aiops-monitoring__detect_anomalies -> detect_anomalies */
export function toolName(tool: string | null): string {
  return tool ? tool.replace(SERVER, "") : "";
}

export function toolServer(tool: string | null): string {
  const match = tool ? SERVER.exec(tool) : null;
  return match ? match[1].replace("aiops-", "") : "";
}
