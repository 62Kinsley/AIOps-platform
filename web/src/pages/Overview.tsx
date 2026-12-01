import { useState } from "react";
import { useSearchParams } from "react-router-dom";

import {
  api,
  type BreakdownRow,
  type Comparison,
  type JudgmentSummary,
  type RunInfo,
  type SummaryRow,
} from "../api";
import {
  ChartCard,
  DataTable,
  GroupedColumns,
  HBars,
  StatTile,
  type Column,
} from "../components/charts";
import { count, dollars, percent, score, seconds } from "../format";
import { PRESETS, available, paramsOf, runLabel } from "../runs";
import { useApi } from "../useApi";

const OPUS = "agent-opus-5-5-medium-v3";

export function Overview() {
  const overview = useApi(api.overview, "overview");
  const runs = useApi(api.runs, "runs");
  const headline = useApi(
    () => api.compare([OPUS, "anomaly"], { split: "test", perGroup: null }),
    "headline",
  );
  // ?compare=<preset id> opens that comparison
  const [search] = useSearchParams();
  const asked = PRESETS.find((p) => p.id === search.get("compare"));
  const [presetId, setPresetId] = useState(asked?.id ?? PRESETS[0].id);
  const preset = PRESETS.find((p) => p.id === presetId)!;
  const names = runs.data ? available(preset, runs.data) : [];
  const comparison = useApi<Comparison | null>(
    () => (names.length ? api.compare(names, preset.selection) : Promise.resolve(null)),
    JSON.stringify([names, preset.selection]),
  );
  const judged = useApi(
    () => (names.length ? api.judgments(names) : Promise.resolve([])),
    `judgments-${names.join()}`,
  );

  const opus = headline.data?.summary?.[0];
  const baseline = headline.data?.summary?.[1];
  const datasets = overview.data?.datasets ?? [];
  const label = (name: string) => runLabel(name, paramsOf(runs.data ?? [], name));

  return (
    <>
      <div className="page-head">
        <h1>Root cause analysis on RCAEval</h1>
        <p className="subtitle">
          An LLM agent investigates each failure case through seven read-only tools and names the
          root-cause service and the fault type.
        </p>
      </div>

      <div className="tiles">
        <StatTile
          label="Failure cases"
          value={overview.data ? String(overview.data.cases) : "–"}
          sub={`${datasets.length} datasets, ${new Set(datasets.map((d) => d.system)).size} systems`}
        />
        {opus && (
          <>
            <StatTile
              label="Root cause ranked first"
              value={percent(opus["AC@1"])}
              sub={`Opus 5.5 (v3), ${headline.data!.cases} test cases`}
            />
            <StatTile
              label="Fault type named right"
              value={percent(opus["fault acc"])}
              sub="Opus 5.5 (v3); see Case ids for RE3"
            />
          </>
        )}
        {baseline && (
          <StatTile
            label="Baseline, root cause first"
            value={percent(baseline["AC@1"])}
            sub="Anomaly scores, no LLM"
          />
        )}
        {opus && (
          <StatTile
            label="Cost per case"
            value={dollars(opus.cost_usd)}
            sub={`${seconds(opus.seconds)}, ${count(opus.tool_calls)} tool calls`}
          />
        )}
      </div>

      <div className="filters" role="group" aria-label="Comparison">
        <div className="segmented">
          {PRESETS.map((p) => (
            <button key={p.id} aria-pressed={p.id === presetId} onClick={() => setPresetId(p.id)}>
              {p.title}
            </button>
          ))}
        </div>
        <span className="note">{preset.note}</span>
      </div>

      {comparison.error && <div className="card error-box">{comparison.error}</div>}
      {!names.length && runs.data && (
        <div className="card empty">None of this comparison's runs are in the database yet.</div>
      )}
      {comparison.data && comparison.data.summary && (
        <ComparisonView data={comparison.data} label={label} busy={comparison.loading} />
      )}
      {judged.data && judged.data.length > 0 && (
        <JudgeView
          rows={[...judged.data].sort((a, b) => names.indexOf(a.run) - names.indexOf(b.run))}
          label={label}
        />
      )}
      {runs.data && <RunList runs={runs.data} label={label} />}
    </>
  );
}

function ComparisonView({
  data,
  label,
  busy,
}: {
  data: Comparison;
  label: (name: string) => string;
  busy: boolean;
}) {
  const summary = data.summary!;
  const [metric, setMetric] = useState("AC@1");
  const casesNote =
    data.cases < data.selected
      ? `${data.cases} cases: the ${data.cases} of ${data.selected} selected that every run has.`
      : `${data.cases} cases.`;

  const scoreColumns: Column<SummaryRow>[] = [
    { key: "run", title: "Run", render: (r) => label(r.run) },
    ...(["AC@1", "Avg@5", "MRR", "fine Avg@5", "fault acc", "joint acc"] as const).map((m) => ({
      key: m,
      title: m,
      numeric: true,
      render: (r: SummaryRow) => score(r[m]),
    })),
    { key: "errors", title: "Failed", numeric: true, render: (r) => String(r.errors) },
  ];
  const costColumns: Column<SummaryRow>[] = [
    { key: "run", title: "Run", render: (r) => label(r.run) },
    { key: "calls", title: "Tool calls", numeric: true, render: (r) => count(r.tool_calls) },
    { key: "refused", title: "Refused calls", numeric: true, render: (r) => count(r.refused_calls, 2) },
    { key: "s", title: "Seconds", numeric: true, render: (r) => seconds(r.seconds) },
    { key: "usd", title: "$ per case", numeric: true, render: (r) => dollars(r.cost_usd) },
  ];
  const agents = summary.filter((r) => r.tool_calls !== null);

  return (
    <div className="stack">
      <ChartCard
        title="Scores"
        note={`${casesNote} Means over datasets.`}
        busy={busy}
        chart={
          <div className="grid-2">
            {(["AC@1", "fine Avg@5", "fault acc"] as const).map((m) => (
              <HBars
                key={m}
                title={
                  {
                    "AC@1": "AC@1: the root cause ranked first",
                    "fine Avg@5": "fine Avg@5: service and metric",
                    "fault acc": "fault acc: the fault type named",
                  }[m]
                }
                max={1}
                format={(v) => score(v)}
                bars={summary.map((r) => ({
                  key: r.run,
                  label: label(r.run),
                  value: r[m],
                  muted: r.tool_calls === null,
                }))}
              />
            ))}
          </div>
        }
        table={<DataTable columns={scoreColumns} rows={summary} rowKey={(r) => r.run} />}
      />

      {agents.length > 0 && (
        <ChartCard
          title="Cost per case"
          note="Claude Code's estimate at API prices; a subscription is not billed per token."
          busy={busy}
          chart={
            <div className="grid-2">
              <HBars
                title="Dollars"
                format={dollars}
                bars={agents.map((r) => ({ key: r.run, label: label(r.run), value: r.cost_usd }))}
              />
              <HBars
                title="Seconds"
                format={seconds}
                bars={agents.map((r) => ({ key: r.run, label: label(r.run), value: r.seconds }))}
              />
              <HBars
                title="Tool calls"
                format={(v) => count(v)}
                bars={agents.map((r) => ({ key: r.run, label: label(r.run), value: r.tool_calls }))}
              />
            </div>
          }
          table={<DataTable columns={costColumns} rows={agents} rowKey={(r) => r.run} />}
        />
      )}

      {data.by_fault && data.faults && (
        <div className="grid-2">
          <FaultChart data={data} metric="fault acc" label={label} busy={busy}
            title="Fault type named right, per fault type" />
          <FaultChart data={data} metric="AC@1" label={label} busy={busy}
            title="Root cause ranked first, per fault type" />
        </div>
      )}

      {data.per_dataset && data.datasets && (
        <section className={`card${busy ? " loading" : ""}`}>
          <div className="card-head">
            <div>
              <h2>Per dataset</h2>
              <p className="note">The best run of each column in bold.</p>
            </div>
            <div className="segmented">
              {Object.keys(data.per_dataset).map((m) => (
                <button key={m} aria-pressed={m === metric} onClick={() => setMetric(m)}>
                  {m}
                </button>
              ))}
            </div>
          </div>
          <div className="table-wrap">
            <BreakdownTable
              rows={data.per_dataset[metric]}
              columns={[...data.datasets, "mean"]}
              label={label}
            />
          </div>
        </section>
      )}
    </div>
  );
}

function JudgeView({ rows, label }: { rows: JudgmentSummary[]; label: (name: string) => string }) {
  const columns: Column<JudgmentSummary>[] = [
    { key: "run", title: "Run", render: (r) => label(r.run) },
    { key: "judged", title: "Judged", numeric: true, render: (r) => String(r.judged) },
    { key: "sound", title: "Right, sound", numeric: true, render: (r) => percent(r.right_sound) },
    { key: "weak", title: "Right, weak", numeric: true, render: (r) => percent(r.right_weak) },
    { key: "wrongr", title: "Right, wrong reasons", numeric: true,
      render: (r) => percent(r.right_wrong) },
    { key: "wrong", title: "Wrong", numeric: true, render: (r) => percent(r.wrong) },
    { key: "claims", title: "Claims found", numeric: true,
      render: (r) => percent(r.claims_supported) },
    { key: "prior", title: "Relies on prior", numeric: true, render: (r) => percent(r.prior) },
  ];
  return (
    <div style={{ marginTop: 16 }}>
      <ChartCard
        title="LLM judge: right for the right reasons?"
        note="Sonnet 5.5 read each answer, its evidence and the tool outputs. Shares of the judged answers of each run."
        chart={
          <div className="grid-2">
            <HBars
              title="Right for the right reasons"
              max={1}
              format={percent}
              bars={rows.map((r) => ({ key: r.run, label: label(r.run), value: r.right_sound }))}
            />
            <HBars
              title="Evidence claims found in the tool outputs"
              max={1}
              format={percent}
              bars={rows.map((r) => ({ key: r.run, label: label(r.run), value: r.claims_supported }))}
            />
          </div>
        }
        table={<DataTable columns={columns} rows={rows} rowKey={(r) => r.run} />}
      />
    </div>
  );
}

function FaultChart(props: {
  data: Comparison;
  metric: string;
  title: string;
  label: (name: string) => string;
  busy: boolean;
}) {
  const faults = props.data.faults!;
  const rows = props.data.by_fault![props.metric].filter((r) =>
    faults.some((f) => r[f] !== null && r[f] !== undefined),
  );
  const categoryLabels = faults.map((f) => `${f} (${props.data.fault_cases![f]})`);
  const tooMany = rows.length > 4;
  return (
    <ChartCard
      title={props.title}
      note="All datasets pooled; cases per fault type in brackets."
      busy={props.busy}
      chart={
        tooMany ? (
          <p className="note">More than four runs: see the table.</p>
        ) : (
          <GroupedColumns
            categories={faults}
            categoryLabels={categoryLabels}
            format={percent}
            series={rows.map((r) => ({
              key: r.run,
              label: props.label(r.run),
              values: faults.map((f) => (r[f] as number | null) ?? null),
            }))}
          />
        )
      }
      table={<BreakdownTable rows={rows} columns={faults} headers={categoryLabels} label={props.label} />}
    />
  );
}

function BreakdownTable(props: {
  rows: BreakdownRow[];
  columns: string[];
  headers?: string[];
  label: (name: string) => string;
}) {
  const best = Object.fromEntries(
    props.columns.map((c) => [
      c,
      Math.max(...props.rows.map((r) => (typeof r[c] === "number" ? (r[c] as number) : -1))),
    ]),
  );
  return (
    <table>
      <thead>
        <tr>
          <th>Run</th>
          {props.columns.map((c, i) => (
            <th key={c} className="num">
              {props.headers?.[i] ?? c}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {props.rows.map((r) => (
          <tr key={r.run}>
            <td>{props.label(r.run)}</td>
            {props.columns.map((c) => {
              const value = typeof r[c] === "number" ? (r[c] as number) : null;
              return (
                <td key={c} className={`num${value !== null && value === best[c] ? " best" : ""}`}>
                  {score(value)}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function RunList({ runs, label }: { runs: RunInfo[]; label: (name: string) => string }) {
  const columns: Column<RunInfo>[] = [
    { key: "label", title: "Run", render: (r) => label(r.name) },
    { key: "name", title: "Name", render: (r) => <code>{r.name}</code> },
    { key: "cases", title: "Cases", numeric: true, render: (r) => String(r.cases) },
    { key: "test", title: "Test cases", numeric: true, render: (r) => String(r.test_cases) },
    { key: "errors", title: "Failed", numeric: true, render: (r) => String(r.errors) },
    { key: "cost", title: "$ per case", numeric: true, render: (r) => dollars(r.cost_usd) },
  ];
  return (
    <section className="card" style={{ marginTop: 16 }}>
      <div className="card-head">
        <h2>Runs in the database</h2>
      </div>
      <div className="table-wrap">
        <DataTable columns={columns} rows={runs} rowKey={(r) => r.name} />
      </div>
    </section>
  );
}
