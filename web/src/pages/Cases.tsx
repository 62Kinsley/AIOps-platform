import { useMemo, useState } from "react";
import { Link } from "react-router-dom";

import { api, type CaseRow, type RunResult, type Split } from "../api";
import { Outcome } from "../components/charts";
import { isAgent, paramsOf, runLabel } from "../runs";
import { useApi } from "../useApi";

const DEFAULT_RUNS = [
  "agent-opus-5-5-medium-v3",
  "agent-sonnet-5-5-medium-v3",
  "agent-haiku-5-5-medium-v3",
];
const MAX_RUNS = 3;

export function Cases() {
  const runs = useApi(api.runs, "runs");
  const overview = useApi(api.overview, "overview");
  const [dataset, setDataset] = useState("");
  const [split, setSplit] = useState<Split>("test");
  const [oneEach, setOneEach] = useState(true);
  const [faultType, setFaultType] = useState("");
  const [onlyDisagree, setOnlyDisagree] = useState(false);
  const [picked, setPicked] = useState<string[] | null>(null);

  const names = runs.data?.map((r) => r.name) ?? [];
  const chosen = (picked ?? DEFAULT_RUNS).filter((r) => names.includes(r));
  const selection = { split, perGroup: oneEach ? 1 : null, datasets: dataset ? [dataset] : undefined };
  const cases = useApi(
    () => (runs.data ? api.cases(chosen, selection) : Promise.resolve([] as CaseRow[])),
    JSON.stringify([chosen, selection, !!runs.data]),
  );
  const label = (name: string) => runLabel(name, paramsOf(runs.data ?? [], name));

  const rows = useMemo(() => {
    let list = cases.data ?? [];
    if (faultType) list = list.filter((c) => c.fault_type === faultType);
    if (onlyDisagree) list = list.filter((c) => disagree(c, chosen));
    return list;
  }, [cases.data, faultType, onlyDisagree, chosen.join()]);

  const faultTypes = [...new Set((cases.data ?? []).map((c) => c.fault_type))].sort();

  function toggle(name: string) {
    const current = chosen;
    if (current.includes(name)) setPicked(current.filter((r) => r !== name));
    else if (current.length < MAX_RUNS) setPicked([...current, name]);
  }

  return (
    <>
      <div className="page-head">
        <h1>Cases</h1>
        <p className="subtitle">
          Each case with its ground truth and what the chosen runs answered. Open a case to replay
          the agents' investigations.
        </p>
      </div>

      <div className="filters">
        <label className="field">
          Dataset
          <select value={dataset} onChange={(e) => setDataset(e.target.value)}>
            <option value="">All</option>
            {overview.data?.datasets.map((d) => (
              <option key={d.dataset} value={d.dataset}>
                {d.dataset}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Split
          <select value={split} onChange={(e) => setSplit(e.target.value as Split)}>
            <option value="test">Test</option>
            <option value="dev">Dev</option>
            <option value="all">All</option>
          </select>
        </label>
        <label className="field">
          <input type="checkbox" checked={oneEach} onChange={(e) => setOneEach(e.target.checked)} />
          One per root cause and fault
        </label>
        <label className="field">
          Fault type
          <select value={faultType} onChange={(e) => setFaultType(e.target.value)}>
            <option value="">All</option>
            {faultTypes.map((f) => (
              <option key={f}>{f}</option>
            ))}
          </select>
        </label>
        <label className="field">
          <input
            type="checkbox"
            checked={onlyDisagree}
            onChange={(e) => setOnlyDisagree(e.target.checked)}
          />
          Only where the runs disagree
        </label>
      </div>

      <div className="filters">
        <span className="note">Runs (up to {MAX_RUNS}):</span>
        <div className="chips">
          {(runs.data ?? []).map((r) => (
            <button
              key={r.name}
              className="chip"
              aria-pressed={chosen.includes(r.name)}
              disabled={!chosen.includes(r.name) && chosen.length >= MAX_RUNS}
              onClick={() => toggle(r.name)}
            >
              {label(r.name)}
            </button>
          ))}
        </div>
      </div>

      <section className={`card${cases.loading ? " loading" : ""}`}>
        <div className="card-head">
          <h2>
            {rows.length} of {cases.data?.length ?? 0} cases
          </h2>
          <p className="note">✓ / ✗: root cause ranked first; the fault type named right.</p>
        </div>
        {cases.error && <div className="error-box">{cases.error}</div>}
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Case</th>
                <th>Dataset</th>
                <th>Root cause</th>
                <th>Fault</th>
                {chosen.map((r) => (
                  <th key={r} colSpan={2}>
                    {label(r)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((c) => (
                <tr key={c.case_id}>
                  <td>
                    <Link to={`/cases/${c.case_id}`}>{c.case_id}</Link>
                  </td>
                  <td>{c.dataset}</td>
                  <td>{c.root_cause_service}</td>
                  <td>{c.fault_description}</td>
                  {chosen.map((r) => (
                    <ResultCells key={r} result={c.results[r]} agent={isAgent(r)} />
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {!rows.length && !cases.loading && <div className="empty">No case matches.</div>}
        </div>
      </section>
    </>
  );
}

function ResultCells({ result, agent }: { result: RunResult | undefined; agent: boolean }) {
  if (!result) {
    return (
      <>
        <td className="note">not run</td>
        <td />
      </>
    );
  }
  if (result.error) {
    return (
      <>
        <td className="bad">failed</td>
        <td />
      </>
    );
  }
  const rank = result.rank;
  return (
    <>
      <td>
        <Outcome right={rank === 1} label={rank === null ? "not ranked" : `#${rank}`} />
      </td>
      <td>{agent ? <Outcome right={result.fault_right} label={result.fault ?? "none"} /> : null}</td>
    </>
  );
}

function disagree(c: CaseRow, runs: string[]): boolean {
  const results = runs.map((r) => c.results[r]).filter(Boolean);
  const first = new Set(results.map((r) => r.rank === 1));
  const fault = new Set(results.filter((r) => r.fault !== null).map((r) => r.fault_right));
  return first.size > 1 || fault.size > 1;
}
