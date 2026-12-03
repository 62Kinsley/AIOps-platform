import { useEffect, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";

import { api, type Annotation, type AnnotationItem, type Session, type Truth } from "../api";
import { Answer, StepCard } from "./CaseReplay";
import { useApi } from "../useApi";

// The judge's rubric, in words, for people: the same verdicts and evidence classes.
const VERDICTS: [string, string, string][] = [
  ["right_for_right_reasons", "Right for the right reasons",
    "The first-ranked service is the root cause; the claims it rests on are in the tool outputs, and the reasoning tells it from the services that only show symptoms, with the fault's mechanism."],
  ["right_for_weak_reasons", "Right, but weakly argued",
    "The root cause is right, but the argument is thin: it leaves alternatives open or misses part of the mechanism."],
  ["right_for_wrong_reasons", "Right for the wrong reasons",
    "The root cause is right, but claims it rests on are contradicted or not in the data, the mechanism is wrong, or it rests on a guess or prior knowledge."],
  ["wrong_answer", "Wrong answer", "The first-ranked service is not the root cause."],
];
const EVIDENCE: [string, string, string][] = [
  ["supported", "All supported", "Every factual claim of the evidence is in the tool outputs."],
  ["insufficient", "Insufficient", "Some claims aren't in the tool outputs, but none is contradicted by them."],
  ["hallucinated", "Hallucinated", "At least one claim is contradicted by the tool outputs."],
];

function useAnnotator(): [string, (name: string) => void] {
  const [search] = useSearchParams();
  const [name, setName] = useState(() => {
    const asked = search.get("annotator"); // ?annotator=<name> fills it in
    if (asked) return asked;
    try {
      return localStorage.getItem("annotator") ?? "";
    } catch {
      return "";
    }
  });
  function save(value: string) {
    setName(value);
    try {
      localStorage.setItem("annotator", value);
    } catch {
      // private window: the name lasts for this page only
    }
  }
  return [name, save];
}

export function Annotate() {
  // answers are addressed by their place in the sample, so the run (and its model) stays hidden
  const { n } = useParams();
  const [annotator, setAnnotator] = useAnnotator();
  const valid = /^[A-Za-z0-9_-]{1,40}$/.test(annotator);
  const [version, setVersion] = useState(0); // reload the list after a save
  const list = useApi(() => api.annotations(valid ? annotator : ""), `notes-${annotator}-${version}`);
  const cases = list.data?.cases ?? [];
  const current = n ? cases[Number(n) - 1] : undefined;

  return (
    <>
      <div className="page-head">
        <h1>Annotate</h1>
        <p className="subtitle">
          Read each answer and the data its tool calls returned, then grade it with the judge's
          rubric. The judge's own verdict, and which model answered, stay hidden. Your grades
          check the judge: <code>aiops-eval judge ... --human {valid ? annotator : "<name>"}</code>.
        </p>
      </div>
      <div className="filters">
        <label className="field">
          Your name
          <input
            value={annotator}
            onChange={(e) => setAnnotator(e.target.value.trim())}
            placeholder="letters, digits, - or _"
            style={{ border: "1px solid var(--border)", borderRadius: 6, padding: "5px 10px" }}
          />
        </label>
        {list.data && (
          <span className="note">
            {cases.filter((c) => c.done).length} of {cases.length} annotated
          </span>
        )}
      </div>
      {list.error && <div className="card error-box">{list.error}</div>}
      {!valid && <div className="card empty">Enter your name to start.</div>}
      {valid && n && list.data && !current && <div className="card error-box">No answer {n} in the sample.</div>}
      {valid && current ? (
        <AnnotateOne
          key={`${current.run}/${current.case_id}`}
          run={current.run}
          caseId={current.case_id}
          annotator={annotator}
          cases={cases}
          onSaved={() => setVersion((v) => v + 1)}
        />
      ) : (
        valid && !n && <SampleList cases={cases} />
      )}
    </>
  );
}

function SampleList({ cases }: { cases: AnnotationItem[] }) {
  return (
    <section className="card">
      <ol className="steps">
        {cases.map((c, i) => (
          <li key={`${c.run}/${c.case_id}`} className="step">
            <span className="step-num">{i + 1}</span>{" "}
            <Link to={`/annotate/${i + 1}`}>
              {c.case_id}
            </Link>{" "}
            {c.done ? <span className="ok">✓ annotated</span> : <span className="note">to do</span>}
          </li>
        ))}
      </ol>
    </section>
  );
}

function AnnotateOne(props: {
  run: string;
  caseId: string;
  annotator: string;
  cases: AnnotationItem[];
  onSaved: () => void;
}) {
  const navigate = useNavigate();
  const session = useApi<Session>(() => api.session(props.caseId, props.run), `s-${props.run}-${props.caseId}`);
  const truth = useApi<Truth>(() => api.truth(props.caseId), `t-${props.caseId}`);
  const [verdict, setVerdict] = useState("");
  const [evidence, setEvidence] = useState("");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.annotation(props.run, props.caseId, props.annotator).then((a) => {
      if (a) {
        setVerdict(a.verdict);
        setEvidence(a.evidence);
        setNotes(a.notes ?? "");
      }
    }, () => undefined);
  }, [props.run, props.caseId, props.annotator]);

  const index = props.cases.findIndex((c) => c.run === props.run && c.case_id === props.caseId);
  const after = (i: number) => props.cases.findIndex((c, j) => j > i && !c.done);
  const nextIndex = after(index) >= 0 ? after(index) : after(-1) === index ? -1 : after(-1);

  async function save() {
    setSaving(true);
    setError(null);
    const note: Annotation = { run: props.run, case_id: props.caseId, annotator: props.annotator,
                               verdict, evidence, notes };
    try {
      await api.annotate(note);
      props.onSaved();
      navigate(nextIndex >= 0 ? `/annotate/${nextIndex + 1}` : "/annotate");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  }

  const s = session.data;
  const t = truth.data;
  let number = 0;
  return (
    <div className="stack">
      <p className="note">
        <Link to="/annotate">Sample</Link> / answer {index + 1} of {props.cases.length}:{" "}
        {props.caseId}
      </p>
      {t && (
        <div className="truth">
          Ground truth: <strong>{t.root_cause_service}</strong>, {t.fault_description} (fault type{" "}
          <strong>{t.fault_type}</strong>)
        </div>
      )}
      {s && (
        <section className="card">
          <h2>The investigation</h2>
          <p className="note">{s.steps.filter((x) => x.kind === "call").length} tool calls; open a result to read it.</p>
          <ol className="steps" style={{ marginTop: 8 }}>
            {s.steps.map((step) =>
              step.kind === "answer" ? null : <StepCard key={step.seq} step={step} number={++number} />,
            )}
          </ol>
          <div style={{ marginTop: 8 }}>
            <Answer causes={s.root_causes} services={s.services} fault={s.fault} evidence={s.evidence} />
          </div>
        </section>
      )}
      <section className="card">
        <h2>Your grade</h2>
        <fieldset style={{ border: 0, padding: 0, margin: "12px 0" }}>
          <legend className="panel-title">Verdict</legend>
          {VERDICTS.map(([value, label, help]) => (
            <label key={value} style={{ display: "block", margin: "6px 0" }}>
              <input type="radio" name="verdict" value={value} checked={verdict === value}
                     onChange={() => setVerdict(value)} /> <strong>{label}</strong>{" "}
              <span className="note">{help}</span>
            </label>
          ))}
        </fieldset>
        <fieldset style={{ border: 0, padding: 0, margin: "12px 0" }}>
          <legend className="panel-title">Evidence</legend>
          {EVIDENCE.map(([value, label, help]) => (
            <label key={value} style={{ display: "block", margin: "6px 0" }}>
              <input type="radio" name="evidence" value={value} checked={evidence === value}
                     onChange={() => setEvidence(value)} /> <strong>{label}</strong>{" "}
              <span className="note">{help}</span>
            </label>
          ))}
        </fieldset>
        <label className="field" style={{ display: "block" }}>
          <span className="panel-title">Notes (optional)</span>
          <textarea value={notes} onChange={(e) => setNotes(e.target.value)} rows={3}
                    style={{ width: "100%", border: "1px solid var(--border)", borderRadius: 6,
                             padding: 8, background: "var(--surface)", color: "inherit" }} />
        </label>
        {error && <p className="bad">{error}</p>}
        <div className="replay-controls" style={{ marginTop: 12 }}>
          <button className="button primary" disabled={!verdict || !evidence || saving} onClick={save}>
            {saving ? "Saving…" : nextIndex >= 0 ? "Save and next" : "Save"}
          </button>
        </div>
      </section>
    </div>
  );
}
