"""The dashboard: steps from transcripts, loading runs into PostgreSQL, and the API.

The database tests need a PostgreSQL server: $AIOPS_TEST_DATABASE_URL (default
postgresql://localhost/postgres) must allow creating a database. They are
skipped when there is none.
"""

import json
import os
import sys
import uuid

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from aiops.agent.claude_code import TOOLS  # noqa: E402
from aiops.dashboard import cli as dashboard_cli  # noqa: E402
from aiops.dashboard.api import create_app  # noqa: E402
from aiops.dashboard.live import Busy, LiveRunner, LiveSession  # noqa: E402
from aiops.dashboard.transcripts import read_steps  # noqa: E402
from aiops.evaluation import cli as eval_cli  # noqa: E402
from aiops.evaluation.compare import case_costs, compare  # noqa: E402
from aiops.evaluation.runner import load_predictions  # noqa: E402
from aiops.evaluation.scoring import score_cases  # noqa: E402
from tests.test_agent import FAKE  # noqa: E402  (the fake claude CLI)

ADMIN_URL = "postgresql://localhost/postgres"


@pytest.fixture(scope="module")
def database():
    """A new, empty database for this module, dropped afterwards."""
    admin = os.environ.get("AIOPS_TEST_DATABASE_URL", ADMIN_URL)
    try:
        conn = psycopg.connect(admin, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as error:
        pytest.skip(f"no PostgreSQL server at {admin}: {error}")
    name = f"aiops_test_{uuid.uuid4().hex[:8]}"
    conn.execute(f"CREATE DATABASE {name}")
    url = psycopg.conninfo.make_conninfo(admin, dbname=name)
    try:
        yield url
    finally:
        conn.execute(f"DROP DATABASE {name} WITH (FORCE)")
        conn.close()


def test_a_transcript_becomes_steps():
    lines = [
        {"type": "system", "subtype": "init", "tools": []},
        {"type": "assistant", "message": {"content": [
            {"type": "thinking", "thinking": ""},
            {"type": "tool_use", "id": "t1", "name": "mcp__aiops-monitoring__detect_anomalies",
             "input": {"case_id": "X"}},
            {"type": "tool_use", "id": "t2", "name": "mcp__aiops-knowledge__search_runbooks",
             "input": {"query": "fault-types"}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t2", "content": "runbook text"},
            {"type": "tool_result", "tool_use_id": "t1", "is_error": True,
             "content": [{"type": "text", "text": "unknown "}, {"type": "text", "text": "case"}]}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": " cartservice first "}]}},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t3", "name": "mcp__aiops-monitoring__query_metrics",
             "input": {}}]}},  # no result: the session was cut short
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t4", "name": "StructuredOutput", "input": {"fault": "cpu"}}]}},
    ]
    steps = read_steps("\n".join(json.dumps(line) for line in lines) + "\nnot json\n")
    assert [(s["seq"], s["kind"]) for s in steps] == [
        (0, "call"), (1, "call"), (2, "note"), (3, "call"), (4, "answer")]
    assert steps[0]["output"] == "unknown case" and steps[0]["is_error"]
    assert steps[1]["output"] == "runbook text" and not steps[1]["is_error"]
    assert steps[2]["output"] == "cartservice first"
    assert steps[3]["output"] is None
    assert steps[4]["input"] == {"fault": "cpu"}


@pytest.fixture(scope="module")
def loaded(incident_layout, database, tmp_path_factory):
    """A baseline run (RE2-OB and RE3-SS) and an agent run on the fake claude CLI (RE2-OB),
    loaded into the database."""
    tmp = tmp_path_factory.mktemp("dashboard")
    claude = tmp / "claude"
    claude.write_text(FAKE.replace("@PYTHON@", sys.executable)
                      .replace("@TOOLS@", json.dumps(sorted(TOOLS))))
    claude.chmod(0o755)
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp / "runs")]
    with pytest.MonkeyPatch.context() as env:
        env.setenv("AIOPS_CLAUDE_BIN", str(claude))
        env.setenv("FAKE_CLAUDE_LOG", str(tmp / "fake-claude.json"))
        env.delenv("FAKE_CLAUDE_MODE", raising=False)
        assert eval_cli.main(base + ["run", "anomaly"]) == 0
        assert eval_cli.main(base + ["run", "agent", "-d", "RE2-OB"]) == 0
    assert dashboard_cli.main(["--database-url", database] + base + ["ingest"]) == 0
    return base, tmp / "runs"


def test_runs_load_into_the_database_and_reload(database, loaded):
    base, _ = loaded
    # loading a run again replaces it
    assert dashboard_cli.main(["--database-url", database] + base
                              + ["ingest", "agent-opus-5-5-medium"]) == 0
    with psycopg.connect(database) as conn:
        counts = dict(conn.execute("SELECT run, count(*) FROM predictions GROUP BY run").fetchall())
        assert counts == {"anomaly": 6, "agent-opus-5-5-medium": 4}
        steps = conn.execute("SELECT count(*) FROM steps").fetchone()[0]
        assert steps == 8  # per case: the detect_anomalies call and the answer
    assert dashboard_cli.main(["--database-url", database] + base + ["ingest", "missing"]) == 1


def test_the_api_scores_runs_as_the_evaluator_does(incident_layout, database, loaded):
    _, runs = loaded
    client = TestClient(create_app(database))
    overview = client.get("/api/overview").json()
    assert overview["cases"] == 6 and overview["runs"] == 2
    assert {d["dataset"] for d in overview["datasets"]} == {"RE2-OB", "RE3-SS"}
    names = {r["name"]: r for r in client.get("/api/runs").json()}
    assert names["agent-opus-5-5-medium"]["cases"] == 4
    assert names["agent-opus-5-5-medium"]["params"]["model"] == "claude-opus-5-5"

    result = client.get("/api/compare", params={"run": ["agent-opus-5-5-medium", "anomaly"]}).json()
    assert result["selected"] == 6 and result["cases"] == 4  # the agent ran RE2-OB only
    scored = {}
    for name in ("agent-opus-5-5-medium", "anomaly"):
        p = load_predictions(runs / name)
        p = p[p["dataset"] == "RE2-OB"]
        scored[name] = score_cases(p, incident_layout).merge(case_costs(p), on="case_id")
    expected = compare(scored)
    for got, want in zip(result["summary"], expected["summary"]):
        for key, value in want.items():
            assert got[key] == pytest.approx(None if value != value else value), key
    assert result["by_fault"]["fault acc"][1]["cpu"] is None  # the baseline names no faults

    dev = client.get("/api/compare", params={"run": "anomaly", "split": "dev",
                                              "per_group": 1}).json()
    assert dev["cases"] == 5  # one case per (root cause, fault)
    assert client.get("/api/compare", params={"run": "missing"}).status_code == 404
    assert client.get("/api/compare").status_code == 422


def test_joined_runs_score_as_the_command_line_joins_them(incident_layout, database, loaded):
    _, runs = loaded
    client = TestClient(create_app(database))
    joined = "anomaly+agent-opus-5-5-medium"  # the agent's RE2-OB answers over the baseline's
    result = client.get("/api/compare", params={"run": [joined, "anomaly"]}).json()
    assert result["cases"] == 6
    p = eval_cli.load_run(runs, joined)
    expected = compare({joined: score_cases(p, incident_layout).merge(case_costs(p), on="case_id")})
    for key, value in expected["summary"][0].items():
        assert result["summary"][0][key] == pytest.approx(None if value != value else value), key
    for metric, rows in expected["per_dataset"].items():
        for key, value in rows[0].items():
            if key != "run":
                want = None if value is None or value != value else value
                assert result["per_dataset"][metric][0][key] == pytest.approx(want), (metric, key)
    alone = client.get("/api/compare", params={"run": ["agent-opus-5-5-medium", "anomaly"],
                                                "dataset": "RE2-OB"}).json()
    ac1 = result["per_dataset"]["AC@1"]
    assert ac1[0]["RE2-OB"] == pytest.approx(alone["per_dataset"]["AC@1"][0]["RE2-OB"])
    assert ac1[0]["RE3-SS"] == pytest.approx(ac1[1]["RE3-SS"])  # the baseline's answers
    assert client.get("/api/compare", params={"run": "anomaly+missing"}).status_code == 404


def test_a_case_shows_no_answer_until_asked(incident_layout, database, loaded, planted_case_id):
    client = TestClient(create_app(database))
    listed = client.get("/api/cases", params={"run": "agent-opus-5-5-medium",
                                              "dataset": "RE2-OB"}).json()
    assert len(listed) == 4 and all("agent-opus-5-5-medium" in c["results"] for c in listed)

    case = client.get(f"/api/cases/{planted_case_id}").json()
    assert case["system"] == "Online Boutique" and "cartservice" in case["candidates"]
    assert case["runs"] == ["agent-opus-5-5-medium", "anomaly"]
    assert not {"root_cause_service", "fault", "fault_type", "indicator"} & set(case)

    session = client.get(f"/api/cases/{planted_case_id}/runs/agent-opus-5-5-medium").json()
    assert session["services"][0] == "cartservice" and session["fault"] == "cpu"
    assert [s["kind"] for s in session["steps"]] == ["call", "answer"]
    assert session["steps"][0]["tool"] == "mcp__aiops-monitoring__detect_anomalies"
    assert "rank" not in session

    truth = client.get(f"/api/cases/{planted_case_id}/truth").json()
    assert truth["root_cause_service"] == "cartservice" and truth["fault_type"] == "cpu"
    assert truth["results"]["agent-opus-5-5-medium"] == {
        "rank": 1.0, "rank_fine": 1.0, "fault": "cpu", "fault_right": True}
    assert client.get("/api/cases/nope").status_code == 404
    assert client.get(f"/api/cases/{planted_case_id}/runs/nope").status_code == 404


def live_events(client: TestClient, session_id: str) -> list[dict]:
    events = []
    with client.stream("GET", f"/api/live/{session_id}/events") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
    return events


def test_a_live_session_streams_its_steps_and_is_recorded(
        incident_layout, database, loaded, planted_case_id, tmp_path, monkeypatch):
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", _fake_claude(tmp_path))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "fake-claude.json"))
    monkeypatch.delenv("FAKE_CLAUDE_MODE", raising=False)
    runs = tmp_path / "runs"
    client = TestClient(create_app(database, layout=incident_layout, runs_dir=runs))
    status = client.get("/api/live").json()
    assert status["enabled"] and status["models"][0] == "claude-haiku-5-5"

    started = client.post("/api/live", json={"case_id": planted_case_id}).json()
    assert started["run"] == "live-haiku-5-5-medium"
    events = live_events(client, started["id"])
    kinds = [(e["type"], e.get("step", {}).get("kind"), e.get("step", {}).get("running"))
             for e in events]
    assert kinds[0] == ("started", None, None)
    assert ("step", "call", True) in kinds  # shown as it starts, before any result
    assert ("step", "answer", None) in kinds
    done = events[-1]
    assert done["type"] == "done" and done["error"] is None
    assert done["answer"]["services"][0] == "cartservice"

    # recorded like any run, and loaded into the database
    assert len(load_predictions(runs / "live-haiku-5-5-medium")) == 1
    assert (runs / "live-haiku-5-5-medium" / "transcripts" / f"{planted_case_id}.jsonl").is_file()
    case = client.get(f"/api/cases/{planted_case_id}").json()
    assert "live-haiku-5-5-medium" in case["runs"]

    assert client.post("/api/live", json={"case_id": "RE2-OB-nope"}).status_code == 404
    assert client.post("/api/live", json={"case_id": planted_case_id,
                                          "model": "gpt"}).status_code == 422
    assert client.get("/api/live/nope/events").status_code == 404
    assert TestClient(create_app(database)).post(
        "/api/live", json={"case_id": planted_case_id}).status_code == 503


def test_one_live_session_at_a_time(incident_layout, database, planted_case_id, tmp_path):
    runner = LiveRunner(incident_layout, tmp_path, database)
    busy = LiveSession("x", "claude-haiku-5-5", "medium", "live-x")
    runner.sessions[busy.id] = busy
    with pytest.raises(Busy):
        runner.start(planted_case_id, "claude-haiku-5-5", "medium")
    busy.push({"type": "done"}, last=True)
    assert runner.active() is None


def _fake_claude(tmp_path) -> str:
    claude = tmp_path / "claude"
    claude.write_text(FAKE.replace("@PYTHON@", sys.executable)
                      .replace("@TOOLS@", json.dumps(sorted(TOOLS))))
    claude.chmod(0o755)
    return str(claude)


def test_the_built_front_end_is_served(database, tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<div id=root></div>")
    (tmp_path / "assets" / "app.js").write_text("console.log(1)")
    client = TestClient(create_app(database, tmp_path))
    assert client.get("/").text == "<div id=root></div>"
    assert client.get("/cases/RE2-OB-123").text == "<div id=root></div>"  # a page of the app
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/../../etc/passwd").text == "<div id=root></div>"
    assert client.get("/api/nope").status_code == 404


def test_judgments_are_loaded_and_shown_with_the_truth(incident_layout, database, loaded,
                                                       planted_case_id):
    base, runs = loaded
    judgment = {"claims": [{"claim": "cpu x3", "support": "supported", "note": "call 1"},
                           {"claim": "x9", "support": "not_found", "note": ""}],
                "root_cause_reasoning": "sound", "fault_type_reasoning": "weak",
                "mechanism": "matches", "relies_on_prior": False,
                "verdict": "right_for_right_reasons", "rationale": "cpu rose first",
                "answer_right": True, "cost_usd": 0.02}
    for judge in ("judge-sonnet-5-5-medium", "judge-sonnet-5-5-medium-swap-data"):
        out = runs / "agent-opus-5-5-medium" / "judgments" / judge
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps({"method": judge, "params": {}}))
        (out / "predictions.jsonl").write_text(json.dumps({
            "case_id": planted_case_id, "dataset": "RE2-OB", "services": [], "indicators": [],
            "seconds": 1.0, "error": None, "info": judgment}) + "\n")
    assert dashboard_cli.main(["--database-url", database] + base
                              + ["ingest", "agent-opus-5-5-medium"]) == 0
    client = TestClient(create_app(database))
    truth = client.get(f"/api/cases/{planted_case_id}/truth").json()
    shown = truth["judgments"]["agent-opus-5-5-medium"]
    assert [j["judge"] for j in shown] == ["judge-sonnet-5-5-medium"]  # not the perturbed one
    assert shown[0]["verdict"] == "right_for_right_reasons" and len(shown[0]["claims"]) == 2
    # nothing of it before the answer is revealed
    session = client.get(f"/api/cases/{planted_case_id}/runs/agent-opus-5-5-medium").json()
    assert "judgments" not in session and "verdict" not in json.dumps(session)
    summary = client.get("/api/judgments", params={"run": "agent-opus-5-5-medium"}).json()
    assert summary == [{"run": "agent-opus-5-5-medium", "judged": 1, "right_sound": 1.0,
                        "right_weak": 0.0, "right_wrong": 0.0, "wrong": 0.0, "prior": 0.0,
                        "claims_supported": 0.5}]
    # a joined run's case is judged as the part that answers it was: the agent's in the
    # first join; in the second the baseline answers every case, and it has no judgments
    joined = client.get("/api/judgments", params={"run": ["anomaly+agent-opus-5-5-medium",
                                                          "agent-opus-5-5-medium+anomaly"]}).json()
    assert joined == [{**summary[0], "run": "anomaly+agent-opus-5-5-medium"}]


def test_people_annotate_a_sample_of_answers(incident_layout, database, loaded, planted_case_id,
                                             tmp_path):
    _, runs = loaded
    notes = runs / "annotations"
    notes.mkdir(exist_ok=True)
    (notes / "sample.json").write_text(json.dumps({
        "judge": "judge-sonnet-5-5-medium",
        "cases": [{"run": "agent-opus-5-5-medium", "case_id": planted_case_id}]}))
    client = TestClient(create_app(database, layout=incident_layout, runs_dir=runs))
    listed = client.get("/api/annotations", params={"annotator": "alice"}).json()
    assert listed["cases"] == [{"run": "agent-opus-5-5-medium", "case_id": planted_case_id,
                                "done": False}]
    note = {"run": "agent-opus-5-5-medium", "case_id": planted_case_id, "annotator": "alice",
            "verdict": "right_for_weak_reasons", "evidence": "insufficient", "notes": "thin"}
    assert client.post("/api/annotations", json=note).status_code == 200
    assert client.post("/api/annotations", json={**note, "verdict": "right_for_right_reasons"}
                       ).status_code == 200  # a later grade replaces the earlier one
    saved = client.get(f"/api/annotations/agent-opus-5-5-medium/{planted_case_id}",
                       params={"annotator": "alice"}).json()
    assert saved["verdict"] == "right_for_right_reasons" and saved["evidence"] == "insufficient"
    assert client.get("/api/annotations", params={"annotator": "alice"}).json()["cases"][0]["done"]
    assert len((notes / "alice.jsonl").read_text().splitlines()) == 2  # kept as written
    for bad, status in [({"verdict": "great"}, 422), ({"evidence": "fine"}, 422),
                        ({"annotator": "a b"}, 422), ({"case_id": "RE2-OB-00000000"}, 404)]:
        assert client.post("/api/annotations", json={**note, **bad}).status_code == status
    assert TestClient(create_app(database)).get("/api/annotations").status_code == 503


def test_reports_are_loaded_and_shown_with_the_session(incident_layout, database, loaded,
                                                       planted_case_id):
    from tests.test_reports import REPORT

    base, runs = loaded
    out = runs / "agent-opus-5-5-medium" / "reports" / "report-sonnet-5-5-medium"
    (out / "grades" / "grader-sonnet-5-5-medium").mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({"method": "report", "params": {}}))
    (out / "predictions.jsonl").write_text(json.dumps({
        "case_id": planted_case_id, "dataset": "RE2-OB", "services": [], "indicators": [],
        "seconds": 1.0, "error": None, "info": {"report": REPORT, "cost_usd": 0.1}}) + "\n")
    # grades hold the truth's verdict: they stay out of the dashboard
    (out / "grades" / "grader-sonnet-5-5-medium" / "predictions.jsonl").write_text(json.dumps({
        "case_id": planted_case_id, "dataset": "RE2-OB", "services": [], "indicators": [],
        "seconds": 1.0, "error": None, "info": {"remediation_fit": "fits"}}) + "\n")
    assert dashboard_cli.main(["--database-url", database] + base
                              + ["ingest", "agent-opus-5-5-medium"]) == 0
    client = TestClient(create_app(database))
    session = client.get(f"/api/cases/{planted_case_id}/runs/agent-opus-5-5-medium").json()
    assert [r["reporter"] for r in session["reports"]] == ["report-sonnet-5-5-medium"]
    assert session["reports"][0]["report"]["remediation"][0]["action"] == "Scale out cartservice"
    assert "remediation_fit" not in json.dumps(session)
