"""Incident tickets: opened from answers, moved through their states, kept across ingests.

Like the other dashboard tests, these need a PostgreSQL server ($AIOPS_TEST_DATABASE_URL)
and are skipped without one.
"""

import json

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from aiops.dashboard import cli as dashboard_cli  # noqa: E402
from aiops.dashboard.api import create_app  # noqa: E402
from aiops.dashboard.tickets import initial_severity  # noqa: E402
from tests.test_dashboard import database, loaded  # noqa: E402, F401 (fixtures)
from tests.test_reports import REPORT  # noqa: E402

RUN = "agent-opus-5-5-medium"


@pytest.fixture(scope="module")
def client(incident_layout, database, loaded, planted_case_id):  # noqa: F811
    """The app, with the agent run's answer to the planted case reported on."""
    base, runs = loaded
    out = runs / RUN / "reports" / "report-sonnet-5-5-medium"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({"method": "report", "params": {}}))
    (out / "predictions.jsonl").write_text(json.dumps({
        "case_id": planted_case_id, "dataset": "RE2-OB", "services": [], "indicators": [],
        "seconds": 1.0, "error": None, "info": {"report": REPORT, "cost_usd": 0.1}}) + "\n")
    assert dashboard_cli.main(["--database-url", database] + base + ["ingest", RUN]) == 0
    return TestClient(create_app(database))


def _other_case(database, planted_case_id):  # noqa: F811
    with psycopg.connect(database) as conn:
        return conn.execute("SELECT case_id FROM predictions WHERE run = %s AND case_id <> %s "
                            "ORDER BY case_id LIMIT 1", (RUN, planted_case_id)).fetchone()[0]


def test_the_initial_severity():
    report = {"impact": [{"service": "frontend", "symptom": "slow"}]}
    assert initial_severity(report, {"frontend"}) == "sev2"  # users see it
    assert initial_severity(report, set()) == "sev3"
    wide = {"impact": [{"service": s, "symptom": "x"} for s in "abc"]}
    assert initial_severity(wide, set()) == "sev2"
    assert initial_severity({"impact": []}, {"frontend"}) == "sev4"
    assert initial_severity(None, {"frontend"}) == "sev3"


def test_a_ticket_from_a_reported_answer(client, planted_case_id):
    response = client.post("/api/tickets", json={"run": RUN, "case_id": planted_case_id,
                                                 "actor": "alice"})
    assert response.status_code == 201
    t = response.json()
    assert t["status"] == "open" and t["service"] == "cartservice" and t["fault_type"] == "cpu"
    assert t["title"] == "cartservice: suspected cpu fault" and t["confidence"] == "high"
    assert t["severity"] == "sev2"  # frontend, the entry point, shows symptoms
    assert t["summary"] == REPORT["summary"]
    assert [(s["kind"], s["text"]) for s in t["steps"]] == [
        ("remediation", "Scale out cartservice"), ("verification", REPORT["verification"][0])]
    assert [(e["kind"], e["actor"]) for e in t["events"]] == [("created", "alice")]
    assert t["next_statuses"] == ["investigating", "mitigated", "resolved", "closed"]
    # a ticket holds what the investigator knew, never the ground truth
    assert "root_cause_service" not in json.dumps(t) and "fault_description" not in json.dumps(t)
    # one ticket per answer
    again = client.post("/api/tickets", json={"run": RUN, "case_id": planted_case_id,
                                              "actor": "bob"})
    assert again.status_code == 409 and f"#{t['id']}" in again.json()["detail"]
    assert client.post("/api/tickets", json={"run": "nope", "case_id": planted_case_id,
                                             "actor": "bob"}).status_code == 404
    assert client.post("/api/tickets", json={"run": RUN, "case_id": planted_case_id,
                                             "actor": "<script>"}).status_code == 422


def test_a_ticket_moves_through_its_states(client, database, planted_case_id):  # noqa: F811
    other = _other_case(database, planted_case_id)
    t = client.post("/api/tickets", json={"run": RUN, "case_id": other, "actor": "alice",
                                          "assignee": "bob"}).json()
    assert t["severity"] == "sev3" and not t["steps"]  # no report: no checklist
    assert t["summary"] and t["assignee"] == "bob"
    url = f"/api/tickets/{t['id']}"

    def change(**body):
        return client.patch(url, json={"actor": "bob", **body})

    assert change(status="investigating", note="looking at cartservice").status_code == 200
    refused = change(status="closed")
    assert refused.status_code == 409 and "can become" in refused.json()["detail"]
    # a refused change leaves the ticket as it was, whatever else came with it
    assert change(status="open", severity="bogus", assignee="carol").status_code == 409
    t = client.get(url).json()
    assert t["status"] == "investigating" and t["assignee"] == "bob" and t["severity"] == "sev3"
    assert change(status="mitigated", severity="sev2").status_code == 200
    t = change(status="resolved").json()
    assert t["status"] == "resolved" and t["resolved"] and t["next_statuses"] == ["closed", "open"]
    assert change(status="closed").status_code == 200  # resolved first: no reason needed
    t = change(status="open", note="it came back").json()
    assert t["status"] == "open" and t["resolved"] is None
    assert change(status="closed").status_code == 409  # unresolved: a reason is needed
    t = change(status="closed", note="duplicate of another ticket", assignee="").json()
    assert t["status"] == "closed" and t["assignee"] is None
    kinds = [(e["kind"], e["data"].get("to"), e["body"]) for e in t["events"]]
    assert kinds == [
        ("created", None, f"opened from {RUN}'s answer"),
        ("status", "investigating", "looking at cartservice"),
        ("status", "mitigated", None), ("severity", "sev2", None),
        ("status", "resolved", None), ("status", "closed", None),
        ("status", "open", "it came back"),
        ("status", "closed", "duplicate of another ticket"), ("assigned", None, None)]


def test_checklists_and_comments(client, planted_case_id):
    ticket_id = client.get("/api/tickets", params={"case_id": planted_case_id}).json()[
        "tickets"][0]["id"]
    url = f"/api/tickets/{ticket_id}"
    t = client.patch(f"{url}/steps/1", json={"actor": "carol", "done": True}).json()
    assert t["steps"][0]["done"] and t["steps"][0]["done_by"] == "carol"
    assert client.patch(f"{url}/steps/9", json={"actor": "carol", "done": True}).status_code == 404
    t = client.post(f"{url}/steps", json={"actor": "carol", "kind": "verification",
                                          "text": "error rate back under 1%"}).json()
    assert t["steps"][-1]["seq"] == 3 and t["steps"][-1]["kind"] == "verification"
    t = client.post(f"{url}/comments", json={"actor": "dave", "body": " scaled to 3 pods "}).json()
    assert (t["events"][-1]["kind"], t["events"][-1]["body"]) == ("comment", "scaled to 3 pods")
    assert client.post(f"{url}/comments", json={"actor": "dave", "body": ""}).status_code == 422
    assert client.get("/api/tickets/999999").status_code == 404


def test_listing_and_filtering_tickets(client, planted_case_id):
    everything = client.get("/api/tickets").json()
    assert len(everything["tickets"]) == 2
    assert everything["counts"]["open"] == 1 and everything["counts"]["closed"] == 1
    reported = everything["tickets"][0]  # the last changed first
    assert reported["case_id"] == planted_case_id and (reported["steps"], reported["steps_done"]) == (1, 1)
    assert [t["status"] for t in client.get("/api/tickets", params={
        "status": ["open", "investigating"]}).json()["tickets"]] == ["open"]
    assert len(client.get("/api/tickets", params={"assignee": ""}).json()["tickets"]) == 2
    assert len(client.get("/api/tickets", params={"severity": "sev2"}).json()["tickets"]) == 2
    found = client.get("/api/tickets", params={"q": "scale"}).json()["tickets"]
    assert found == []  # comments aren't searched; titles, summaries, services and ids are
    assert len(client.get("/api/tickets", params={"q": "cartservice"}).json()["tickets"]) >= 1
    by_id = client.get("/api/tickets", params={"q": f"#{reported['id']}"}).json()["tickets"]
    assert [t["id"] for t in by_id] == [reported["id"]]


def test_tickets_outlive_a_new_ingest_and_open_from_the_command_line(
        client, database, loaded, planted_case_id):  # noqa: F811
    base, _ = loaded
    before = client.get("/api/tickets").json()["tickets"]
    assert dashboard_cli.main(["--database-url", database] + base + ["ingest", RUN]) == 0
    after = client.get("/api/tickets").json()["tickets"]
    assert [(t["id"], t["status"]) for t in after] == [(t["id"], t["status"]) for t in before]
    assert client.get(f"/api/tickets/{before[0]['id']}").json()["diagnosis"]["report"] == REPORT
    # the command line opens one on each answer that has none: the other two RE2-OB cases
    db = ["--database-url", database]
    assert dashboard_cli.main(db + ["tickets", RUN, "--assignee", "erin"]) == 0
    tickets = client.get("/api/tickets", params={"assignee": "erin"}).json()["tickets"]
    assert len(tickets) == 2 and all(t["status"] == "open" for t in tickets)
    created = client.get(f"/api/tickets/{tickets[0]['id']}").json()["events"][0]
    assert created["actor"] == "aiops-dashboard"
    assert dashboard_cli.main(db + ["tickets", RUN]) == 0  # nothing left to open
    assert len(client.get("/api/tickets").json()["tickets"]) == 4
    assert dashboard_cli.main(db + ["tickets", "no-such-run"]) == 1
