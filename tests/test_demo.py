"""The read-only demo (``aiops-dashboard serve --demo``), for a public deployment.

Like the other dashboard tests, these need a PostgreSQL server ($AIOPS_TEST_DATABASE_URL)
and are skipped without one.
"""

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("fastapi")

import uvicorn  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from aiops.dashboard import cli as dashboard_cli  # noqa: E402
from aiops.dashboard.api import create_app  # noqa: E402
from aiops.dashboard.db import connect  # noqa: E402
from tests.test_dashboard import database, loaded  # noqa: E402, F401 (fixtures)

RUN = "agent-opus-5-5-medium"


@pytest.fixture(scope="module")
def ticket(database, loaded, planted_case_id):  # noqa: F811
    """A ticket, opened on the full app."""
    full = TestClient(create_app(database))
    response = full.post("/api/tickets", json={"run": RUN, "case_id": planted_case_id,
                                               "actor": "alice"})
    assert response.status_code == 201
    return response.json()


def test_the_demo_reads_but_never_writes(database, incident_layout, ticket):  # noqa: F811
    # a demo ignores the data layout: no live sessions, no annotations
    demo = TestClient(create_app(database, layout=incident_layout, demo=True))
    assert demo.get("/api/config").json() == {"demo": True}
    assert TestClient(create_app(database)).get("/api/config").json() == {"demo": False}
    assert demo.get("/api/overview").status_code == 200
    assert demo.get("/api/tickets").json()["tickets"][0]["id"] == ticket["id"]
    assert demo.get(f"/api/tickets/{ticket['id']}").status_code == 200
    assert demo.get("/api/live").json()["enabled"] is False
    assert demo.get("/api/annotations").status_code == 503
    url = f"/api/tickets/{ticket['id']}"
    for method, path, body in [
            ("POST", "/api/tickets", {"run": RUN, "case_id": ticket["case_id"], "actor": "x"}),
            ("PATCH", url, {"actor": "x", "status": "investigating"}),
            ("POST", f"{url}/comments", {"actor": "x", "body": "hi"}),
            ("PATCH", f"{url}/steps/1", {"actor": "x", "done": True}),
            ("POST", "/api/live", {"case_id": ticket["case_id"]}),
            ("POST", "/api/annotations", {}),
            ("DELETE", url, None)]:
        response = demo.request(method, path, json=body)
        assert response.status_code == 403, (method, path)
        assert response.json()["detail"] == "this is a read-only demo"
    after = demo.get(url).json()
    assert after["status"] == "open" and len(after["events"]) == 1


def test_a_read_only_connection_refuses_writes(database, ticket):  # noqa: F811
    with connect(database, read_only=True) as conn:
        assert conn.execute("SELECT count(*) AS n FROM tickets").fetchone()["n"] == 1
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("UPDATE tickets SET title = 'x'")


def test_serve_demo_from_the_flag_or_the_environment(database, monkeypatch):  # noqa: F811
    served = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.append((app, kw)))
    assert dashboard_cli.main(["--database-url", database, "serve", "--demo",
                               "--host", "0.0.0.0", "--port", "9999"]) == 0
    monkeypatch.setenv("AIOPS_DEMO", "1")
    assert dashboard_cli.main(["--database-url", database, "serve"]) == 0
    monkeypatch.setenv("AIOPS_DEMO", "0")
    assert dashboard_cli.main(["--database-url", database, "serve"]) == 0
    assert [app.state.demo for app, _ in served] == [True, True, False]
    assert served[0][1] == {"host": "0.0.0.0", "port": 9999}
