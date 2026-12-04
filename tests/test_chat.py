"""The dashboard's chat: one claude -p session per conversation, on a fake claude CLI that
reads the engineer's messages from stdin as Claude Code does with --input-format stream-json."""

import json
import sys
import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from aiops.agent.claude_code import TOOLS  # noqa: E402
from aiops.dashboard.api import create_app  # noqa: E402
from aiops.dashboard.chat import ALONE, CHAT_RULES, Chat, ChatRunner, Closed  # noqa: E402
from aiops.dashboard.live import Busy  # noqa: E402

FAKE_CHAT = r'''#!@PYTHON@
import json, os, sys
mode = os.environ.get("FAKE_CHAT_MODE", "ok")
argv = sys.argv[1:]
with open(os.environ["FAKE_CLAUDE_LOG"], "w") as log:
    json.dump({"argv": argv, "cwd_files": os.listdir("."),
               "claude_env": sorted(k for k in os.environ if k.startswith("CLAUDE"))}, log)
config = json.load(open(argv[argv.index("--mcp-config") + 1]))
budget = config["mcpServers"]["aiops-monitoring"]["args"]
counter = budget[budget.index("--counter") + 1]
model = argv[argv.index("--model") + 1]
def emit(message):
    print(json.dumps(message), flush=True)
turn = 0
for line in sys.stdin:
    text = json.loads(line)["message"]["content"]
    turn += 1
    emit({"type": "system", "subtype": "init", "tools": @TOOLS@ + ["StructuredOutput"],
          "model": model})
    calls = [{"type": "tool_use", "id": f"toolu_{turn}",
              "name": "mcp__aiops-monitoring__detect_anomalies",
              "input": {"case_id": "X", "service": "cartservice"}}]
    if mode == "stray" and turn == 2:
        calls.append({"type": "tool_use", "id": "toolu_bash", "name": "Bash", "input": {}})
    emit({"type": "assistant", "message": {"content": calls}})
    emit({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": f"toolu_{turn}", "content": "cpu rose first"}]}})
    used = open(counter).read().strip() if os.path.exists(counter) else "none"
    with open(counter, "w") as f:  # as if the turn had made 5 calls
        f.write("5")
    answer = {"reply": f"turn {turn}, budget used before: {used}, to: {text}",
              "root_causes": [{"service": "cartservice", "metric": "cpu"}],
              "fault": "cpu", "evidence": "cartservice cpu rose first"}
    emit({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "StructuredOutput", "input": answer}]}})
    emit({"type": "result", "subtype": "success", "is_error": False, "num_turns": 2,
          "total_cost_usd": 0.01 * turn, "structured_output": answer,
          "result": json.dumps(answer)})
'''


@pytest.fixture
def fake_chat(tmp_path, monkeypatch):
    path = tmp_path / "claude"
    path.write_text(FAKE_CHAT.replace("@PYTHON@", sys.executable)
                    .replace("@TOOLS@", json.dumps(sorted(TOOLS))))
    path.chmod(0o755)
    log = tmp_path / "fake-claude.json"
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(path))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("CLAUDECODE", "1")  # as inside a Claude Code session
    monkeypatch.delenv("FAKE_CHAT_MODE", raising=False)
    return log


def wait_for(chat: Chat, kind: str, count: int = 1, timeout: float = 20.0) -> list[dict]:
    """The chat's events once ``count`` of kind ``kind`` have arrived."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sum(e["type"] == kind for e in chat.events) >= count:
            return list(chat.events)
        time.sleep(0.05)
    raise AssertionError(f"no {count} {kind} events: {chat.events}")


def test_a_chat_answers_the_incident_and_then_follow_ups(
        incident_layout, planted_case_id, fake_chat, tmp_path):
    runs = tmp_path / "runs"
    app = create_app(None, layout=incident_layout, runs_dir=runs)
    client = TestClient(app)
    assert client.get("/api/chat").json()["enabled"]

    incident = client.get(f"/api/chat/incidents/{planted_case_id}").json()
    public = incident["public_id"]
    assert public in incident["message"] and "Online Boutique" in incident["message"]
    assert "RE2" not in incident["message"]  # the public id names no dataset
    assert client.get("/api/chat/incidents/RE2-OB-nope").status_code == 404
    # the first message must name the incident
    assert client.post("/api/chat", json={"case_id": planted_case_id,
                                          "message": "what broke?"}).status_code == 422
    assert client.post("/api/chat", json={"case_id": planted_case_id, "model": "gpt",
                                          "message": incident["message"]}).status_code == 422

    opened = client.post("/api/chat", json={"case_id": planted_case_id,
                                            "model": "claude-haiku-5-5",
                                            "message": incident["message"]}).json()
    assert opened["public_id"] == public and opened["turns"] == 1
    chat = app.state.chats.chats[opened["id"]]
    events = wait_for(chat, "reply")
    reply = [e for e in events if e["type"] == "reply"][0]
    assert reply["turn"] == 1 and reply["answer"]["services"] == ["cartservice"]
    assert reply["answer"]["fault"] == "cpu" and reply["answer"]["tool_calls"] == 1
    assert reply["reply"].startswith("turn 1, budget used before: 0, to: Find the root cause")
    assert ("step", "call") in [(e["type"], e.get("step", {}).get("kind")) for e in events]
    assert [e["type"] for e in events][:2] == ["started", "user"]

    # the session: the agent's tools and isolation, reading messages from stdin
    started = json.loads(fake_chat.read_text())
    argv = started["argv"]
    assert argv[argv.index("-p") + 1:argv.index("-p") + 3] == ["--input-format", "stream-json"]
    assert argv[argv.index("--tools") + 1] == ""
    assert {"--restricted", "--strict-mcp-config", "--no-session-persistence"} <= set(argv)
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--model") + 1] == "claude-haiku-5-5"
    system = argv[argv.index("--system-prompt") + 1]
    assert system.endswith(CHAT_RULES) and ALONE not in system
    assert "at most 20 tool calls" in system
    schema = json.loads(argv[argv.index("--json-schema") + 1])
    assert schema["required"][0] == "reply" and "root_causes" in schema["required"]
    assert started["cwd_files"] == [] and started["claude_env"] == []

    # a follow-up is a new turn of the same session, with a budget of its own
    assert client.post(f"/api/chat/{chat.id}/messages",
                       json={"text": "Why not frontend?"}).status_code == 200
    events = wait_for(chat, "reply", 2)
    second = [e for e in events if e["type"] == "reply"][1]
    assert second["reply"] == "turn 2, budget used before: 0, to: Why not frontend?"
    assert [e for e in events if e["type"] == "user"][1]["text"] == "Why not frontend?"

    assert client.post(f"/api/chat/{chat.id}/close").json()["closed"]
    with client.stream("GET", f"/api/chat/{chat.id}/events") as response:
        streamed = [json.loads(line[6:]) for line in response.iter_lines()
                    if line.startswith("data: ")]
    assert streamed[-1] == {"type": "closed", "error": None, "note": None}
    assert client.post(f"/api/chat/{chat.id}/messages", json={"text": "hi"}).status_code == 410
    assert client.get("/api/chat/nope/events").status_code == 404

    # the transcript: the engineer's messages and the session's output
    lines = [json.loads(line) for line in (runs / "chats" / f"{chat.id}.jsonl").read_text().splitlines()]
    assert lines[0]["type"] == "chat" and lines[0]["public_id"] == public
    assert lines[0]["turns"] == 2 and lines[0]["error"] is None
    asked = [m["message"]["content"] for m in lines if m.get("type") == "user"
             and isinstance(m["message"]["content"], str)]
    assert asked == [incident["message"], "Why not frontend?"]


def test_a_turn_that_breaks_the_isolation_ends_the_chat(
        incident_layout, planted_case_id, fake_chat, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CHAT_MODE", "stray")
    runner = ChatRunner(incident_layout, tmp_path)
    first = runner.incident(planted_case_id)["message"]
    chat = runner.start(planted_case_id, "claude-haiku-5-5", "medium", first)
    wait_for(chat, "reply")
    chat.send("Check the shell too")
    events = wait_for(chat, "closed")
    assert sum(e["type"] == "reply" for e in events) == 1  # the second answer is not passed on
    assert "outside the seven" in events[-1]["error"] and "Bash" in events[-1]["error"]
    with pytest.raises(Closed):
        chat.send("hello?")


def test_one_chat_at_a_time(incident_layout, planted_case_id, fake_chat, tmp_path):
    runner = ChatRunner(incident_layout, tmp_path)
    first = runner.incident(planted_case_id)["message"]
    chat = runner.start(planted_case_id, "claude-haiku-5-5", "medium", first)
    wait_for(chat, "reply")
    with pytest.raises(ValueError):
        chat.send("   ")
    chat.busy = True  # still answering: neither another message nor another chat
    with pytest.raises(Busy):
        chat.send("and now?")
    with pytest.raises(Busy):
        runner.start(planted_case_id, "claude-haiku-5-5", "medium", first)
    chat.busy = False
    second = runner.start(planted_case_id, "claude-haiku-5-5", "medium", first)
    assert chat.closed and chat.events[-1]["note"] == "closed: a new chat started"
    assert runner.open_chat() is second
    wait_for(second, "reply")
    second.close()


def test_an_idle_chat_closes(incident_layout, planted_case_id, fake_chat, tmp_path):
    runner = ChatRunner(incident_layout, tmp_path, idle_s=0.3)
    chat = runner.start(planted_case_id, "claude-haiku-5-5", "medium",
                        runner.incident(planted_case_id)["message"])
    events = wait_for(chat, "closed")
    assert events[-1]["note"] == "closed after being idle" and events[-1]["error"] is None


def test_chats_are_off_in_the_demo_and_without_data(incident_layout, planted_case_id):
    demo = TestClient(create_app(None, layout=incident_layout, demo=True))
    assert not demo.get("/api/chat").json()["enabled"]
    assert demo.post("/api/chat", json={"case_id": planted_case_id,
                                        "message": "x"}).status_code == 403
    assert TestClient(create_app(None)).post(
        "/api/chat", json={"case_id": planted_case_id, "message": "x"}).status_code == 503
