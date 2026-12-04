"""Chat: ask the agent about an incident, then ask it follow-up questions.

A chat is one ``claude -p`` session of the agent that reads the engineer's messages
from stdin as stream-json (:meth:`ClaudeCodeAgent.chat_command`). The conversation
stays in that process: nothing goes to Claude Code's session store. The session has
the seven tools and the isolation of ``aiops-eval run agent``, and every turn is
checked as a run's session is: its tools, its model and the calls it made.

The system prompt is the agent's, told that this is a conversation (``CHAT_RULES``).
Each answer is the agent's answer (root causes, fault type, evidence) plus ``reply``,
its message to the engineer. The first message must name the incident by its public
id. Each answer gets the tool-call budget of a run's case.

Chats are not scored. Each one's transcript is kept in ``<runs dir>/chats/<id>.jsonl``.
They run on the account's plan, so one chat is open at a time, and one left idle for
``IDLE_S`` closes.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from aiops.agent.claude_code import ClaudeCodeAgent, UsageLimit, _child_env, _json_object
from aiops.agent.prompt import task
from aiops.agent.transcripts import StepReader
from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindCase
from aiops.dashboard.live import EFFORTS, MODELS, Busy, EventLog, find_case

CHATS_DIR = "chats"
IDLE_S = 900.0
MAX_MESSAGE = 4000
# The evaluation's prompt tells the agent that nobody will answer it. In a chat, somebody does.
ALONE = " Work on your own: nobody will answer questions."
CHAT_RULES = """

This is a conversation with the on-call engineer. Their first message names the incident: \
investigate it as above, then answer. They may then ask follow-up questions. Answer each from \
what you have found, and call the tools again when a question needs evidence you have not \
seen; the limit on tool calls applies to each answer. In every answer, reply is your message \
to the engineer: plain sentences that answer their latest message, without JSON. root_causes, \
fault and evidence always hold your current conclusion."""


class Closed(RuntimeError):
    """The chat has ended."""


def chat_system(agent: ClaudeCodeAgent) -> str:
    """The agent's system prompt, told that this is a conversation."""
    return agent.system.replace(ALONE, "") + CHAT_RULES


def chat_schema(schema: dict) -> dict:
    """The agent's answer schema, with ``reply`` (its message to the engineer) first."""
    return {**schema, "properties": {"reply": {"type": "string"}, **schema["properties"]},
            "required": ["reply", *schema["required"]]}


class Chat(EventLog):
    """One conversation about one incident, in one ``claude -p`` process.

    Events: ``started``; then per turn ``user`` (the engineer's message), ``step`` (the
    agent's tool calls and notes, as in a live session) and ``reply`` (its answer); and
    ``closed`` last, with the error that ended the chat, if any.
    """

    def __init__(self, case: BlindCase, agent: ClaudeCodeAgent, directory: Path,
                 idle_s: float = IDLE_S):
        super().__init__()
        self.case_id, self.public_id, self.system = case.case_id, case.public_id, case.system
        self.agent, self.model, self.effort = agent, agent.model, agent.effort
        self.transcript = directory / f"{self.id}.jsonl"
        self.idle_s = idle_s
        self.started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.turns = 0
        self.busy = False
        self.closed = False
        self._lock = threading.RLock()
        self._lines: list[str] = []  # the session: the engineer's messages and its output
        self._turn: list[str] = []  # the output of the turn now running
        self._began = 0.0
        self._timer: threading.Timer | None = None
        self._reader = StepReader()
        self._tmp = tempfile.TemporaryDirectory(prefix="aiops-chat-")
        tmp = Path(self._tmp.name)
        (tmp / "work").mkdir()  # the session's working directory: empty
        self._counter = tmp / "tool-calls"  # the budget the session's servers share
        config = tmp / "mcp.json"
        config.write_text(json.dumps(agent.mcp_config(counter=self._counter)))
        self._stderr = open(tmp / "stderr.txt", "w+")
        command = agent.chat_command(config, chat_system(agent),
                                     chat_schema(agent.code.prompt.ANSWER_SCHEMA))
        self._proc = subprocess.Popen(command, cwd=tmp / "work", env=_child_env(),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self._stderr, text=True)
        self.push({"type": "started", **self.describe()})
        threading.Thread(target=self._read, daemon=True).start()

    def describe(self) -> dict:
        return {"id": self.id, "case_id": self.case_id, "public_id": self.public_id,
                "system": self.system, "model": self.model, "effort": self.effort,
                "turns": self.turns, "busy": self.busy, "closed": self.closed}

    def send(self, text: str) -> None:
        """The engineer's next message. The agent answers it in ``step`` and ``reply`` events."""
        text = text.strip()
        if not text:
            raise ValueError("the message is empty")
        if len(text) > MAX_MESSAGE:
            raise ValueError(f"a message holds at most {MAX_MESSAGE} characters")
        with self._lock:
            if self.closed:
                raise Closed("this chat has ended: start a new one")
            if self.busy:
                raise Busy("the agent is still answering")
            if not self.turns and self.public_id not in text:
                raise ValueError(f"the first message must name the incident, {self.public_id}")
            self.busy, self.turns = True, self.turns + 1
            self._turn, self._began = [], time.perf_counter()
            self._counter.write_text("0")  # each answer gets the budget of a run's case
            line = json.dumps({"type": "user", "message": {"role": "user", "content": text}})
            self._lines.append(line)
            self.push({"type": "user", "turn": self.turns, "text": text})
            self._arm(self.agent.timeout_s, lambda: self.close("the agent took too long to answer"))
            try:
                self._proc.stdin.write(line + "\n")
                self._proc.stdin.flush()
            except (OSError, ValueError):  # the session is gone
                self.close("the session ended: " + self._stderr_tail())

    def close(self, error: str | None = None, note: str | None = None) -> None:
        """End the chat: stop the session and keep its transcript."""
        with self._lock:
            if self.closed:
                return
            self.closed, self.busy = True, False
            if self._timer is not None:
                self._timer.cancel()
        try:
            self._proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        with self._lock:
            self.transcript.parent.mkdir(parents=True, exist_ok=True)
            head = {"type": "chat", "case_id": self.case_id, "public_id": self.public_id,
                    "model": self.model, "effort": self.effort, "started": self.started,
                    "turns": self.turns, "error": error}
            self.transcript.write_text("\n".join([json.dumps(head), *self._lines]) + "\n")
        self._stderr.close()
        self._tmp.cleanup()
        self.push({"type": "closed", "error": error, "note": note}, last=True)

    def _read(self) -> None:
        for raw in self._proc.stdout:
            line = raw.rstrip("\n")
            with self._lock:
                self._lines.append(line)
                self._turn.append(line)
            done = self._reader.feed(line)
            for step in self._reader.take_started():
                self.push({"type": "step", "turn": self.turns, "step": {**step, "running": True}})
            for step in done:
                self.push({"type": "step", "turn": self.turns, "step": step})
            message = _message(line)
            if message is not None and message.get("type") == "result":
                self._answered(message)
        if not self.closed:
            self.close("the session ended: " + self._stderr_tail())

    def _answered(self, result: dict) -> None:
        """A turn ended: check it as a run's session is checked, and pass on the answer."""
        with self._lock:
            turn = "\n".join(self._turn)
            seconds = round(time.perf_counter() - self._began, 1)
        try:
            prediction = self.agent.parse(turn, stderr=self._stderr_tail())
        except UsageLimit as limit:
            return self.close(f"usage limit: {limit}")
        except Exception as exc:  # the session failed, or broke its isolation
            return self.close(f"{type(exc).__name__}: {exc}")
        answer = result.get("structured_output") or _json_object(result.get("result") or "") or {}
        info = prediction.info
        with self._lock:
            self.busy = False
            self.push({"type": "reply", "turn": self.turns, "reply": answer.get("reply") or "",
                       "answer": {"services": prediction.services,
                                  "root_causes": info["root_causes"], "fault": info["fault"],
                                  "evidence": info["evidence"], "tool_calls": info["tool_calls"],
                                  "seconds": seconds}})
            self._arm(self.idle_s, lambda: self.close(note="closed after being idle"))

    def _arm(self, seconds: float, action: Callable[[], None]) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(seconds, action)
        self._timer.daemon = True
        self._timer.start()

    def _stderr_tail(self) -> str:
        try:
            self._stderr.seek(0)
            return self._stderr.read().strip()[-300:] or "no output"
        except (OSError, ValueError):
            return "no output"


class ChatRunner:
    """Opens chats, one at a time: a new chat closes the one before it."""

    def __init__(self, layout: DataLayout, runs_dir: Path,
                 agent: Callable[..., ClaudeCodeAgent] = ClaudeCodeAgent, idle_s: float = IDLE_S):
        self.layout, self.directory = layout, runs_dir / CHATS_DIR
        self.agent, self.idle_s = agent, idle_s
        self.chats: dict[str, Chat] = {}
        self._lock = threading.Lock()

    def open_chat(self) -> Chat | None:
        return next((c for c in self.chats.values() if not c.closed), None)

    def incident(self, case_id: str) -> dict:
        """What the agent may be told of a case: its public id and system, and the first
        message of a chat about it (the evaluation's task)."""
        case = find_case(self.layout, case_id)
        return {"case_id": case.case_id, "public_id": case.public_id, "system": case.system,
                "message": task(case)}

    def start(self, case_id: str, model: str, effort: str, message: str) -> Chat:
        """A chat about one case, opened with the engineer's first message."""
        if model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)}")
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
        case = find_case(self.layout, case_id)
        if case.public_id not in message:
            raise ValueError(f"the first message must name the incident, {case.public_id}")
        with self._lock:
            current = self.open_chat()
            if current is not None:
                if current.busy:
                    raise Busy("the agent is still answering in another chat")
                current.close(note="closed: a new chat started")
            chat = Chat(case, self.agent(self.layout, model=model, effort=effort),
                        self.directory, self.idle_s)
            self.chats[chat.id] = chat
        chat.send(message)
        return chat


def _message(line: str) -> dict | None:
    if not line.startswith("{"):
        return None
    try:
        message = json.loads(line)
    except json.JSONDecodeError:
        return None
    return message if isinstance(message, dict) else None
