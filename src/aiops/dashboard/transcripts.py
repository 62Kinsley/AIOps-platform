"""The steps of an agent session, from its ``claude -p`` stream-json transcript.

A step is a tool call with what the tool returned (``call``), text the model
wrote between calls (``note``), or its final answer (``answer``). The model's
thinking is not in the transcript (Claude Code omits it), nor are timestamps.
"""

from __future__ import annotations

import json
from typing import Any

from aiops.agent.claude_code import ANSWER_TOOL


class StepReader:
    """Turns stream-json lines into steps as they arrive (for live sessions too).

    ``feed(line)`` returns the steps the line completes: a call is returned once,
    when its result arrives (or, for a session cut short, by ``pending()``).
    ``take_started()`` returns the calls begun since it was last asked, still
    without a result.
    """

    def __init__(self) -> None:
        self.waiting: dict[str, dict] = {}
        self.started: list[dict] = []
        self.seq = 0

    def take_started(self) -> list[dict]:
        started, self.started = self.started, []
        return [dict(step) for step in started]

    def _step(self, **fields: Any) -> dict:
        step = {"seq": self.seq, "kind": fields.pop("kind"), "tool": None, "input": None,
                "output": None, "is_error": False, **fields}
        self.seq += 1
        return step

    def feed(self, line: str) -> list[dict]:
        if not line.startswith("{"):
            return []
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            return []
        content = (message.get("message") or {}).get("content")
        if not isinstance(content, list):
            return []
        steps = []
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if message.get("type") == "assistant" and kind == "text" and block.get("text", "").strip():
                steps.append(self._step(kind="note", output=block["text"].strip()))
            elif message.get("type") == "assistant" and kind == "tool_use":
                if block.get("name") == ANSWER_TOOL:
                    steps.append(self._step(kind="answer", input=block.get("input")))
                else:  # complete once its result arrives
                    step = self._step(kind="call", tool=block.get("name"), input=block.get("input"))
                    self.waiting[block.get("id")] = step
                    self.started.append(step)
            elif message.get("type") == "user" and kind == "tool_result":
                step = self.waiting.pop(block.get("tool_use_id"), None)
                if step is not None:
                    step["output"] = result_text(block.get("content"))
                    step["is_error"] = bool(block.get("is_error"))
                    steps.append(step)
        return steps

    def pending(self) -> list[dict]:
        """Calls that never got a result."""
        steps, self.waiting = list(self.waiting.values()), {}
        return steps


def read_steps(stdout: str) -> list[dict]:
    """Every step of a finished session, in the order the model took them."""
    reader = StepReader()
    steps = [step for line in stdout.splitlines() for step in reader.feed(line)]
    return sorted(steps + reader.pending(), key=lambda step: step["seq"])


def result_text(content: Any) -> str:
    """The text of a tool result, given as a string or as a list of content blocks."""
    if isinstance(content, list):
        return "".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return str(content or "")
