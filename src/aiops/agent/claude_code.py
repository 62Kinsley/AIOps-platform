"""An LLM RCA agent that runs on Claude Code's headless mode (``claude -p``).

Each case gets a fresh ``claude -p`` process in an empty temporary directory,
whose only tools are the seven of the Monitoring and Knowledge MCP servers:

- ``--tools ""``: no built-in tools (no file reading, shell or web access);
- ``--strict-mcp-config``: no MCP servers but ours (none of the account's connectors);
- ``--restricted``: no user, project or local settings, hence no hooks or plugins;
- ``--permission-mode dontAsk``: any tool not pre-approved is denied.

The agent therefore sees the blind view only through the tools, and nothing of
the labels. The session uses the machine's Claude Code login (a claude.ai
subscription or an API key). Its final answer is validated against
:data:`~aiops.agent.prompt.ANSWER_SCHEMA` (``--json-schema``). Every session is
checked afterwards: it must have had exactly the seven tools, run the requested
model, and called nothing else, or the case fails.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import aiops
from aiops.agent.prompt import ANSWER_SCHEMA, PROMPT_VERSION, system_prompt, task
from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindCase
from aiops.evaluation.runner import Prediction, StopRun

DEFAULT_MODEL = "claude-opus-5-5"
SERVERS = {
    "aiops-monitoring": ["get_incident_overview", "detect_anomalies", "query_metrics",
                         "search_logs", "query_traces"],
    "aiops-knowledge": ["get_service_topology", "search_runbooks"],
}
TOOLS = frozenset(f"mcp__{server}__{tool}" for server, tools in SERVERS.items() for tool in tools)
# Added by --json-schema: the model hands in its final answer with it. It reads nothing.
ANSWER_TOOL = "StructuredOutput"
BUNDLED_CLI = ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"


class AgentError(RuntimeError):
    """The session failed, or did not run under the isolation it must have."""


class UsageLimit(StopRun):
    """The account hit a usage or rate limit: stop the run and continue it later."""


# How a session that failed on the account's limits reports it, in its result or stderr,
# e.g. "You've hit your 5-hour limit · resets 4:30pm (America/Los_Angeles)".
LIMIT_MESSAGE = re.compile(
    r"usage limit|rate limit|hit your\b.{0,30}?\blimit|limit reached|\b429\b", re.I)


def find_claude() -> str:
    """The Claude Code CLI: $AIOPS_CLAUDE_BIN, ``claude`` on PATH, or the VS Code extension's."""
    explicit = os.environ.get("AIOPS_CLAUDE_BIN") or shutil.which("claude")
    if explicit:
        return explicit
    bundled = list(Path.home().glob(BUNDLED_CLI))
    if bundled:
        return str(max(bundled, key=lambda p: p.stat().st_mtime))
    raise FileNotFoundError("Claude Code CLI not found: install it, or set AIOPS_CLAUDE_BIN")


class ClaudeCodeAgent:
    """Investigates one case per ``claude -p`` session and returns its ranked answer."""

    def __init__(self, layout: DataLayout | None = None, *, model: str = DEFAULT_MODEL,
                 effort: str | None = "medium", max_tool_calls: int = 20,
                 timeout_s: float = 900.0, common_metrics_only: bool = False,
                 claude_bin: str | None = None):
        self.layout = layout or DataLayout.default()
        self.model = model
        self.effort = effort
        self.max_tool_calls = max_tool_calls
        self.timeout_s = timeout_s
        self.common_metrics_only = common_metrics_only
        self.claude_bin = claude_bin or find_claude()
        # where to keep each session's stream-json transcript, e.g. <run dir>/transcripts
        self.transcript_dir: Path | None = None
        self.name = f"agent-{model.removeprefix('claude-')}" + (f"-{effort}" if effort else "")
        self.params = {"backend": "claude-code", "model": model, "effort": effort,
                       "max_tool_calls": max_tool_calls, "common_metrics_only": common_metrics_only,
                       "prompt": PROMPT_VERSION}

    def rank(self, case: BlindCase) -> Prediction:
        with tempfile.TemporaryDirectory(prefix="aiops-agent-") as tmp:
            work = Path(tmp) / "work"  # the session's working directory: empty
            work.mkdir()
            config = Path(tmp) / "mcp.json"
            config.write_text(json.dumps(self.mcp_config()))
            proc = subprocess.run(self.command(case, config), cwd=work, env=_child_env(),
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  timeout=self.timeout_s)
        if self.transcript_dir is not None:
            self.transcript_dir.mkdir(parents=True, exist_ok=True)
            (self.transcript_dir / f"{case.case_id}.jsonl").write_text(proc.stdout)
        return self.parse(proc.stdout, stderr=proc.stderr)

    def mcp_config(self) -> dict:
        src = str(Path(aiops.__file__).resolve().parents[1])
        monitoring = ["-m", "aiops.monitoring.server", "--data-dir",
                      str(Path(self.layout.root).resolve())]
        if self.common_metrics_only:
            monitoring.append("--common-metrics")
        env = {"PYTHONPATH": src}
        return {"mcpServers": {
            "aiops-monitoring": {"command": sys.executable, "args": monitoring, "env": env},
            "aiops-knowledge": {"command": sys.executable, "args": ["-m", "aiops.knowledge.server"],
                                "env": env},
        }}

    def command(self, case: BlindCase, config: Path) -> list[str]:
        cmd = [self.claude_bin, "-p", task(case),
               "--model", self.model,
               "--system-prompt", system_prompt(self.max_tool_calls),
               "--json-schema", json.dumps(ANSWER_SCHEMA),
               "--tools", "", "--restricted",
               "--strict-mcp-config", "--mcp-config", str(config),
               "--allowedTools", *(f"mcp__{server}" for server in SERVERS),
               "--permission-mode", "dontAsk", "--permission-prompts", "none",
               "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
        if self.effort:
            cmd += ["--effort", self.effort]
        return cmd

    def parse(self, stdout: str, *, stderr: str = "") -> Prediction:
        """Check a session's stream-json transcript and turn its answer into a Prediction."""
        init, result, calls = None, None, []
        for line in stdout.splitlines():
            if not line.startswith("{"):
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = message.get("type")
            if kind == "system" and message.get("subtype") == "init":
                init = message
            elif kind == "assistant":
                for block in (message.get("message") or {}).get("content") or []:
                    if block.get("type") == "tool_use":
                        calls.append({"tool": block.get("name"), "input": block.get("input")})
            elif kind == "result":
                result = message
        failed = result is None or result.get("is_error") or result.get("subtype") != "success"
        if failed:
            report = f"{(result or {}).get('result') or ''} {stderr.strip()[-300:]}".strip()
            if LIMIT_MESSAGE.search(report):
                raise UsageLimit(report[:300])
        if init is None:
            raise AgentError("the session did not start: " + (stderr.strip()[-300:] or "no output"))
        tools = set(init.get("tools") or []) - {ANSWER_TOOL}
        if tools != TOOLS:
            raise AgentError(f"the session's tools were not the seven: extra {sorted(tools - TOOLS)}, "
                             f"missing {sorted(TOOLS - tools)}")
        if init.get("model") != self.model:
            raise AgentError(f"the session ran {init.get('model')}, not {self.model}")
        stray = sorted({c["tool"] for c in calls} - TOOLS - {ANSWER_TOOL})
        if stray:
            raise AgentError(f"the session called tools outside the seven: {stray}")
        calls = [c for c in calls if c["tool"] != ANSWER_TOOL]
        if result is None:
            raise AgentError("the session ended without a result: " + stderr.strip()[-300:])
        if result.get("is_error") or result.get("subtype") != "success":
            raise AgentError(f"{result.get('subtype')}: {str(result.get('result'))[:300]}")
        answer = result.get("structured_output") or _json_object(result.get("result") or "")
        causes = (answer or {}).get("root_causes")
        if not causes:
            raise AgentError("the answer has no root_causes: " + str(result.get("result"))[:300])

        services = [c["service"] for c in causes]
        indicators = [f"{c['service']}_{c['metric']}" for c in causes if c.get("metric") != "unknown"]
        usage = result.get("usage") or {}
        info: dict[str, Any] = {
            "fault": answer.get("fault"),
            "evidence": answer.get("evidence"),
            "root_causes": causes,
            "tool_calls": len(calls),
            "over_budget": len(calls) > self.max_tool_calls,
            "calls": [_compact(c) for c in calls],
            "turns": result.get("num_turns"),
            "duration_s": round((result.get("duration_ms") or 0) / 1000, 1),
            # Claude Code's estimate at API prices; a subscription is not billed per token
            "cost_usd": result.get("total_cost_usd"),
            "tokens": {key: usage.get(key) for key in ("input_tokens", "output_tokens",
                                                       "cache_read_input_tokens",
                                                       "cache_creation_input_tokens")},
            "claude_code": init.get("claude_code_version"),
        }
        return Prediction(services=services, indicators=indicators, info=info)


def _child_env() -> dict[str, str]:
    """This process's environment without the variables of a surrounding Claude Code session."""
    return {k: v for k, v in os.environ.items()
            if not k.startswith("CLAUDE") or k == "CLAUDE_CONFIG_DIR"}


def _json_object(text: str) -> dict | None:
    """The JSON object in a text answer, for a session that returned no structured output."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _compact(call: dict) -> str:
    """``detect_anomalies(service=cartservice)``: a tool call without its server prefix or case id."""
    name = str(call["tool"]).rsplit("__", 1)[-1]
    args = {k: v for k, v in (call.get("input") or {}).items() if k != "case_id"}
    return f"{name}({', '.join(f'{k}={v}' for k, v in args.items())})"
