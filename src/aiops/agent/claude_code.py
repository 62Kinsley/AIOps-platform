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
model, and called nothing else, or the case fails. A call to a tool name the
session does not have (say, the right tool under the wrong server's prefix) runs
nothing: Claude Code answers it with "No such tool available" and the model goes
on. Such calls are recorded in the prediction, not failed.

Each server runs under ``budget.py``, which enforces ``max_tool_calls`` for the
session: past it, calls are refused and the model is told to answer. ``code``
selects an agent version (the prompt and tools of a git commit, see
:mod:`aiops.agent.versions`); ``prompt_template`` replaces the system prompt.

For ablations, ``without`` takes some of the seven away (``--disallowedTools``
removes them from the session). The prompt stays as it is, so it may still name
a tool that is gone; a call to one is refused the same way and recorded. The
check then expects exactly the tools that are left.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import aiops
from aiops.agent.prompt import prompt_version
from aiops.agent.versions import AgentCode, current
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
# get_incident_overview -> mcp__aiops-monitoring__get_incident_overview
FULL_NAMES = {tool: f"mcp__{server}__{tool}" for server, tools in SERVERS.items() for tool in tools}
# Added by --json-schema: the model hands in its final answer with it. It reads nothing.
ANSWER_TOOL = "StructuredOutput"
BUNDLED_CLI = ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude"
BUDGET = str(Path(__file__).resolve().with_name("budget.py"))  # runs a server under the budget


class AgentError(RuntimeError):
    """The session failed, or did not run under the isolation it must have."""


class UsageLimit(StopRun):
    """The account hit a usage or rate limit: stop the run and continue it later."""


# How a session that failed on the account's limits reports it, in its result or stderr,
# e.g. "You've hit your 5-hour limit · resets 4:30pm (America/Los_Angeles)".
LIMIT_MESSAGE = re.compile(
    r"usage limit|rate limit|hit your\b.{0,30}?\blimit|limit reached|\b429\b", re.I)
# How Claude Code answers a call to a tool the session does not have, e.g.
# "<tool_use_error>Error: No such tool available: mcp__aiops-monitoring__search_runbooks</tool_use_error>".
NO_SUCH_TOOL = "No such tool available"


def tools_version(src: Path | None = None) -> str:
    """A hash of the code and data behind the seven tools (the Monitoring and Knowledge
    servers and their shared MCP support): like the prompt version, part of the agent's
    parameters, so that a run made with other tool outputs or runbooks is not resumed.
    ``src``: the source tree of another agent version (default: the running code's)."""
    root = (src / "aiops") if src is not None else Path(aiops.__file__).resolve().parent
    files = [root / "mcp_support.py"] + sorted(
        path for package in ("monitoring", "knowledge") for path in (root / package).rglob("*")
        if path.suffix in {".py", ".md", ".json"})
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:8]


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
                 without: Iterable[str] = (), prompt_template: str | None = None,
                 code: AgentCode | None = None, claude_bin: str | None = None,
                 runbook_ranking: str = "bm25"):
        self.layout = layout or DataLayout.default()
        # the agent version (prompt and tools), and another system prompt if one is given
        self.code = code or current()
        module = self.code.prompt
        self.system = (module.system_prompt(max_tool_calls) if prompt_template is None
                       else prompt_template.replace("{max_tool_calls}", str(max_tool_calls)))
        self.prompt_version = (module.PROMPT_VERSION if prompt_template is None
                               else prompt_version(prompt_template, module.TASK,
                                                   module.ANSWER_SCHEMA))
        self.model = model
        self.effort = effort
        self.max_tool_calls = max_tool_calls
        self.timeout_s = timeout_s
        self.common_metrics_only = common_metrics_only
        # tools taken away for an ablation, by their names without the server prefix
        self.without = sorted(set(without))
        unknown = sorted(set(self.without) - set(FULL_NAMES))
        if unknown:
            raise ValueError(f"no such tools: {', '.join(unknown)}; the seven are "
                             f"{', '.join(FULL_NAMES)}")
        self.removed = sorted(FULL_NAMES[tool] for tool in self.without)
        self.tools = TOOLS - set(self.removed)  # what the session must have
        # how search_runbooks ranks: bm25, or vector / hybrid (ChromaDB, aiops.knowledge.vectors)
        self.runbook_ranking = runbook_ranking
        if runbook_ranking not in ("bm25", "vector", "hybrid"):
            raise ValueError(f"runbook ranking must be bm25, vector or hybrid, not "
                             f"{runbook_ranking!r}")
        if runbook_ranking != "bm25" and not (self.code.src / "aiops" / "knowledge"
                                              / "vectors.py").is_file():
            raise ValueError("this agent version's Knowledge server ranks runbooks by BM25 only")
        self.claude_bin = claude_bin or find_claude()
        # where to keep each session's stream-json transcript, e.g. <run dir>/transcripts
        self.transcript_dir: Path | None = None
        self.name = (f"agent-{model.removeprefix('claude-')}" + (f"-{effort}" if effort else "")
                     + (f"-{runbook_ranking}" if runbook_ranking != "bm25" else "")
                     + (f"-without-{'-'.join(self.without)}" if self.without else ""))
        self.params = {"backend": "claude-code", "model": model, "effort": effort,
                       "max_tool_calls": max_tool_calls, "common_metrics_only": common_metrics_only,
                       "prompt": self.prompt_version, "tools": tools_version(self.code.src)}
        if self.without:  # absent otherwise, so that runs of all seven tools still resume
            self.params["without"] = self.without
        if runbook_ranking != "bm25":  # likewise
            self.params["runbook_ranking"] = runbook_ranking

    def rank(self, case: BlindCase, on_line: Callable[[str], None] | None = None) -> Prediction:
        """Investigate one case. ``on_line`` gets each line of the session's stream-json
        output as it arrives (the dashboard's live view)."""
        with tempfile.TemporaryDirectory(prefix="aiops-agent-") as tmp:
            work = Path(tmp) / "work"  # the session's working directory: empty
            work.mkdir()
            config = Path(tmp) / "mcp.json"
            # the tool-call budget that the session's servers share
            config.write_text(json.dumps(self.mcp_config(counter=Path(tmp) / "tool-calls")))
            command = self.command(case, config)
            with open(Path(tmp) / "stderr.txt", "w+") as stderr:
                proc = subprocess.Popen(command, cwd=work, env=_child_env(),
                                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=stderr, text=True)
                timer = threading.Timer(self.timeout_s, proc.kill)
                timer.start()
                lines = []
                try:
                    for line in proc.stdout:
                        lines.append(line)
                        if on_line is not None:
                            on_line(line.rstrip("\n"))
                    proc.wait()
                finally:
                    timed_out = not timer.is_alive() and proc.returncode == -9
                    timer.cancel()
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                stderr.seek(0)
                errors = stderr.read()
        stdout = "".join(lines)
        if self.transcript_dir is not None:
            self.transcript_dir.mkdir(parents=True, exist_ok=True)
            (self.transcript_dir / f"{case.case_id}.jsonl").write_text(stdout)
        if timed_out:
            raise subprocess.TimeoutExpired(command, self.timeout_s, output=stdout, stderr=errors)
        return self.parse(stdout, stderr=errors)

    def mcp_config(self, counter: Path | None = None) -> dict:
        """The two servers, from the agent version's code. With ``counter``, each runs
        under the shared tool-call budget (``budget.py``), which refuses calls past
        ``max_tool_calls``."""
        monitoring = ["aiops.monitoring.server", "--data-dir",
                      str(Path(self.layout.root).resolve())]
        if self.common_metrics_only:
            monitoring.append("--common-metrics")
        env = {"PYTHONPATH": str(self.code.src)}

        def server(args: list[str]) -> dict:
            if counter is None:
                return {"command": sys.executable, "args": ["-m", *args], "env": env}
            budget = [BUDGET, "--max-calls", str(self.max_tool_calls), "--counter", str(counter)]
            return {"command": sys.executable, "args": [*budget, *args], "env": env}

        knowledge = ["aiops.knowledge.server"]
        if self.runbook_ranking != "bm25":
            knowledge += ["--ranking", self.runbook_ranking]
        return {"mcpServers": {"aiops-monitoring": server(monitoring),
                               "aiops-knowledge": server(knowledge)}}

    def command(self, case: BlindCase, config: Path) -> list[str]:
        return self._command(["-p", self.code.prompt.task(case)], config, self.system,
                             self.code.prompt.ANSWER_SCHEMA)

    def chat_command(self, config: Path, system: str, schema: dict) -> list[str]:
        """A session that reads the engineer's messages from stdin as stream-json, one turn
        each, with the tools and isolation of :meth:`command` (the dashboard's chat)."""
        return self._command(["-p", "--input-format", "stream-json"], config, system, schema)

    def _command(self, head: list[str], config: Path, system: str, schema: dict) -> list[str]:
        cmd = [self.claude_bin, *head,
               "--model", self.model,
               "--system-prompt", system,
               "--json-schema", json.dumps(schema),
               "--tools", "", "--restricted",
               "--strict-mcp-config", "--mcp-config", str(config),
               "--allowedTools", *(f"mcp__{server}" for server in SERVERS),
               *(["--disallowedTools", *self.removed] if self.removed else []),
               "--permission-mode", "dontAsk", "--permission-prompts", "none",
               "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
        if self.effort:
            cmd += ["--effort", self.effort]
        return cmd

    def parse(self, stdout: str, *, stderr: str = "") -> Prediction:
        """Check a session's stream-json transcript and turn its answer into a Prediction."""
        init, result, calls, unknown = None, None, [], set()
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
                        calls.append({"id": block.get("id"), "tool": block.get("name"),
                                      "input": block.get("input")})
            elif kind == "user":
                content = (message.get("message") or {}).get("content")
                for block in content if isinstance(content, list) else []:
                    if (block.get("type") == "tool_result" and block.get("is_error")
                            and block.get("tool_use_id")
                            and NO_SUCH_TOOL in _text(block.get("content"))):
                        unknown.add(block["tool_use_id"])
            elif kind == "result":
                result = message
        failed = result is None or result.get("is_error") or result.get("subtype") != "success"
        if failed:
            report = f"{(result or {}).get('result') or ''} {stderr.strip()[-300:]}".strip()
            if LIMIT_MESSAGE.search(report):
                raise UsageLimit(report[:300])
        if init is None:
            raise AgentError("the session did not start: " + (stderr.strip()[-300:] or "no output"))
        expected = "the seven" if not self.removed else f"the {len(self.tools)} left of the seven"
        tools = set(init.get("tools") or []) - {ANSWER_TOOL}
        if tools != self.tools:
            raise AgentError(f"the session's tools were not {expected}: "
                             f"extra {sorted(tools - self.tools)}, missing {sorted(self.tools - tools)}")
        if init.get("model") != self.model:
            raise AgentError(f"the session ran {init.get('model')}, not {self.model}")
        # Calls Claude Code refused because the session has no such tool ran nothing.
        misnamed = [c["tool"] for c in calls if c["id"] in unknown]
        calls = [c for c in calls if c["id"] not in unknown]
        stray = sorted({c["tool"] for c in calls} - self.tools - {ANSWER_TOOL})
        if stray:
            raise AgentError(f"the session called tools outside {expected}: {stray}")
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
            "unknown_tool_calls": misnamed,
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


def tool_free_command(claude_bin: str, model: str, effort: str | None, system: str,
                      schema: dict) -> list[str]:
    """A ``claude -p`` session that only reads its input (stdin) and answers in ``schema``:
    no tools, no MCP servers. The judge and the fixed pipeline use it."""
    cmd = [claude_bin, "-p", "--model", model, "--system-prompt", system,
           "--json-schema", json.dumps(schema), "--tools", "", "--restricted",
           "--strict-mcp-config", "--permission-mode", "dontAsk",
           "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
    if effort:
        cmd += ["--effort", effort]
    return cmd


def parse_tool_free(stdout: str, *, stderr: str = "", model: str, who: str,
                    error: type[Exception] = AgentError) -> tuple[dict | None, dict]:
    """The answer and the cost of a :func:`tool_free_command` session, from its stream-json
    transcript, after checking that it ran ``model`` with no tools and called none. ``who``
    names the session in errors ("the judge"); a usage limit raises :class:`UsageLimit`."""
    init, result, calls = None, None, []
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("type") == "system" and message.get("subtype") == "init":
            init = message
        elif message.get("type") == "assistant":
            calls += [b.get("name") for b in (message.get("message") or {}).get("content") or []
                      if isinstance(b, dict) and b.get("type") == "tool_use"]
        elif message.get("type") == "result":
            result = message
    failed = result is None or result.get("is_error") or result.get("subtype") != "success"
    report = f"{(result or {}).get('result') or ''} {stderr.strip()[-300:]}".strip()
    if failed and LIMIT_MESSAGE.search(report):
        raise UsageLimit(report[:300])
    if init is None:
        raise error(f"{who}'s session did not start: " + (stderr.strip()[-300:] or "no output"))
    tools = set(init.get("tools") or []) - {ANSWER_TOOL}
    if tools or init.get("mcp_servers"):
        raise error(f"{who}'s session had tools: {sorted(tools)}")
    if init.get("model") != model:
        raise error(f"{who}'s session ran {init.get('model')}, not {model}")
    if set(calls) - {ANSWER_TOOL}:
        raise error(f"{who} called tools: {sorted(set(calls) - {ANSWER_TOOL})}")
    if failed:
        raise error(f"{(result or {}).get('subtype')}: {report[:300]}")
    answer = result.get("structured_output") or _json_object(result.get("result") or "")
    usage = result.get("usage") or {}
    return answer, {"cost_usd": result.get("total_cost_usd"),
                    "duration_s": round((result.get("duration_ms") or 0) / 1000, 1),
                    "tokens": {k: usage.get(k) for k in (
                        "input_tokens", "output_tokens", "cache_read_input_tokens",
                        "cache_creation_input_tokens")},
                    "claude_code": init.get("claude_code_version"),
                    "result": result.get("result")}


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


def _text(content: Any) -> str:
    """The text of a tool result, given as a string or as a list of content blocks."""
    if isinstance(content, list):
        return " ".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    return str(content or "")


def _compact(call: dict) -> str:
    """``detect_anomalies(service=cartservice)``: a tool call without its server prefix or case id."""
    name = str(call["tool"]).rsplit("__", 1)[-1]
    args = {k: v for k, v in (call.get("input") or {}).items() if k != "case_id"}
    return f"{name}({', '.join(f'{k}={v}' for k, v in args.items())})"
