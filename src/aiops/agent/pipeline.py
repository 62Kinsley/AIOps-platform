"""The LLM with a fixed diagnostic pipeline: the method comparison's step between the
baselines and the agent.

The agent decides which tool to call next. Here code calls the same tools, in
a fixed order that follows the agent's own instructions:

1. ``get_incident_overview``;
2. ``detect_anomalies`` over the whole system;
3. ``detect_anomalies`` for each of the three candidate services that step 2
   ranks highest;
4. where the case has logs, ``search_logs`` over the whole system and for the
   highest of those services that has logs;
5. where it has traces, ``query_traces`` over the whole system;
6. ``get_service_topology`` of the system;
7. ``search_runbooks("fault-types")``.

The model then reads every output at once, in a ``claude -p`` session without
tools, and answers in the agent's schema. The tools are the agent's own code
(the services behind the MCP servers, serialised the same way), so they read the
blind view only, and the answer is scored like the agent's.

The run's transcript holds the pipeline's calls as if a model had made them
(marked ``"pipeline": true``), then the session, so that the judge and the
dashboard read it like an agent's.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aiops.agent.claude_code import (FULL_NAMES, AgentError, _child_env, find_claude,
                                     parse_tool_free, tool_free_command, tools_version)
from aiops.agent.prompt import ANSWER_SCHEMA, task
from aiops.data.catalog import DataLayout
from aiops.data.dataset import BlindCase
from aiops.evaluation.runner import Prediction
from aiops.knowledge.service import KnowledgeBase
from aiops.mcp_support import ToolError, call
from aiops.monitoring.service import MonitoringService

TOP_SERVICES = 3

PIPELINE_PROMPT = """\
You are an on-call site reliability engineer. You investigate one incident of a microservice \
system and name its root-cause service: the service into which a single fault was injected at \
about the time of the alert. You have no tools. A fixed diagnostic pipeline has already queried \
the incident's telemetry and the system's knowledge base; its outputs follow the task, in the \
order it ran them:
- get_incident_overview;
- detect_anomalies over the whole system, then for each of the three candidate services it \
ranks highest;
- search_logs over the whole system and for the highest-ranked of those services that has \
logs (where the case has logs), and query_traces over the whole system (where it has traces);
- get_service_topology, and search_runbooks("fault-types").

How to read them:
- Tell the faulty service from its victims. Symptoms travel from a faulty service to the \
services that call it, so compare onsets, follow the call graph, and check traces and logs \
where the case has them.
- A high anomaly score alone is not proof. A series whose baseline was flat (flat_baseline: true), \
such as an error count that was zero before the alert, scores very high on its first change.
- Names that are not services of the system (load balancers, sidecars, virtual clusters, \
services of another system) are not root causes; the topology tells you which names are real \
services.
- Once you have the root cause, name its fault type from its own metrics, not its callers'. \
Anomaly scores do not compare metrics, and CPU rises with most faults. Follow the fault-types \
runbook's order of checks.

Answer with up to five candidate services, most likely first, named as in get_incident_overview. \
For each, give the metric of the fault you suspect there: the resource at fault (cpu, mem, \
diskio, socket), or latency for network and code-level faults; unknown if you cannot tell. Also \
give the fault type of your first choice and a short summary of the evidence for it."""

STEPS = ("overview; anomalies; anomalies x3 top candidates; logs (system, top logged) if logs; "
         "traces (system) if traces; topology; runbook fault-types")
PIPELINE_VERSION = hashlib.sha256(
    (PIPELINE_PROMPT + STEPS + json.dumps(ANSWER_SCHEMA, sort_keys=True)).encode()).hexdigest()[:8]


class FixedPipeline:
    """Calls the tools in a fixed order, then asks the model once, without tools."""

    def __init__(self, layout: DataLayout | None = None, *, model: str = "claude-opus-5-5",
                 effort: str | None = "medium", timeout_s: float = 900.0,
                 claude_bin: str | None = None):
        self.layout = layout or DataLayout.default()
        self.model, self.effort, self.timeout_s = model, effort, timeout_s
        self.claude_bin = claude_bin or find_claude()
        self.monitoring = MonitoringService(self.layout)
        self.knowledge = KnowledgeBase()
        self.transcript_dir: Path | None = None
        self.name = f"pipeline-{model.removeprefix('claude-')}" + (f"-{effort}" if effort else "")
        self.params = {"backend": "claude-code", "model": model, "effort": effort,
                       "pipeline": PIPELINE_VERSION, "tools": tools_version()}

    def collect(self, case: BlindCase) -> list[dict]:
        """The pipeline's tool calls, each with its input and what the tool returned."""
        case_id = case.public_id
        steps: list[dict] = []

        def run(tool: str, method: Callable[..., dict], **kwargs: Any) -> dict:
            try:
                output, failed = call(method, **kwargs), False
            except ToolError as error:
                output, failed = str(error), True
            except Exception:  # a crash: the MCP server tells the model no more than this
                output, failed = f"Error executing tool {tool}", True
            steps.append({"tool": FULL_NAMES[tool], "input": kwargs, "output": output,
                          "is_error": failed})
            return {} if failed else json.loads(output)

        m, k = self.monitoring, self.knowledge
        overview = run("get_incident_overview", m.incident_overview, case_id=case_id)
        anomalies = run("detect_anomalies", m.detect_anomalies, case_id=case_id)
        candidates = set(overview.get("root_cause_candidates") or [])
        top = [row["service"] for row in anomalies.get("services") or []
               if row["service"] in candidates][:TOP_SERVICES]
        for service in top:
            run("detect_anomalies", m.detect_anomalies, case_id=case_id, service=service)
        telemetry = overview.get("telemetry") or {}
        if telemetry.get("logs"):
            run("search_logs", m.search_logs, case_id=case_id)
            logged = {row["service"] for row in overview.get("services") or []
                      if row.get("log_lines")}
            first = next((s for s in top if s in logged), None)
            if first:
                run("search_logs", m.search_logs, case_id=case_id, service=first)
        if telemetry.get("traces"):
            run("query_traces", m.query_traces, case_id=case_id)
        run("get_service_topology", k.service_topology, system=case.system)
        run("search_runbooks", k.search_runbooks, query="fault-types", top_k=1)
        return steps

    def rank(self, case: BlindCase) -> Prediction:
        steps = self.collect(case)
        text = render(case, steps)
        with tempfile.TemporaryDirectory(prefix="aiops-pipeline-") as tmp:
            work = Path(tmp) / "work"  # an empty working directory
            work.mkdir()
            proc = subprocess.run(self.command(), cwd=work, env=_child_env(), input=text,
                                  capture_output=True, text=True, timeout=self.timeout_s)
        if self.transcript_dir is not None:
            self.transcript_dir.mkdir(parents=True, exist_ok=True)
            (self.transcript_dir / f"{case.case_id}.jsonl").write_text(
                transcript_lines(steps) + proc.stdout)
        answer, usage = parse_tool_free(proc.stdout, stderr=proc.stderr, model=self.model,
                                        who="the pipeline")
        causes = (answer or {}).get("root_causes")
        if not causes:
            raise AgentError("the answer has no root_causes: " + str(usage["result"])[:300])
        services = [c["service"] for c in causes]
        indicators = [f"{c['service']}_{c['metric']}" for c in causes
                      if c.get("metric") != "unknown"]
        info = {"fault": answer.get("fault"), "evidence": answer.get("evidence"),
                "root_causes": causes, "tool_calls": len(steps),
                "calls": [_compact(s) for s in steps], "input_chars": len(text),
                **{key: usage[key] for key in ("duration_s", "cost_usd", "tokens", "claude_code")}}
        return Prediction(services=services, indicators=indicators, info=info)

    def command(self) -> list[str]:
        return tool_free_command(self.claude_bin, self.model, self.effort, PIPELINE_PROMPT,
                                 ANSWER_SCHEMA)


def render(case: BlindCase, steps: list[dict]) -> str:
    """What the model reads: the agent's task, then each call of the pipeline with its output."""
    lines = [task(case), "", "# The pipeline's outputs"]
    for number, step in enumerate(steps, 1):
        lines += ["", f"## {number}. {_compact(step)}",
                  "Failed:" if step["is_error"] else "Returned:", step["output"]]
    return "\n".join(lines) + "\n"


def transcript_lines(steps: list[dict]) -> str:
    """The pipeline's calls as stream-json lines, as if a model had made them."""
    lines = []
    for number, step in enumerate(steps, 1):
        use_id = f"pipeline-{number}"
        lines.append({"type": "assistant", "pipeline": True, "message": {"content": [
            {"type": "tool_use", "id": use_id, "name": step["tool"], "input": step["input"]}]}})
        lines.append({"type": "user", "pipeline": True, "message": {"content": [
            {"type": "tool_result", "tool_use_id": use_id, "content": step["output"],
             "is_error": step["is_error"]}]}})
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)


def _compact(step: dict) -> str:
    name = str(step["tool"]).rsplit("__", 1)[-1]
    args = {k: v for k, v in step["input"].items() if k != "case_id"}
    return f"{name}({', '.join(f'{k}={v}' for k, v in args.items())})"
