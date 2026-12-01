"""What the RCA agent is told, and the shape of its answer.

The prompt states the task and the rules of the investigation; the how-to lives
in the tools themselves (the servers' instructions, the tool descriptions and
the triage-workflow runbook). Any change here changes :data:`PROMPT_VERSION`,
which is part of the agent's parameters, so a changed prompt cannot silently
resume an older run.
"""

from __future__ import annotations

import hashlib
import json

from aiops.data.dataset import BlindCase

INDICATORS = ["cpu", "mem", "diskio", "socket", "latency", "unknown"]
FAULTS = ["cpu", "memory", "disk", "delay", "loss", "socket", "code", "unknown"]

SYSTEM_PROMPT = """\
You are an on-call site reliability engineer. You investigate one incident of a microservice \
system and name its root-cause service: the service into which a single fault was injected at \
about the time of the alert. The incident's telemetry is available only through the Monitoring \
tools; the system's architecture and runbooks through the Knowledge tools.

How to work:
- Start with get_incident_overview. If unsure how to proceed, read \
search_runbooks("triage-workflow").
- Find what changed (detect_anomalies), then tell the faulty service from its victims. Symptoms \
travel from a faulty service to the services that call it, so compare onsets, follow the call \
graph (get_service_topology), and check traces and logs where the case has them.
- A high anomaly score alone is not proof. A series whose baseline was flat (flat_baseline: true), \
such as an error count that was zero before the alert, scores very high on its first change.
- Names that are not services of the system (load balancers, sidecars, virtual clusters, \
services of another system) are not root causes; get_service_topology tells you which names are \
real services.
- Once you have the root cause, name its fault type from its own metrics, not its callers': \
detect_anomalies(service=<root cause>) gives every one of its series with its change against \
the baseline. Anomaly scores do not compare metrics, and CPU rises with most faults. Before \
answering, read search_runbooks("fault-types", top_k=1) and follow its order of checks.
- Use at most {max_tool_calls} tool calls. Work on your own: nobody will answer questions.

Answer with up to five candidate services, most likely first, named as in get_incident_overview. \
For each, give the metric of the fault you suspect there: the resource at fault (cpu, mem, \
diskio, socket), or latency for network and code-level faults; unknown if you cannot tell. Also \
give the fault type of your first choice and a short summary of the evidence for it."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "root_causes": {
            "type": "array",
            "minItems": 1,
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "metric": {"type": "string", "enum": INDICATORS},
                },
                "required": ["service", "metric"],
                "additionalProperties": False,
            },
        },
        "fault": {"type": "string", "enum": FAULTS},
        "evidence": {"type": "string"},
    },
    "required": ["root_causes", "fault", "evidence"],
    "additionalProperties": False,
}


TASK = "Find the root cause of incident {case_id} in {system}. The alert fired at t = 0 s."


def prompt_version(template: str = SYSTEM_PROMPT, task_template: str = TASK,
                   schema: dict = ANSWER_SCHEMA) -> str:
    """A hash of everything the model is told: system prompt, task and answer schema."""
    return hashlib.sha256(
        (template + task_template + json.dumps(schema, sort_keys=True)).encode()).hexdigest()[:8]


PROMPT_VERSION = prompt_version()


def system_prompt(max_tool_calls: int, template: str = SYSTEM_PROMPT) -> str:
    """The system prompt, from the built-in template or another one (``--prompt FILE``);
    ``{max_tool_calls}`` in it is replaced by the budget."""
    return template.replace("{max_tool_calls}", str(max_tool_calls))


def task(case: BlindCase) -> str:
    # the public id: the full one names the dataset, and RE3 holds only code-level faults
    return TASK.format(case_id=case.public_id, system=case.system)
