"""``aiops-eval batch``: run a plan of several runs, unattended, across usage limits.

A plan is a TOML (or JSON) file that lists runs, each what ``aiops-eval run``
takes. The batch runs them in order. When the account hits a usage limit, the
run stops (``StopRun``); the batch reads the reset time from the message
("... resets 9:20pm (America/Los_Angeles)"), sleeps until then and continues
where it stopped. Failed cases get further passes. At the end it writes a
summary under ``<runs dir>/batches/``::

    [batch]
    retries = 1            # passes over runs that still have failed cases
    max_wait_hours = 12    # give up when the limits would make it wait longer

    [defaults]             # applied to every run
    method = "agent"
    split = "test"
    per_group = 1
    jobs = 2

    [[run]]
    name = "agent-haiku-5-5-medium-v3"
    model = "claude-haiku-5-5"
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

BATCHES_DIR = "batches"
RUN_KEYS = {"method", "name", "model", "effort", "without", "split", "per_group", "per_fault",
            "limit", "datasets", "cases", "jobs", "prompt", "agent_version", "max_tool_calls",
            "timeout", "retries", "runbook_ranking"}
BATCH_KEYS = {"retries", "max_wait_hours", "fallback_wait_minutes", "ingest"}
WAIT_MARGIN_S = 120  # after the reset time, before resuming
RESET = re.compile(r"resets\s+(\d{1,2})(?::(\d{2}))?\s*([ap]m)\s*\(([^)]+)\)", re.I)


@dataclass
class Plan:
    runs: list[dict[str, Any]]
    retries: int = 1
    max_wait_hours: float = 12.0
    fallback_wait_minutes: float = 30.0
    ingest: bool = False
    source: str = ""


def load_plan(path: Path) -> Plan:
    """Read and check a plan: unknown keys are errors, so a typo can't silently run the
    wrong configuration."""
    text = path.read_text()
    if path.suffix == ".json":
        data = json.loads(text)
    else:
        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            raise ValueError("TOML plans need Python 3.11 or later; write the plan as JSON") from None
        data = tomllib.loads(text)
    unknown = set(data) - {"batch", "defaults", "run"}
    if unknown:
        raise ValueError(f"{path}: unknown sections {sorted(unknown)}")
    settings = data.get("batch", {})
    defaults = data.get("defaults", {})
    _check(settings, BATCH_KEYS, f"{path} [batch]")
    _check(defaults, RUN_KEYS - {"name"}, f"{path} [defaults]")
    runs = []
    for i, run in enumerate(data.get("run", []), 1):
        _check(run, RUN_KEYS, f"{path} run {i}")
        run = {**defaults, **run}
        if "prompt" in run:  # a prompt file, relative to the plan
            run["prompt"] = str((path.parent / run["prompt"]).resolve())
        runs.append(run)
    if not runs:
        raise ValueError(f"{path}: no [[run]] entries")
    names = [r.get("name") for r in runs if r.get("name")]
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: two runs share a name")
    return Plan(runs=runs, source=str(path), **settings)


def _check(table: dict, allowed: set[str], where: str) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}; allowed: {sorted(allowed)}")


def run_args(run: dict[str, Any]) -> argparse.Namespace:
    """What ``aiops-eval run`` would parse for one run of a plan."""
    from aiops.agent.claude_code import DEFAULT_MODEL

    return argparse.Namespace(
        method=run.get("method", "agent"), name=run.get("name"),
        model=run.get("model", DEFAULT_MODEL), effort=run.get("effort", "medium"),
        without=run.get("without") or None, split=run.get("split", "all"),
        per_group=run.get("per_group"), per_fault=run.get("per_fault"), limit=run.get("limit"),
        dataset=run.get("datasets"), case=run.get("cases"), jobs=run.get("jobs", 1),
        prompt=run.get("prompt"), agent_version=run.get("agent_version"),
        max_tool_calls=run.get("max_tool_calls"), timeout=run.get("timeout"),
        retries=run.get("retries", 0), runbook_ranking=run.get("runbook_ranking"),
        fresh=False, by_fault=False)


def seconds_until_reset(message: str, now: datetime | None = None) -> float | None:
    """Seconds from ``now`` until the reset a usage-limit message names, plus a margin;
    None when the message names none."""
    match = RESET.search(message)
    if not match:
        return None
    hour, minute, half, zone = match.groups()
    try:
        tz = ZoneInfo(zone.strip())
    except (ZoneInfoNotFoundError, ValueError):
        return None
    hour = int(hour) % 12 + (12 if half.lower() == "pm" else 0)
    now = (now or datetime.now(timezone.utc)).astimezone(tz)
    reset = now.replace(hour=hour, minute=int(minute or 0), second=0, microsecond=0)
    if reset <= now:
        reset += timedelta(days=1)
    return (reset - now).total_seconds() + WAIT_MARGIN_S


@dataclass
class Outcome:
    """What became of one run of the batch."""
    name: str
    status: int = 0
    attempts: int = 0
    waited_s: float = 0.0
    stops: list[str] = field(default_factory=list)


Execute = Callable[[argparse.Namespace], "tuple[int, str | None]"]


def run_batch(plan: Plan, execute: Execute, *, sleep: Callable[[float], None] = time.sleep,
              now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
              failed: Callable[[argparse.Namespace], int] = lambda args: 0,
              after_run: Callable[[argparse.Namespace], None] | None = None,
              log: Callable[[str], None] = print) -> tuple[int, list[Outcome]]:
    """Run every run of the plan, waiting out usage limits; then rerun the runs that still
    have failed cases (``failed`` counts them), up to ``plan.retries`` more passes.

    Returns the batch's exit status (0, the first non-zero status of a run, or 3 when the
    limits would have made it wait longer than ``plan.max_wait_hours``) and each outcome.
    """
    outcomes = {i: Outcome(name=run.get("name") or run.get("method", "agent"))
                for i, run in enumerate(plan.runs)}
    budget = plan.max_wait_hours * 3600
    waited = 0.0
    todo = list(range(len(plan.runs)))
    for attempt in range(1 + plan.retries):
        if not todo:
            break
        if attempt:
            log(f"=== pass {attempt + 1}: {len(todo)} runs have failed cases; running them again")
        for i in todo:
            args, outcome = run_args(plan.runs[i]), outcomes[i]
            while True:
                outcome.attempts += 1
                log(f"=== {outcome.name}, attempt {outcome.attempts}, {now():%Y-%m-%d %H:%M %Z}")
                status, stop = execute(args)
                outcome.status = status
                if stop is None:
                    break
                outcome.stops.append(stop)
                wait = seconds_until_reset(stop, now())
                if wait is None:
                    wait = plan.fallback_wait_minutes * 60
                if waited + wait > budget:
                    log(f"=== stopping: the limits would make the batch wait more than "
                        f"{plan.max_wait_hours:g} hours. Run the same plan again later.")
                    return 3, list(outcomes.values())
                until = now() + timedelta(seconds=wait)
                log(f"=== usage limit ({stop[:80]}); waiting {wait / 60:.0f} min, "
                    f"until {until:%H:%M %Z}")
                sleep(wait)
                waited += wait
                outcome.waited_s += wait
            if status == 0 and after_run is not None:
                after_run(args)
        todo = [i for i in todo if outcomes[i].status == 0 and failed(run_args(plan.runs[i]))]
    status = next((o.status for o in outcomes.values() if o.status), 0)
    return status, list(outcomes.values())


def write_summary(runs_dir: Path, plan: Plan, outcomes: list[Outcome], rows: list[dict],
                  started: datetime, status: int) -> Path:
    """``<runs dir>/batches/<plan>-<start time>.json``: the plan, what became of each run
    and its scores."""
    out = runs_dir / BATCHES_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{Path(plan.source).stem or 'batch'}-{started:%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({
        "plan": plan.source, "status": status, "started": started.isoformat(timespec="seconds"),
        "ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runs": [{**o.__dict__, **row} for o, row in zip(outcomes, rows)],
    }, indent=2, default=str) + "\n")
    return path
