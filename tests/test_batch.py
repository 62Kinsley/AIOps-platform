"""aiops-eval batch: plans, waiting out usage limits, retries, and the command line."""

import json
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from aiops.agent.claude_code import TOOLS
from aiops.evaluation import cli
from aiops.evaluation.batch import Plan, load_plan, run_batch, seconds_until_reset
from tests.test_agent import FAKE

LA = ZoneInfo("America/Los_Angeles")
LIMIT = "You've hit your 5-hour limit · resets 9:20pm (America/Los_Angeles)"


def test_the_reset_time_is_read_from_the_limit_message():
    at_six = datetime(2026, 11, 30, 18, 3, tzinfo=LA)
    assert seconds_until_reset(LIMIT, at_six) == (3 * 60 + 17) * 60 + 120  # 21:20, plus 2 min
    at_ten = datetime(2026, 11, 30, 22, 0, tzinfo=LA)  # past 21:20: tomorrow's
    assert seconds_until_reset(LIMIT, at_ten) == (23 * 60 + 20) * 60 + 120
    utc = datetime(2026, 12, 1, 2, 3, tzinfo=timezone.utc)  # the same moment as at_six
    assert seconds_until_reset(LIMIT, utc) == seconds_until_reset(LIMIT, at_six)
    assert seconds_until_reset("resets 12am (UTC)", datetime(2026, 1, 1, 23, 0,
                                                             tzinfo=timezone.utc)) == 3600 + 120
    for message in ("rate limit", "resets 9:20pm", "resets 9:20pm (Mars/Olympus)"):
        assert seconds_until_reset(message) is None


def test_a_plan_is_checked_before_anything_runs(tmp_path):
    good = tmp_path / "plan.toml"
    good.write_text('[batch]\nretries = 2\n[defaults]\nsplit = "test"\njobs = 2\n'
                    '[[run]]\nmethod = "anomaly"\n'
                    '[[run]]\nname = "b"\nmodel = "claude-haiku-5-5"\nsplit = "dev"\n')
    plan = load_plan(good)
    assert plan.retries == 2 and len(plan.runs) == 2
    assert plan.runs[0] == {"split": "test", "jobs": 2, "method": "anomaly"}
    assert plan.runs[1]["split"] == "dev" and plan.runs[1]["jobs"] == 2  # a run overrides defaults
    (tmp_path / "plan.json").write_text(json.dumps({"run": [{"method": "anomaly"}]}))
    assert load_plan(tmp_path / "plan.json").runs == [{"method": "anomaly"}]

    for body, message in [
        ('[[run]]\nmethod = "anomaly"\nmodle = "x"\n', "unknown keys"),  # a typo
        ('[defaults]\nname = "x"\n[[run]]\nmethod = "anomaly"\n', "unknown keys"),
        ('[batch]\nretry = 1\n[[run]]\nmethod = "anomaly"\n', "unknown keys"),
        ('[runs]\nx = 1\n', "unknown sections"),
        ('[batch]\nretries = 1\n', "no \\[\\[run\\]\\]"),
        ('[[run]]\nname = "a"\n[[run]]\nname = "a"\n', "share a name"),
    ]:
        bad = tmp_path / "bad.toml"
        bad.write_text(body)
        with pytest.raises(ValueError, match=message):
            load_plan(bad)


class Clock:
    def __init__(self):
        self.t = datetime(2026, 11, 30, 18, 3, tzinfo=LA)
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.t = self.t + timedelta(seconds=seconds)


def test_a_batch_waits_out_a_usage_limit_and_retries_failed_cases():
    plan = Plan(runs=[{"method": "anomaly", "name": "a"}, {"method": "anomaly", "name": "b"}])
    answers = {"a": [(3, LIMIT), (0, None)], "b": [(0, None), (0, None)]}
    calls, ingested, errors = [], [], {"a": [0], "b": [2, 0]}
    clock = Clock()

    def execute(args):
        calls.append(args.name)
        return answers[args.name].pop(0)

    status, outcomes = run_batch(plan, execute, sleep=clock.sleep, now=clock.now,
                                 failed=lambda args: errors[args.name].pop(0),
                                 after_run=lambda args: ingested.append(args.name),
                                 log=lambda line: None)
    assert status == 0
    assert calls == ["a", "a", "b", "b"]  # a resumes after the reset; b runs again for its errors
    assert clock.slept == [(3 * 60 + 17) * 60 + 120]
    a, b = outcomes
    assert a.attempts == 2 and a.stops == [LIMIT] and a.waited_s == clock.slept[0]
    assert b.attempts == 2 and b.waited_s == 0
    assert ingested == ["a", "b", "b"]


def test_a_batch_gives_up_rather_than_wait_too_long():
    plan = Plan(runs=[{"method": "anomaly"}], max_wait_hours=1)
    clock = Clock()
    status, outcomes = run_batch(plan, lambda args: (3, LIMIT), sleep=clock.sleep, now=clock.now,
                                 log=lambda line: None)
    assert status == 3 and clock.slept == [] and outcomes[0].attempts == 1
    # a message without a reset time waits the fallback, then tries again
    plan = Plan(runs=[{"method": "anomaly"}], fallback_wait_minutes=10)
    answers = [(3, "rate limit"), (0, None)]
    status, _ = run_batch(plan, lambda args: answers.pop(0), sleep=clock.sleep, now=clock.now,
                          log=lambda line: None)
    assert status == 0 and clock.slept == [600]


def test_a_batch_from_the_command_line(incident_layout, tmp_path, capsys, monkeypatch):
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp_path / "runs")]
    plan = tmp_path / "plan.toml"
    plan.write_text('[[run]]\nmethod = "anomaly"\ndatasets = ["RE2-OB"]\n'
                    '[[run]]\nmethod = "anomaly-common"\nname = "common-dev"\nsplit = "dev"\n')
    assert cli.main(base + ["batch", str(plan), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nothing was run" in out and not (tmp_path / "runs" / "anomaly").exists()

    assert cli.main(base + ["batch", str(plan)]) == 0
    out = capsys.readouterr().out
    assert "batch summary ->" in out
    summary = json.loads(next((tmp_path / "runs" / "batches").glob("plan-*.json")).read_text())
    assert summary["status"] == 0
    assert [(r["name"], r["selected"], r["done"]) for r in summary["runs"]] == [
        ("anomaly", 4, 4), ("common-dev", 5, 5)]  # dev: 3 RE2-OB cases and 2 RE3-SS cases

    # the agent on the fake claude CLI, which always hits the limit: the batch stops at once
    claude = tmp_path / "claude"
    claude.write_text(FAKE.replace("@PYTHON@", sys.executable)
                      .replace("@TOOLS@", json.dumps(sorted(TOOLS))))
    claude.chmod(0o755)
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(claude))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "fake.json"))
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "limit")
    limited = tmp_path / "limited.toml"
    limited.write_text('[batch]\nmax_wait_hours = 0\n[[run]]\nmethod = "agent"\n'
                       'datasets = ["RE2-OB"]\nlimit = 1\n')
    assert cli.main(base + ["batch", str(limited)]) == cli.STOPPED
    assert "would make the batch wait more than 0 hours" in capsys.readouterr().out
