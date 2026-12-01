"""The Claude Code agent against a fake ``claude`` CLI: the command, isolation checks, parsing."""

import json
import subprocess
import sys

import pytest

from aiops.agent.claude_code import (BUDGET, DEFAULT_MODEL, SERVERS, TOOLS, AgentError,
                                     ClaudeCodeAgent, UsageLimit, tools_version)
from aiops.agent.prompt import FAULTS, PROMPT_VERSION, prompt_version, system_prompt
from aiops.agent.versions import REPO, checkout
from aiops.data import BlindDataset
from aiops.evaluation import cli
from aiops.evaluation.runner import load_predictions
from aiops.evaluation.scoring import FAULT_ACC, FAULT_TYPES
from aiops.knowledge.runbooks import RunbookIndex
from tests.test_mcp_servers import KNOWLEDGE_TOOLS, MONITORING_TOOLS

# A stand-in for `claude -p ... --output-format stream-json`: logs how it was started,
# then prints a session transcript. FAKE_CLAUDE_MODE picks a scenario.
FAKE = r'''#!@PYTHON@
import json, os, sys
mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
with open(os.environ["FAKE_CLAUDE_LOG"], "w") as log:
    json.dump({"argv": sys.argv[1:], "cwd_files": os.listdir("."),
               "claude_env": sorted(k for k in os.environ if k.startswith("CLAUDE"))}, log)
denied = []  # --disallowedTools takes tools out of the session
if "--disallowedTools" in sys.argv and mode != "deny-ignored":
    for arg in sys.argv[sys.argv.index("--disallowedTools") + 1:]:
        if arg.startswith("--"):
            break
        denied.append(arg)
tools = ([t for t in @TOOLS@ if t not in denied] + ["StructuredOutput"]
         + (["Read"] if mode == "extra-tool" else []))
model = sys.argv[sys.argv.index("--model") + 1]
def emit(message):
    print(json.dumps(message))
emit({"type": "system", "subtype": "init", "tools": tools, "model": model,
      "claude_code_version": "9.9.9"})
sys.stdout.flush()
if mode == "hang":  # a session that never ends
    import time
    time.sleep(60)
if mode == "limit":  # what Claude Code 2.1.332 printed when the 5-hour limit was hit
    emit({"type": "result", "subtype": "success", "is_error": True,
          "result": "You've hit your 5-hour limit · resets 4:30pm (America/Los_Angeles)"})
    sys.exit(1)
calls = [{"type": "tool_use", "id": "toolu_1", "name": "mcp__aiops-monitoring__detect_anomalies",
          "input": {"case_id": "X", "service": "cartservice"}}]
refused = {"stray-call": "Bash",
           "misnamed-call": "mcp__aiops-monitoring__search_runbooks",  # under the wrong server
           "removed-call": "mcp__aiops-knowledge__search_runbooks"}.get(mode)  # taken away
if refused:
    calls.append({"type": "tool_use", "id": "toolu_2", "name": refused, "input": {}})
    # what Claude Code answered: a denial for a built-in tool, or for a name the session lacks
    refusal = ("Permission to use Bash has been denied." if refused == "Bash" else
               f"<tool_use_error>Error: No such tool available: {refused}</tool_use_error>")
emit({"type": "assistant", "message": {"content": calls}})
if refused:
    emit({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": True, "content": refusal}]}})
if mode == "error":
    emit({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "boom"})
    sys.exit(1)
answer = {"root_causes": [{"service": "cartservice", "metric": "cpu"},
                          {"service": "frontend", "metric": "unknown"}],
          "fault": "cpu", "evidence": "cartservice cpu rose first"}
emit({"type": "assistant", "message": {"content": [
    {"type": "tool_use", "name": "StructuredOutput", "input": answer}]}})
result = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 3,
          "duration_ms": 4200, "total_cost_usd": 0.12,
          "usage": {"input_tokens": 10, "output_tokens": 20}, "result": json.dumps(answer)}
if mode != "text-answer":
    result["structured_output"] = answer
emit(result)
'''


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    path = tmp_path / "claude"
    path.write_text(FAKE.replace("@PYTHON@", sys.executable)
                    .replace("@TOOLS@", json.dumps(sorted(TOOLS))))
    path.chmod(0o755)
    log = tmp_path / "fake-claude.json"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("CLAUDECODE", "1")  # as inside a Claude Code session
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "parent-session")
    return path, log


@pytest.fixture
def case(incident_layout, planted_case_id):
    return BlindDataset.open("RE2-OB", incident_layout)[planted_case_id]


def test_the_agent_expects_exactly_the_seven_tools():
    assert SERVERS == {"aiops-monitoring": MONITORING_TOOLS, "aiops-knowledge": KNOWLEDGE_TOOLS}
    assert len(TOOLS) == 7


def test_the_answer_can_name_every_fault_type_the_evaluator_scores():
    assert set(FAULT_TYPES.values()) | {"code"} <= set(FAULTS)
    # the runbook the prompt sends the agent to exists
    assert "fault-types" in {r.id for r in RunbookIndex.load().runbooks}
    assert 'search_runbooks("fault-types"' in system_prompt(20)


def test_one_case_runs_in_an_isolated_session(incident_layout, case, fake_claude):
    path, log = fake_claude
    agent = ClaudeCodeAgent(incident_layout, claude_bin=str(path))
    prediction = agent.rank(case)
    assert prediction.services == ["cartservice", "frontend"]
    assert prediction.indicators == ["cartservice_cpu"]  # "unknown" metrics are not ranked
    info = prediction.info
    assert info["calls"] == ["detect_anomalies(service=cartservice)"] and info["tool_calls"] == 1
    assert info["fault"] == "cpu" and info["cost_usd"] == 0.12 and not info["over_budget"]
    assert info["unknown_tool_calls"] == []

    started = json.loads(log.read_text())
    argv = started["argv"]
    assert argv[argv.index("-p") + 1] == f"Find the root cause of incident {case.public_id} in Online Boutique. The alert fired at t = 0 s."
    assert case.dataset not in argv[argv.index("-p") + 1]  # the public id names no dataset
    assert argv[argv.index("--tools") + 1] == ""
    assert {"--restricted", "--strict-mcp-config", "--no-session-persistence"} <= set(argv)
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    allowed = argv[argv.index("--allowedTools") + 1:argv.index("--allowedTools") + 3]
    assert allowed == ["mcp__aiops-monitoring", "mcp__aiops-knowledge"]
    assert "--disallowedTools" not in argv
    # no ablation: the parameters are those of earlier runs, which can still resume
    assert "without" not in agent.params
    assert argv[argv.index("--model") + 1] == DEFAULT_MODEL
    assert "at most 20 tool calls" in argv[argv.index("--system-prompt") + 1]
    assert started["cwd_files"] == []  # nothing to read in the working directory
    assert started["claude_env"] == []  # no variables of the surrounding session

    servers = agent.mcp_config()["mcpServers"]
    assert servers["aiops-monitoring"]["command"] == sys.executable
    assert servers["aiops-monitoring"]["args"][-2:] == ["--data-dir", str(incident_layout.root.resolve())]
    assert "--common-metrics" in ClaudeCodeAgent(
        incident_layout, claude_bin=str(path), common_metrics_only=True
    ).mcp_config()["mcpServers"]["aiops-monitoring"]["args"]


def test_each_line_is_handed_on_as_it_arrives(incident_layout, case, fake_claude):
    lines = []
    prediction = ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0])).rank(
        case, on_line=lines.append)
    assert json.loads(lines[0])["subtype"] == "init"
    assert json.loads(lines[-1])["type"] == "result"
    assert prediction.services[0] == "cartservice"


def test_a_session_that_hangs_times_out(incident_layout, case, fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    agent = ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0]), timeout_s=1.0)
    with pytest.raises(subprocess.TimeoutExpired):
        agent.rank(case)


def test_an_answer_given_as_text_is_parsed(incident_layout, case, fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "text-answer")
    prediction = ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0])).rank(case)
    assert prediction.services[0] == "cartservice"


def test_a_call_to_a_tool_the_session_lacks_is_recorded_not_failed(incident_layout, case,
                                                                   fake_claude, monkeypatch):
    # Claude Code refused it ("No such tool available"), so it ran nothing
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "misnamed-call")
    info = ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0])).rank(case).info
    assert info["unknown_tool_calls"] == ["mcp__aiops-monitoring__search_runbooks"]
    assert info["calls"] == ["detect_anomalies(service=cartservice)"] and info["tool_calls"] == 1


def test_an_ablation_takes_tools_away(incident_layout, case, fake_claude, monkeypatch):
    path, log = fake_claude
    agent = ClaudeCodeAgent(incident_layout, claude_bin=str(path),
                            without=["search_runbooks", "get_service_topology"])
    assert agent.name == "agent-opus-5-5-medium-without-get_service_topology-search_runbooks"
    assert agent.params["without"] == ["get_service_topology", "search_runbooks"]
    assert agent.params["prompt"] == PROMPT_VERSION  # the prompt stays as it is
    # the model calls a tool that is gone: refused, and recorded
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "removed-call")
    info = agent.rank(case).info
    argv = json.loads(log.read_text())["argv"]
    denied = argv[argv.index("--disallowedTools") + 1:argv.index("--disallowedTools") + 3]
    assert denied == ["mcp__aiops-knowledge__get_service_topology",
                      "mcp__aiops-knowledge__search_runbooks"]
    assert info["unknown_tool_calls"] == ["mcp__aiops-knowledge__search_runbooks"]
    assert info["tool_calls"] == 1

    # a session that still has a tool it should not have fails
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "deny-ignored")
    with pytest.raises(AgentError, match=r"not the 5 left of the seven: extra \['mcp__aiops-know"):
        agent.rank(case)
    with pytest.raises(ValueError, match="no such tools: grep"):
        ClaudeCodeAgent(incident_layout, claude_bin=str(path), without=["grep"])


@pytest.mark.parametrize("mode, message", [
    ("extra-tool", "extra ['Read']"),
    ("stray-call", "outside the seven: ['Bash']"),  # refused, but not as an unknown tool
    ("error", "error_during_execution: boom"),
])
def test_a_broken_session_fails_the_case(incident_layout, case, fake_claude, monkeypatch,
                                         mode, message):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    with pytest.raises(AgentError, match=message.replace("[", r"\[").replace("]", r"\]")):
        ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0])).rank(case)


def test_a_usage_limit_stops_the_run(incident_layout, case, fake_claude, tmp_path, monkeypatch,
                                     capsys):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "limit")
    with pytest.raises(UsageLimit, match="hit your 5-hour limit"):
        ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0])).rank(case)
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(fake_claude[0]))
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp_path)]
    assert cli.main(base + ["run", "agent", "-d", "RE2-OB", "--jobs", "2"]) == cli.STOPPED
    assert "run stopped: You've hit your 5-hour limit" in capsys.readouterr().err
    assert not (tmp_path / "agent-opus-5-5-medium" / "predictions.jsonl").read_text()


def test_a_session_on_another_model_fails(incident_layout, fake_claude):
    agent = ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0]))
    init = {"type": "system", "subtype": "init", "tools": sorted(TOOLS), "model": "claude-haiku-5-5"}
    with pytest.raises(AgentError, match="ran claude-haiku-5-5"):
        agent.parse(json.dumps(init))


def test_the_agent_runs_through_the_evaluator(incident_layout, fake_claude, tmp_path, monkeypatch):
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(fake_claude[0]))
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp_path)]
    assert cli.main(base + ["run", "agent", "-d", "RE2-OB", "--jobs", "2"]) == 0
    run_dir = tmp_path / "agent-opus-5-5-medium"
    predictions = load_predictions(run_dir)
    assert len(predictions) == 4 and predictions["error"].isna().all()
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["params"]["prompt"] == PROMPT_VERSION and meta["params"]["model"] == DEFAULT_MODEL
    assert meta["params"]["tools"] == tools_version()
    transcripts = sorted(p.stem for p in (run_dir / "transcripts").iterdir())
    assert transcripts == sorted(predictions["case_id"])
    # the fake always answers "cpu": right on the planted cpu case, so the accuracy is scored
    scores = json.loads((run_dir / "scores.json").read_text())
    assert 0 < scores["all"]["mean"][FAULT_ACC] <= 1

    # an ablation from the command line: its own run, with the tools it lacked recorded
    assert cli.main(base + ["run", "agent", "-d", "RE2-OB", "--limit", "1",
                            "--without", "search_logs", "query_traces"]) == 0
    meta = json.loads((tmp_path / "agent-opus-5-5-medium-without-query_traces-search_logs"
                       / "run.json").read_text())
    assert meta["params"]["without"] == ["query_traces", "search_logs"]
    assert cli.main(base + ["run", "anomaly", "--without", "search_logs"]) == 1


def test_the_servers_run_under_the_shared_budget(incident_layout, fake_claude, tmp_path):
    agent = ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0]), max_tool_calls=7)
    servers = agent.mcp_config(counter=tmp_path / "calls")["mcpServers"]
    for name, module in (("aiops-monitoring", "aiops.monitoring.server"),
                         ("aiops-knowledge", "aiops.knowledge.server")):
        args = servers[name]["args"]
        assert args[:5] == [BUDGET, "--max-calls", "7", "--counter", str(tmp_path / "calls")]
        assert args[5] == module and servers[name]["command"] == sys.executable
    assert "Use at most 7 tool calls" in agent.system  # the prompt states the budget too


def test_another_prompt(incident_layout, case, fake_claude):
    path, log = fake_claude
    template = "Investigate the incident. Use at most {max_tool_calls} tool calls."
    agent = ClaudeCodeAgent(incident_layout, claude_bin=str(path), prompt_template=template,
                            max_tool_calls=5)
    agent.rank(case)
    argv = json.loads(log.read_text())["argv"]
    assert argv[argv.index("--system-prompt") + 1] == "Investigate the incident. Use at most 5 tool calls."
    assert agent.params["prompt"] == prompt_version(template) != PROMPT_VERSION


@pytest.mark.skipif(not (REPO / ".git").exists(), reason="not a git checkout")
def test_an_older_agent_version(incident_layout, fake_claude, tmp_path):
    try:
        code = checkout("985ffd5", tmp_path / "versions")  # v3: the dataset-naming case ids
    except ValueError as error:
        pytest.skip(str(error))  # a shallow clone
    agent = ClaudeCodeAgent(incident_layout, claude_bin=str(fake_claude[0]), code=code)
    assert agent.params["prompt"] == "46ff6d35" and agent.params["tools"] == "42e13b2e"
    assert agent.params["tools"] != tools_version()
    assert agent.mcp_config()["mcpServers"]["aiops-knowledge"]["env"]["PYTHONPATH"] == str(code.src)
    assert checkout("985ffd5", tmp_path / "versions").src == code.src  # exported once
    with pytest.raises(ValueError, match="no commit"):
        checkout("no-such-ref", tmp_path / "versions")


def test_one_case_retries_and_timeouts_from_the_command_line(incident_layout, fake_claude,
                                                             planted_case_id, tmp_path,
                                                             monkeypatch, capsys):
    from aiops.data.dataset import public_case_id
    from aiops.evaluation.scoring import assign_splits
    from aiops.data.ground_truth import load_labels

    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(fake_claude[0]))
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp_path)]
    public = public_case_id(planted_case_id)
    assert cli.main(base + ["run", "agent", "--case", public, "--name", "one"]) == 0
    assert list(load_predictions(tmp_path / "one")["case_id"]) == [planted_case_id]

    split = assign_splits(load_labels(incident_layout.labels, "RE2-OB"))[planted_case_id]
    other = "test" if split == "dev" else "dev"
    assert cli.main(base + ["run", "agent", "--case", public, "--split", other]) == 1
    assert f"is in the {split} split, not {other}" in capsys.readouterr().err
    assert cli.main(base + ["run", "agent", "--case", public, "-d", "RE2-OB"]) == 1
    assert cli.main(base + ["run", "anomaly", "--prompt", "x.txt"]) == 1
    assert "applies to the agent only" in capsys.readouterr().err

    monkeypatch.setenv("FAKE_CLAUDE_MODE", "error")  # every session fails: tried 1 + 2 times
    assert cli.main(base + ["run", "agent", "--case", public, "--name", "flaky",
                            "--retries", "2"]) == 0
    lines = (tmp_path / "flaky" / "predictions.jsonl").read_text().splitlines()
    assert len(lines) == 3 and all(json.loads(l)["error"] for l in lines)

    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    assert cli.main(base + ["run", "agent", "--case", public, "--name", "slow",
                            "--timeout", "1"]) == 0
    assert "TimeoutExpired" in load_predictions(tmp_path / "slow")["error"][0]
