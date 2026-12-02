"""The method comparison: the CPU and trace-latency baselines, the fixed pipeline, joined runs
and bootstrap intervals."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from aiops.agent.claude_code import AgentError
from aiops.agent.pipeline import FixedPipeline, render
from aiops.agent.transcripts import read_steps
from aiops.data import BlindDataset
from aiops.evaluation import cli
from aiops.evaluation.baselines import AnomalyRanking, TraceLatencyRanking, self_time, self_time_ratios
from aiops.evaluation.compare import bootstrap
from aiops.evaluation.runner import PREDICTIONS_FILE, load_predictions

# --------------------------------------------------------------------------- baselines


def test_the_cpu_baseline_ranks_by_cpu_series_only(incident_layout, planted_case_id):
    case = BlindDataset.open("RE2-OB", incident_layout)[planted_case_id]
    prediction = AnomalyRanking(incident_layout, kinds=("cpu",)).rank(case)
    assert prediction.services[0] == "cartservice"
    assert prediction.indicators and all(i.endswith("_cpu") for i in prediction.indicators)
    assert set(prediction.services) == set(case.candidate_services)
    method = AnomalyRanking(incident_layout, kinds=("cpu",))
    assert method.name == "cpu" and method.params["kinds"] == ["cpu"]
    # the plain baseline's parameters are unchanged, so its earlier runs still resume
    assert AnomalyRanking(incident_layout).params == {"common_metrics_only": False}


def _spans(rows):
    """Spans in the form traces.prepare gives: (t, span, parent, service, operation, µs)."""
    frame = pd.DataFrame(rows, columns=["t", "span_id", "parent_span_id", "service", "operation",
                                        "duration_us"])
    frame["service"] = frame["service"].astype("category")
    frame["operation"] = frame["operation"].astype("category")
    return frame


def test_self_time_leaves_out_the_children():
    spans = _spans([(0, "a", None, "frontend", "GET /", 10_000),
                    (0, "b", "a", "frontend", "call cart", 6_000),
                    (0, "c", "b", "cartservice", "GetCart", 5_000),
                    (0, "d", "a", "frontend", "call ads", 7_000)])  # overlaps: at least zero
    assert self_time(spans).tolist() == [0.0, 1_000.0, 5_000.0, 7_000.0]


def test_a_delay_in_front_of_the_callee_counts_for_the_callee():
    """A network delay into cartservice shows in frontend's client span, not in cartservice's
    own span: the client span's own time counts for the service it calls."""
    rows = []
    for i in range(20):
        t, after = (-100 + i * 10), i >= 10
        rows += [(t, f"r{i}", None, "frontend", "GET /cart", 12_000 if after else 3_000),
                 (t, f"c{i}", f"r{i}", "frontend", "hipstershop.CartService/GetCart",
                  10_500 if after else 1_500),
                 (t, f"s{i}", f"c{i}", "cartservice", "GetCart", 1_000)]
    ratios = self_time_ratios(_spans(rows), ["frontend", "cartservice"])
    assert ratios.index[0] == "cartservice" and ratios["cartservice"] > 5
    assert ratios["frontend"] == pytest.approx(1.0)


def test_a_service_without_spans_of_its_own_is_measured_by_its_callers_client_spans():
    rows = []
    for i in range(20):
        t, after = (-100 + i * 10), i >= 10
        rows += [(t, f"r{i}", None, "frontend", "GET /", 3_000),
                 (t, f"c{i}", f"r{i}", "frontend", "hipstershop.CartService/GetCart",
                  9_000 if after else 1_000)]
    ratios = self_time_ratios(_spans(rows), ["frontend", "cartservice"])
    assert ratios.index[0] == "cartservice" and ratios["cartservice"] == pytest.approx(9.0)


def test_the_trace_latency_baseline_finds_the_planted_incident(incident_layout, planted_case_id):
    case = BlindDataset.open("RE2-OB", incident_layout)[planted_case_id]
    prediction = TraceLatencyRanking(incident_layout).rank(case)
    assert prediction.services[0] == "cartservice"
    assert prediction.info["p90_ratio"]["cartservice"] == pytest.approx(10.0, rel=0.05)
    assert set(case.candidate_services) <= set(prediction.services)
    no_traces = BlindDataset.open("RE3-SS", incident_layout)[0]
    with pytest.raises(ValueError, match="no traces"):
        TraceLatencyRanking(incident_layout).rank(no_traces)


# --------------------------------------------------------------------------- the fixed pipeline

FAKE_CLAUDE = r'''#!@PYTHON@
import json, os, sys
mode = os.environ.get("FAKE_MODE", "ok")
text = sys.stdin.read()
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "input": text}) + "\n")
model = sys.argv[sys.argv.index("--model") + 1]
tools = ["StructuredOutput"] + (["Read"] if mode == "tools" else [])
print(json.dumps({"type": "system", "subtype": "init", "tools": tools, "mcp_servers": [],
                  "model": model}))
answer = {"root_causes": [{"service": "cartservice", "metric": "cpu"},
                          {"service": "frontend", "metric": "latency"}],
          "fault": "cpu", "evidence": "cartservice CPU rose first [call 2]"}
print(json.dumps({"type": "assistant", "message": {"content": [
    {"type": "tool_use", "id": "u1", "name": "StructuredOutput", "input": answer}]}}))
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "total_cost_usd": 0.1, "duration_ms": 1200, "usage": {"output_tokens": 9},
                  "structured_output": answer, "result": json.dumps(answer)}))
'''


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    claude.write_text(FAKE_CLAUDE.replace("@PYTHON@", sys.executable))
    claude.chmod(0o755)
    log = tmp_path / "claude.jsonl"
    monkeypatch.setenv("AIOPS_CLAUDE_BIN", str(claude))
    monkeypatch.setenv("FAKE_LOG", str(log))
    return log


def test_the_pipeline_calls_the_tools_in_a_fixed_order(incident_layout, planted_case_id):
    case = BlindDataset.open("RE2-OB", incident_layout)[planted_case_id]
    pipeline = FixedPipeline(incident_layout, claude_bin="unused")
    steps = pipeline.collect(case)
    names = [s["tool"].rsplit("__", 1)[-1] for s in steps]
    top = [s["input"]["service"] for s in steps[2:] if s["tool"].endswith("detect_anomalies")]
    assert names == (["get_incident_overview", "detect_anomalies"] + ["detect_anomalies"] * len(top)
                     + ["search_logs", "search_logs", "query_traces", "get_service_topology",
                        "search_runbooks"])
    assert 1 <= len(top) <= 3 and top[0] == "cartservice"
    assert not any(s["is_error"] for s in steps)
    assert all(s["input"].get("case_id") in (None, case.public_id) for s in steps)
    text = render(case, steps)
    assert text.startswith(f"Find the root cause of incident {case.public_id}")
    assert case.case_id not in text  # the public id only: the full one names the dataset
    # a case without traces skips query_traces; one with logs still reads them
    other = BlindDataset.open("RE3-SS", incident_layout)[0]
    names = [s["tool"].rsplit("__", 1)[-1] for s in pipeline.collect(other)]
    assert "query_traces" not in names and "search_logs" in names


def test_a_pipeline_run_is_recorded_like_an_agent_run(incident_layout, planted_case_id, tmp_path,
                                                      fake_claude, monkeypatch, capsys):
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp_path / "runs")]
    assert cli.main(base + ["run", "pipeline", "--case", planted_case_id]) == 0
    run_dir = tmp_path / "runs" / "pipeline-opus-5-5-medium"
    record = load_predictions(run_dir).iloc[0]
    assert record["services"][:2] == ["cartservice", "frontend"] and pd.isna(record["error"])
    assert record["info"]["fault"] == "cpu" and record["info"]["cost_usd"] == 0.1
    assert record["info"]["tool_calls"] == len(record["info"]["calls"]) >= 7
    meta = json.loads((run_dir / "run.json").read_text())
    assert set(meta["params"]) == {"backend", "model", "effort", "pipeline", "tools"}
    # the model read every output, from stdin, in a session without tools
    call = json.loads(fake_claude.read_text().splitlines()[0])
    assert call["argv"][call["argv"].index("--tools") + 1] == ""
    assert "--mcp-config" not in call["argv"] and "## 1. get_incident_overview()" in call["input"]
    # the transcript reads like an agent's: the pipeline's calls, then the answer
    steps = read_steps((run_dir / "transcripts" / f"{planted_case_id}.jsonl").read_text())
    assert [s["kind"] for s in steps] == ["call"] * record["info"]["tool_calls"] + ["answer"]
    assert steps[-1]["input"]["fault"] == "cpu"
    assert "query_traces" in steps[-2 - 2]["tool"]

    # a session that had tools is refused
    monkeypatch.setenv("FAKE_MODE", "tools")
    assert cli.main(base + ["run", "pipeline", "--case", planted_case_id,
                            "--name", "with-tools"]) == 0
    assert "had tools" in load_predictions(tmp_path / "runs" / "with-tools").iloc[0]["error"]
    # agent-only options are refused; the time limit applies to the pipeline too
    capsys.readouterr()
    assert cli.main(base + ["run", "pipeline", "--without", "search_logs"]) == 1
    assert "--without applies to the agent only" in capsys.readouterr().err


def test_a_session_on_another_model_is_refused(incident_layout, planted_case_id, fake_claude):
    case = BlindDataset.open("RE2-OB", incident_layout)[planted_case_id]
    pipeline = FixedPipeline(incident_layout)
    pipeline.model = "claude-haiku-5-5"  # the fake answers as the model it is asked for
    command = pipeline.command()
    assert command[command.index("--model") + 1] == "claude-haiku-5-5"
    pipeline.command = lambda: [*command[:command.index("--model") + 1], "claude-other",
                                *command[command.index("--model") + 2:]]
    with pytest.raises(AgentError, match="ran claude-other, not claude-haiku-5-5"):
        pipeline.rank(case)


# --------------------------------------------------------------------------- compare


def _scored(top1, fault, datasets):
    n = len(top1)
    return pd.DataFrame({"case_id": [f"c{i}" for i in range(n)], "dataset": datasets,
                         "top1": top1, "top3": [True] * n, "rr": [1.0 if t else 0.5 for t in top1],
                         "fault_right": fault,
                         "joint_right": [t and f if f is not None else None
                                         for t, f in zip(top1, fault)]})


def test_bootstrap_intervals_and_paired_differences():
    datasets = ["A"] * 10 + ["B"] * 10
    a = _scored([True] * 20, [True] * 10 + [False] * 10, datasets)
    b = _scored([True] * 15 + [False] * 5, [True] * 10 + [False] * 10, datasets)
    baseline = _scored([True] * 10 + [False] * 10, [None] * 20, datasets)
    rows = bootstrap({"a": a, "b": b, "baseline": baseline}, samples=500)
    first, second, third = rows
    assert first["AC@1"] == 1.0 and (first["AC@1 lo"], first["AC@1 hi"]) == (1.0, 1.0)
    assert first["fault acc"] == 0.5 and (first["fault acc lo"], first["fault acc hi"]) == (0.5, 0.5)
    # b misses 5 of B's 10 cases: AC@1 is the mean over datasets, (1 + 0.5) / 2
    assert second["AC@1"] == 0.75 and second["AC@1 diff"] == -0.25
    assert second["AC@1 diff lo"] < -0.25 < second["AC@1 diff hi"] <= 0
    assert second["fault acc diff"] == 0 and second["fault acc diff lo"] == 0
    # a method that names no fault types has no fault acc
    assert np.isnan(third["fault acc"]) and "fault acc diff" not in third
    # the rows align by case id, whatever order a run lists them in
    shuffled = {"a": a, "b": b.iloc[::-1].reset_index(drop=True)}
    assert bootstrap(shuffled, samples=500)[1]["AC@1"] == 0.75


def test_runs_joined_with_a_plus(tmp_path):
    for name, cases in (("old", ["x", "y"]), ("new", ["y", "z"])):
        (tmp_path / name).mkdir()
        lines = [json.dumps({"case_id": c, "dataset": "RE2-OB", "services": [name], "indicators": [],
                             "seconds": 1.0, "error": None, "info": {}}) for c in cases]
        (tmp_path / name / PREDICTIONS_FILE).write_text("\n".join(lines) + "\n")
    joined = cli.load_run(tmp_path, "old+new").set_index("case_id")["services"]
    assert joined.to_dict() == {"x": ["old"], "y": ["new"], "z": ["new"]}


def test_a_selection_balanced_by_fault(incident_layout):
    from aiops.evaluation.scoring import select_cases

    every = select_cases(incident_layout, "RE2-OB")  # cpu twice, delay, mem
    one_each = select_cases(incident_layout, "RE2-OB", per_fault=1)
    assert len(every) == 4 and len(one_each) == 3 and set(one_each) < set(every)
    assert one_each == sorted(one_each)  # still in id order


def test_compare_summarizes_repeats_of_a_configuration(incident_layout, tmp_path, capsys):
    base = ["--data-dir", str(incident_layout.root), "--runs-dir", str(tmp_path)]
    for name in ("anomaly", "anomaly-r2"):
        assert cli.main(base + ["run", "anomaly", "-d", "RE2-OB", "--name", name]) == 0
    assert cli.main(base + ["run", "cpu", "-d", "RE2-OB"]) == 0
    capsys.readouterr()
    assert cli.main(base + ["compare", "anomaly,anomaly-r2", "cpu", "--ci"]) == 0
    out = capsys.readouterr().out
    assert "across repeats" in out
    line = next(l for l in out.splitlines() if l.startswith("anomaly ") and " 2 " in l)
    assert line.split()[1] == "2"  # two runs of one configuration
    assert "difference from anomaly" in out  # the bootstrap compares with the first run


def test_a_tool_that_crashes_is_a_failed_call_for_the_pipeline(incident_layout, planted_case_id):
    """As the MCP server does for the agent: the model reads that the call failed, no more."""
    case = BlindDataset.open("RE2-OB", incident_layout)[planted_case_id]
    pipeline = FixedPipeline(incident_layout, claude_bin="unused")

    def crash(**kwargs):
        raise TypeError("incompatible index")

    pipeline.monitoring.query_traces = crash
    steps = pipeline.collect(case)
    traces = next(s for s in steps if s["tool"].endswith("query_traces"))
    assert traces["is_error"] and traces["output"] == "Error executing tool query_traces"
    assert steps[-1]["tool"].endswith("search_runbooks")  # the pipeline went on
