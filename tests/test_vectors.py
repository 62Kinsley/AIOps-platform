"""Runbook search by embeddings in ChromaDB (vector) and fused with BM25 (hybrid)."""

import hashlib
import json
import math
import re

import pytest

pytest.importorskip("chromadb")

from aiops.agent.claude_code import ClaudeCodeAgent
from aiops.knowledge.runbooks import RunbookIndex
from aiops.knowledge.server import create_server
from aiops.knowledge.service import KnowledgeBase
from aiops.knowledge.vectors import RRF_K, VectorRanking, chunks


def fake_embed(texts):
    """Bag of words hashed into 64 dimensions, normalised: similar words, similar vectors."""
    vectors = []
    for text in texts:
        v = [0.0] * 64
        for word in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / norm for x in v])
    return vectors


@pytest.fixture(scope="module")
def index():
    return RunbookIndex.load()


def test_runbooks_are_cut_into_their_sections(index):
    runbook = index.get("packet-loss")
    parts = chunks(runbook)
    assert parts[0].section == "summary" and runbook.summary in parts[0].text
    assert [p.section for p in parts[1:]] == ["Symptoms", "Confirm", "Distinguish from",
                                              "Typical causes", "Remediation"]
    assert all(p.text.startswith(runbook.title) for p in parts)
    every = [c.id for r in index.runbooks for c in chunks(r)]
    assert len(every) == len(set(every)) and len(every) >= 4 * len(index.runbooks)


def test_vector_ranking_finds_the_closest_section(index):
    ranking = VectorRanking(index, "vector", embed=fake_embed)
    hits = ranking.search(index.get("packet-loss").summary, top_k=3)
    assert hits[0][0].id == "packet-loss" and hits[0][2] == "summary"
    assert 0 < hits[0][1] <= 1 and hits[0][1] >= hits[1][1] >= hits[2][1]
    # a runbook id still comes first, whatever its similarity
    assert ranking.search("fault-types", top_k=1)[0][0].id == "fault-types"


def test_hybrid_ranking_fuses_bm25_and_vectors_by_reciprocal_rank(index):
    query = "open sockets pile up"
    hybrid = VectorRanking(index, "hybrid", embed=fake_embed)
    vector = VectorRanking(index, "vector", embed=fake_embed)
    by_vector = [r.id for r, _, _ in vector.search(query, top_k=len(index.runbooks))]
    by_bm25 = [r.id for r, _ in index.search(query, top_k=len(index.runbooks))]
    expected = {r: sum(1 / (RRF_K + order.index(r) + 1) for order in (by_bm25, by_vector)
                       if r in order) for r in by_vector}
    hits = hybrid.search(query, top_k=len(index.runbooks))
    assert {r.id: s for r, s, _ in hits} == pytest.approx(expected)
    assert [r.id for r, _, _ in hits] == sorted(expected, key=lambda r: (-expected[r], r))


def test_the_knowledge_server_ranks_as_asked(index):
    bm25 = KnowledgeBase().search_runbooks("socket exhaustion", top_k=2)
    assert "ranking" not in bm25 and set(bm25["results"][0]) == {
        "id", "title", "applies_to", "score", "summary", "body"}  # as every earlier version
    hybrid = KnowledgeBase(ranking="hybrid", embed=fake_embed)
    found = hybrid.search_runbooks("socket exhaustion", top_k=2)
    assert found["ranking"] == "hybrid" and found["results"][0]["id"] == "socket-exhaustion"
    assert found["results"][0]["best_section"] and found["results"][0]["body"]
    assert len(found["other_runbooks"]) == len(index.runbooks) - 2
    with pytest.raises(ValueError):
        KnowledgeBase(ranking="semantic")


def test_the_tool_description_names_the_ranking():
    async def description(knowledge):
        tools = await create_server(knowledge).list_tools()
        return next(t.description for t in tools if t.name == "search_runbooks")

    import asyncio

    assert "(BM25 ranking)" in asyncio.run(description(KnowledgeBase()))
    hybrid = asyncio.run(description(KnowledgeBase(ranking="hybrid", embed=fake_embed)))
    assert "BM25 and embeddings" in hybrid and "(BM25 ranking)" not in hybrid


def test_the_agent_asks_its_knowledge_server_for_the_ranking(tmp_path):
    plain = ClaudeCodeAgent(claude_bin="claude")
    assert "runbook_ranking" not in plain.params  # earlier runs still resume
    knowledge = plain.mcp_config()["mcpServers"]["aiops-knowledge"]["args"]
    assert "--ranking" not in knowledge
    agent = ClaudeCodeAgent(claude_bin="claude", runbook_ranking="hybrid")
    assert agent.params["runbook_ranking"] == "hybrid" and agent.name.endswith("-medium-hybrid")
    args = agent.mcp_config(counter=tmp_path / "c")["mcpServers"]["aiops-knowledge"]["args"]
    assert args[-3:] == ["aiops.knowledge.server", "--ranking", "hybrid"]
    json.dumps(agent.params)
    with pytest.raises(ValueError):
        ClaudeCodeAgent(claude_bin="claude", runbook_ranking="dense")


def test_replaying_a_runs_searches_with_each_ranking(incident_layout, planted_case_id, tmp_path):
    """The offline check of the search: the agent's own queries, ranked again, against the
    runbook of the case's fault type (cpu for the planted case); lookups by id are left out."""
    from aiops.evaluation.retrieval import is_lookup, replay, run_queries, summarize_replay

    run_dir = tmp_path / "agent-x"
    (run_dir / "transcripts").mkdir(parents=True)
    (run_dir / "predictions.jsonl").write_text(json.dumps({
        "case_id": planted_case_id, "dataset": "RE2-OB", "services": ["cartservice"],
        "indicators": [], "seconds": 1.0, "error": None, "info": {}}) + "\n")
    lines = []
    for n, query in enumerate(["fault-types", "cpu saturation hog stress, throttled"]):
        lines.append({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": f"u{n}", "name": "mcp__aiops-knowledge__search_runbooks",
             "input": {"query": query}}]}})
        lines.append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"u{n}", "content": "{}"}]}})
    (run_dir / "transcripts" / f"{planted_case_id}.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines))

    queries = run_queries(run_dir)
    assert queries["query"].tolist() == ["fault-types", "cpu saturation hog stress, throttled"]
    assert is_lookup(queries["query"]).tolist() == [True, False]
    replayed = replay(queries, incident_layout, embed=fake_embed)
    assert set(replayed["ranking"]) == {"bm25", "vector", "hybrid"} and len(replayed) == 3
    assert set(replayed["expected"]) == {"cpu-saturation"}
    summary = summarize_replay(replayed).set_index("ranking")
    assert summary.loc["bm25", "hit@1"] == 1.0 and summary.loc["bm25", "queries"] == 1
