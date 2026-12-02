"""Vector search over the runbooks, with ChromaDB: the ``vector`` and ``hybrid`` rankings of
``search_runbooks``.

Each runbook is cut into chunks: its header (title, summary and keywords) and each ``##``
section, prefixed with the runbook's title. The embedding model is ChromaDB's default,
all-MiniLM-L6-v2, run locally with ONNX: no API key, and no network once the model is
downloaded (to ``~/.cache/chroma``, checked against its SHA-256). It reads at most 256
tokens, which is why runbooks are cut into sections. The chunks live in an in-memory Chroma
collection that each server process builds on its first search (about 50 chunks, a second
or two), so that concurrent agent sessions share no database. A runbook scores as its best
chunk: the cosine similarity of query and chunk.

``hybrid`` fuses the BM25 ranking (:mod:`aiops.knowledge.runbooks`) with the vector ranking
by reciprocal rank fusion, score = sum over the rankings of 1 / (60 + rank): keywords find
exact terms (``socket``, ``f3``), embeddings find paraphrases ("connections pile up"). In
every ranking a query that is exactly a runbook id returns that runbook first.

Chroma's anonymous telemetry is switched off.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from aiops.knowledge.runbooks import Runbook, RunbookIndex

RANKINGS = ("bm25", "vector", "hybrid")
RRF_K = 60
MODEL = "all-MiniLM-L6-v2"

Embed = Callable[[Sequence[str]], list[list[float]]]


@dataclass(frozen=True)
class Chunk:
    id: str  # <runbook id>#<n>
    runbook: str
    section: str  # the section heading, or "summary" for the header
    text: str


def chunks(runbook: Runbook) -> list[Chunk]:
    """The runbook's header, then each of its ``##`` sections, each with the title in front."""
    out = [Chunk(f"{runbook.id}#0", runbook.id, "summary",
                 f"{runbook.title}. {runbook.summary} Keywords: {', '.join(runbook.keywords)}.")]
    parts = re.split(r"^## +(.+)$", runbook.body, flags=re.MULTILINE)
    intro = parts[0].strip()
    if intro:
        out.append(Chunk(f"{runbook.id}#{len(out)}", runbook.id, "introduction",
                         f"{runbook.title}: {intro}"))
    for heading, text in zip(parts[1::2], parts[2::2]):
        out.append(Chunk(f"{runbook.id}#{len(out)}", runbook.id, heading.strip(),
                         f"{runbook.title}, {heading.strip()}: {text.strip()}"))
    return out


def default_embed() -> Embed:
    """ChromaDB's default embedding function (all-MiniLM-L6-v2, ONNX, local)."""
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    function = DefaultEmbeddingFunction()
    return lambda texts: [list(map(float, v)) for v in function(list(texts))]


class VectorRanking:
    """Ranks runbooks by vector similarity (``vector``) or by RRF of BM25 and vectors
    (``hybrid``). ``embed`` maps texts to vectors (default: :func:`default_embed`)."""

    def __init__(self, index: RunbookIndex, ranking: str = "hybrid", embed: Embed | None = None):
        if ranking not in ("vector", "hybrid"):
            raise ValueError(f"ranking must be vector or hybrid, not {ranking!r}")
        self.index, self.ranking = index, ranking
        self._embed = embed
        self.chunks = [c for r in index.runbooks for c in chunks(r)]
        self._collection = None
        self._lock = threading.Lock()

    def _built(self):
        with self._lock:
            if self._collection is None:
                import chromadb
                from chromadb.config import Settings

                # the collection is named after the chunks and the embedding: Chroma's
                # in-memory client is one per process, shared by every ranking in it
                model = MODEL if self._embed is None else f"custom-{id(self._embed)}"
                if self._embed is None:
                    self._embed = default_embed()
                digest = hashlib.sha256("\0".join(
                    [model] + [c.id + c.text for c in self.chunks]).encode()).hexdigest()[:12]
                client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
                collection = client.get_or_create_collection(
                    f"runbooks-{digest}", configuration={"hnsw": {"space": "cosine"}},
                    embedding_function=None)
                if collection.count() != len(self.chunks):
                    collection.upsert(ids=[c.id for c in self.chunks],
                                      embeddings=self._embed([c.text for c in self.chunks]),
                                      documents=[c.text for c in self.chunks],
                                      metadatas=[{"runbook": c.runbook, "section": c.section}
                                                 for c in self.chunks])
                self._collection = collection
            return self._collection

    def similarities(self, query: str) -> dict[str, tuple[float, str]]:
        """Per runbook: the cosine similarity of its best chunk, and that chunk's section."""
        collection = self._built()
        found = collection.query(query_embeddings=self._embed([query]),
                                 n_results=len(self.chunks), include=["metadatas", "distances"])
        best: dict[str, tuple[float, str]] = {}
        for meta, distance in zip(found["metadatas"][0], found["distances"][0]):
            similarity = 1.0 - float(distance)
            if meta["runbook"] not in best or similarity > best[meta["runbook"]][0]:
                best[meta["runbook"]] = (similarity, meta["section"])
        return best

    def search(self, query: str, top_k: int = 3) -> list[tuple[Runbook, float, str]]:
        """Runbooks best first, each with its score (cosine similarity, or the RRF score) and
        the section that matched best."""
        best = self.similarities(query)
        by_vector = sorted(best, key=lambda r: (-best[r][0], r))
        if self.ranking == "vector":
            scores = {r: best[r][0] for r in by_vector}
        else:
            by_bm25 = [r.id for r, _ in self.index.search(query, top_k=len(self.index.runbooks))]
            scores = {r: 0.0 for r in by_vector}
            for ranking in (by_bm25, by_vector):
                for rank, runbook in enumerate(ranking, 1):
                    scores[runbook] += 1.0 / (RRF_K + rank)
        exact = query.strip().lower()
        order = sorted(scores, key=lambda r: (r != exact, -scores[r], r))
        return [(self.index.get(r), scores[r], best[r][1]) for r in order[:top_k]]
