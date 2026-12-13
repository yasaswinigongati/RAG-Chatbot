"""Step 6 - top-k semantic retrieval with a similarity threshold."""

from __future__ import annotations

from dataclasses import dataclass, field

from src import config
from src.preprocessing import Document
from src.vector_store import FaissVectorStore


@dataclass
class RetrievedDocument:
    document: Document
    score: float            # cosine similarity, higher is more similar


@dataclass
class RetrievalResult:
    query: str
    top_k: int
    threshold: float
    hits: list[RetrievedDocument] = field(default_factory=list)       # every top-k hit
    relevant: list[RetrievedDocument] = field(default_factory=list)   # hits >= threshold

    @property
    def best_score(self) -> float | None:
        return self.hits[0].score if self.hits else None


class Retriever:
    def __init__(self, embedder, store: FaissVectorStore,
                 top_k: int = config.TOP_K, threshold: float = config.SIMILARITY_THRESHOLD) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.threshold = threshold

    def retrieve(self, query: str, top_k: int | None = None,
                 threshold: float | None = None) -> RetrievalResult:
        query = (query or "").strip()
        k = top_k if top_k is not None else self.top_k
        cutoff = threshold if threshold is not None else self.threshold
        result = RetrievalResult(query=query, top_k=k, threshold=cutoff)
        if not query:
            return result

        pairs = self.store.search(self.embedder.encode_query(query), k)
        result.hits = [RetrievedDocument(doc, score) for doc, score in pairs]
        result.relevant = [hit for hit in result.hits if hit.score >= cutoff]
        return result
