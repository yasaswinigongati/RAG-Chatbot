"""Steps 7-8 - the RAG pipeline: retrieve, gate on relevance, generate, ground."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from src import config
from src.data_loader import Source, load_dataset
from src.llm import BaseLLM, LLMError
from src.preprocessing import CleaningReport, clean_dataframe, dataframe_to_documents
from src.retriever import Retriever
from src.vector_store import FaissVectorStore, VectorStoreError, compute_fingerprint

logger = logging.getLogger(__name__)


@dataclass
class SourceRecord:
    doc_id: str
    source_row: int
    score: float
    text: str
    used: bool              # True if it was above the threshold and sent to the LLM


@dataclass
class ChatResponse:
    question: str
    answer: str
    found: bool                                   # answered from the dataset (not a fallback/error)
    sources: list[SourceRecord] = field(default_factory=list)
    best_score: float | None = None
    llm_called: bool = False
    error: str | None = None


@dataclass
class PipelineInfo:
    report: CleaningReport
    num_documents: int
    from_cache: bool
    fingerprint: str


class RAGChatbot:
    def __init__(self, retriever: Retriever, llm: BaseLLM | None = None) -> None:
        self.retriever = retriever
        self.llm = llm

    def ask(self, question: str, top_k: int | None = None, threshold: float | None = None,
            llm: BaseLLM | None = None) -> ChatResponse:
        question = (question or "").strip()
        if not question:
            return ChatResponse(question, "Please type a question.", found=False)

        try:
            result = self.retriever.retrieve(question, top_k=top_k, threshold=threshold)
        except Exception as exc:                  # embedding / vector-store failure
            logger.exception("Retrieval failed")
            return ChatResponse(question, "", found=False, error=f"Retrieval failed: {exc}")

        used_ids = {id(h) for h in result.relevant}
        sources = [
            SourceRecord(h.document.doc_id, h.document.source_row, h.score, h.document.text,
                         used=id(h) in used_ids)
            for h in result.hits
        ]
        base = dict(question=question, sources=sources, best_score=result.best_score)

        # Guard 1: nothing is relevant enough -> never call the LLM.
        if not result.relevant:
            return ChatResponse(answer=config.FALLBACK_MESSAGE, found=False, **base)

        active_llm = llm or self.llm
        if active_llm is None:
            return ChatResponse(answer="", found=False, error="No LLM is configured.", **base)

        # Guard 2: the LLM sees only the relevant records and is told to refuse otherwise.
        try:
            answer = active_llm.generate(question, [h.document for h in result.relevant])
        except LLMError as exc:
            return ChatResponse(answer="", found=False, llm_called=True, error=str(exc), **base)

        return ChatResponse(answer=answer, found=answer != config.FALLBACK_MESSAGE,
                            llm_called=True, **base)


def build_pipeline(source: Source, embedder, index_dir: str | Path | None = config.INDEX_DIR,
                   file_name: str | None = None, top_k: int = config.TOP_K,
                   threshold: float = config.SIMILARITY_THRESHOLD,
                   llm: BaseLLM | None = None) -> tuple[RAGChatbot, PipelineInfo]:
    """Load -> clean -> documents -> embeddings -> FAISS index (cached on disk)."""
    df = load_dataset(source, file_name=file_name)
    clean_df, report = clean_dataframe(df)
    documents = dataframe_to_documents(clean_df, report)

    fingerprint = compute_fingerprint(documents, embedder.model_name)
    cache_dir = Path(index_dir) / fingerprint[:16] if index_dir else None

    store: FaissVectorStore | None = None
    from_cache = False
    if cache_dir is not None and (cache_dir / "meta.json").is_file():
        try:
            store = FaissVectorStore.load(cache_dir, expected_fingerprint=fingerprint)
            from_cache = True
        except VectorStoreError as exc:
            logger.warning("Ignoring stale index cache: %s", exc)

    if store is None:
        embeddings = embedder.encode([d.text for d in documents])
        store = FaissVectorStore()
        store.build(documents, embeddings, embedder.model_name)
        if cache_dir is not None:
            try:
                store.save(cache_dir)
            except OSError as exc:                # e.g. read-only file system
                logger.warning("Could not save the index: %s", exc)

    retriever = Retriever(embedder, store, top_k=top_k, threshold=threshold)
    info = PipelineInfo(report=report, num_documents=len(documents),
                        from_cache=from_cache, fingerprint=fingerprint)
    return RAGChatbot(retriever, llm), info
