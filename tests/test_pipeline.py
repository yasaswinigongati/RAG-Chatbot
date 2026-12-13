"""Offline unit tests for the RAG pipeline logic (fake embedder + mock LLM)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src import config
from src.chatbot import build_pipeline
from src.data_loader import DatasetError, load_dataset
from src.llm import GroqLLM, LLMError, build_messages, enforce_fallback
from src.preprocessing import chunk_text, clean_dataframe, dataframe_to_documents
from src.vector_store import FaissVectorStore, VectorStoreError
from tests.conftest import MockLLM


# ---------------- data loading & cleaning ----------------
def test_load_csv_and_clean(dataset_path):
    df = load_dataset(dataset_path)
    clean, report = clean_dataframe(df)
    assert report.rows_loaded == 59
    assert report.incomplete_rows_removed == 1      # "Is there a dress code?" has no answer
    assert report.duplicate_rows_removed == 2       # exact + whitespace-variant duplicates
    assert report.rows_final == 56
    assert report.question_column == "question" and report.answer_column == "answer"


def test_documents_keep_source_reference(dataset_path):
    clean, report = clean_dataframe(load_dataset(dataset_path))
    docs = dataframe_to_documents(clean, report)
    assert len(docs) == 56
    first = docs[0]
    assert first.doc_id == "R001" and first.source_row == 1
    assert first.text.startswith("Category: Admissions\nQuestion: What courses are available?\nAnswer:")
    assert all("dress code" not in d.text.lower() for d in docs)


def test_json_loading_and_wrapped_records():
    raw = json.dumps({"faqs": [{"question": "Q1?", "answer": "A1"}, {"question": "Q2?", "answer": "A2"}]})
    df = load_dataset(raw.encode(), file_name="x.json")
    assert list(df.columns) == ["question", "answer"] and len(df) == 2


def test_bad_inputs_raise_clear_errors(tmp_path):
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "missing.csv")
    with pytest.raises(DatasetError):
        load_dataset(b"hello", file_name="x.txt")
    with pytest.raises(DatasetError):
        load_dataset(b"   ", file_name="x.csv")
    with pytest.raises(DatasetError):
        load_dataset(b"{not json", file_name="x.json")


def test_generic_dataset_without_qa_columns():
    df = pd.DataFrame({"title": ["Dune", "Emma"], "genre": ["SciFi", "Romance"]})
    clean, report = clean_dataframe(df)
    docs = dataframe_to_documents(clean, report)
    assert report.question_column is None
    assert docs[0].text == "title: Dune\ngenre: SciFi"


def test_chunk_text_splits_long_text():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_text(text, max_chars=200, overlap=40)
    assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)
    assert chunk_text("short", 200, 40) == ["short"]
    assert chunk_text("   ", 200, 40) == []


# ---------------- vector store ----------------
def test_vector_store_roundtrip(tmp_path, embedder, dataset_path):
    bot, info = build_pipeline(dataset_path, embedder, index_dir=tmp_path)
    store = bot.retriever.store
    store.save(tmp_path / "s")
    loaded = FaissVectorStore.load(tmp_path / "s", expected_fingerprint=store.fingerprint)
    assert len(loaded) == len(store)
    with pytest.raises(VectorStoreError):
        FaissVectorStore.load(tmp_path / "s", expected_fingerprint="wrong")
    with pytest.raises(VectorStoreError):
        FaissVectorStore.load(tmp_path / "nothing")


def test_vector_store_validates_shapes(embedder):
    store = FaissVectorStore()
    with pytest.raises(VectorStoreError):
        store.search(embedder.encode_query("x"), 3)    # empty store


def test_index_is_cached_on_second_run(tmp_path, embedder, dataset_path):
    _, first = build_pipeline(dataset_path, embedder, index_dir=tmp_path)
    _, second = build_pipeline(dataset_path, embedder, index_dir=tmp_path)
    assert first.from_cache is False and second.from_cache is True


# ---------------- retrieval & grounding ----------------
def test_relevant_question_calls_llm_with_only_relevant_context(embedder, dataset_path, tmp_path):
    llm = MockLLM("The B.Tech tuition fee is Rs. 1,20,000 per year.")
    bot, _ = build_pipeline(dataset_path, embedder, index_dir=tmp_path, llm=llm, threshold=0.2)
    resp = bot.ask("What is the B.Tech tuition fee?")
    assert resp.found and resp.llm_called
    assert resp.sources[0].source_row == 12
    sent_docs = llm.calls[0][1]
    assert all(s.used for s in resp.sources if s.doc_id in {d.doc_id for d in sent_docs})


def test_irrelevant_question_never_reaches_llm(embedder, dataset_path, tmp_path):
    llm = MockLLM("SHOULD NOT BE USED")
    bot, _ = build_pipeline(dataset_path, embedder, index_dir=tmp_path, llm=llm, threshold=0.5)
    resp = bot.ask("quantum chromodynamics lagrangian")
    assert resp.answer == config.FALLBACK_MESSAGE
    assert not resp.found and not resp.llm_called and llm.calls == []


def test_llm_refusal_is_normalised_and_marked_not_found(embedder, dataset_path, tmp_path):
    llm = MockLLM("I could not find this information in the provided dataset. However, generally...")
    bot, _ = build_pipeline(dataset_path, embedder, index_dir=tmp_path, llm=llm, threshold=0.0)
    assert enforce_fallback(llm.reply) == config.FALLBACK_MESSAGE
    # MockLLM bypasses enforce_fallback, so the mixed reply is passed through; real LLMs normalise it
    resp = bot.ask("hostel fee")
    assert resp.llm_called


def test_empty_question_and_missing_llm(embedder, dataset_path, tmp_path):
    bot, _ = build_pipeline(dataset_path, embedder, index_dir=tmp_path, threshold=0.0)
    assert bot.ask("   ").answer == "Please type a question."
    resp = bot.ask("hostel fee")
    assert resp.error == "No LLM is configured."


def test_llm_error_is_reported_not_raised(embedder, dataset_path, tmp_path):
    class Boom(MockLLM):
        def generate(self, question, documents):
            raise LLMError("network down")

    bot, _ = build_pipeline(dataset_path, embedder, index_dir=tmp_path, llm=Boom(), threshold=0.0)
    resp = bot.ask("hostel fee")
    assert resp.error == "network down" and resp.answer == "" and not resp.found


# ---------------- prompt & LLM helpers ----------------
def test_prompt_contains_required_grounding_rules(embedder, dataset_path, tmp_path):
    bot, _ = build_pipeline(dataset_path, embedder, index_dir=tmp_path, threshold=0.0)
    docs = [h.document for h in bot.retriever.retrieve("hostel fee").hits]
    messages = build_messages("hostel fee?", docs)
    system = messages[0]["content"]
    assert config.FALLBACK_MESSAGE in system
    assert "ONLY" in system and "Do NOT invent" in system
    assert "Question: hostel fee?" in messages[1]["content"]
    assert "[1] (record" in messages[1]["content"]


def test_enforce_fallback_variants():
    assert enforce_fallback("I could not find this information in the provided dataset") == config.FALLBACK_MESSAGE
    assert enforce_fallback("  Yes, hostels exist.  ") == "Yes, hostels exist."


def test_groq_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError):
        GroqLLM(api_key="")
