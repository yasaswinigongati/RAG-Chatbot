"""Headless smoke test of the Streamlit app (fake embedder + scripted LLM)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config
from tests.conftest import FakeEmbedder, MockLLM

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture()
def patched(monkeypatch, tmp_path):
    import src.chatbot as chatbot_mod
    import src.embeddings as emb_mod
    import src.llm as llm_mod

    monkeypatch.setattr(emb_mod, "EmbeddingModel", FakeEmbedder)
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(chatbot_mod.config, "INDEX_DIR", tmp_path)
    # build_pipeline's default arg was bound at import time, so pass the tmp dir explicitly
    original = chatbot_mod.build_pipeline

    def build(*a, **kw):
        kw.setdefault("index_dir", tmp_path)
        return original(*a, **kw)

    monkeypatch.setattr(chatbot_mod, "build_pipeline", build)
    monkeypatch.setattr(llm_mod, "create_llm",
                        lambda *a, **kw: MockLLM("The B.Tech tuition fee is Rs. 1,20,000 per year."))
    import streamlit as st
    st.cache_resource.clear()
    yield


def test_app_runs_and_answers(patched):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("🎓")

    at.chat_input[0].set_value("What is the B.Tech tuition fee?").run()
    assert not at.exception
    roles = [m.name for m in at.chat_message]
    assert roles == ["user", "assistant"]
    assert "1,20,000" in at.chat_message[1].markdown[0].value


def test_app_out_of_dataset_gets_fallback(patched):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.slider[1].set_value(0.8)                    # strict threshold -> nothing relevant
    at.chat_input[0].set_value("zzz qqq www").run()
    assert not at.exception
    assert at.chat_message[1].markdown[0].value == config.FALLBACK_MESSAGE


def test_clear_chat(patched):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("hostel fee").run()
    assert len(at.chat_message) == 2
    clear = [b for b in at.button if "Clear chat" in b.label][0]
    clear.click().run()
    assert len(at.chat_message) == 0
