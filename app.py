"""Streamlit chat interface for the RAG dataset chatbot.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib

import streamlit as st

from src import config
from src.chatbot import RAGChatbot, build_pipeline
from src.data_loader import DatasetError
from src.embeddings import EmbeddingError, EmbeddingModel
from src.llm import LLMError, create_llm
from src.vector_store import VectorStoreError

st.set_page_config(page_title="Dataset RAG Chatbot", page_icon="🎓", layout="wide")

SAMPLE_QUESTIONS = [
    "What is the admission eligibility for B.Tech Computer Science?",
    "Does the institution help students find jobs?",
    "What is the hostel fee?",
    "What is the hostel fee for international students?",
    "What is the weather today?",
]


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def get_embedder() -> EmbeddingModel:
    embedder = EmbeddingModel()
    embedder.encode(["warm up"])               # fail early and visibly if it cannot load
    return embedder


@st.cache_resource(show_spinner="Preparing dataset and vector index...")
def get_pipeline(data: bytes, file_name: str, data_hash: str):
    """`data_hash` is part of the cache key so a changed upload rebuilds the index."""
    return build_pipeline(data, get_embedder(), file_name=file_name)


def init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_question", None)


def sidebar() -> dict:
    with st.sidebar:
        st.header("⚙️ Settings")

        st.subheader("Dataset")
        upload = st.file_uploader("Upload your own CSV / JSON", type=["csv", "json"])
        if upload is not None:
            st.caption(f"Using uploaded file: **{upload.name}**")
        else:
            st.caption(f"Using default: **{config.DEFAULT_DATASET.name}**")

        st.subheader("Language model")
        provider = st.selectbox("Provider", ["groq", "ollama"],
                                index=0 if config.LLM_PROVIDER != "ollama" else 1)
        model_default = config.GROQ_MODEL if provider == "groq" else config.OLLAMA_MODEL
        model = st.text_input("Model", value=model_default,
                              help="Any chat model available on the selected provider.")
        api_key = ""
        if provider == "groq":
            api_key = st.text_input("Groq API key (optional)", type="password",
                                    help="Leave empty to use GROQ_API_KEY from your .env file. "
                                         "The key is only kept in this browser session.")

        st.subheader("Retrieval")
        top_k = st.slider("Top-k records", 1, 8, config.TOP_K)
        threshold = st.slider("Similarity threshold", 0.0, 0.9, float(config.SIMILARITY_THRESHOLD), 0.01,
                              help="Records scoring below this are treated as irrelevant. "
                                   "If nothing passes, the chatbot refuses without calling the LLM.")
        show_sources = st.toggle("Show retrieved sources", value=True)

        st.subheader("Try a sample question")
        for question in SAMPLE_QUESTIONS:
            if st.button(question, use_container_width=True, key=f"sample-{question}"):
                st.session_state.pending_question = question

        st.divider()
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return dict(upload=upload, provider=provider, model=model.strip(), api_key=api_key.strip(),
                top_k=top_k, threshold=threshold, show_sources=show_sources)


def load_bot(upload) -> tuple[RAGChatbot, object] | None:
    try:
        if upload is not None:
            data, name = upload.getvalue(), upload.name
        else:
            data, name = config.DEFAULT_DATASET.read_bytes(), config.DEFAULT_DATASET.name
        return get_pipeline(data, name, hashlib.sha256(data).hexdigest())
    except (DatasetError, EmbeddingError, VectorStoreError, OSError) as exc:
        st.error(f"❌ Could not prepare the dataset: {exc}")
    except Exception as exc:                  # never show a raw traceback to the user
        st.error(f"❌ Unexpected error while preparing the chatbot: {exc}")
    return None


def render_sources(sources, threshold: float) -> None:
    if not sources:
        return
    used = sum(s.used for s in sources)
    with st.expander(f"📚 Retrieved records ({used} used of {len(sources)})"):
        for s in sources:
            badge = "✅ used" if s.used else f"⛔ below threshold ({threshold:.2f})"
            st.markdown(f"**{s.doc_id}** · dataset row {s.source_row} · "
                        f"similarity **{s.score:.3f}** · {badge}")
            st.code(s.text, language=None, wrap_lines=True)


def render_message(message: dict, show_sources: bool) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["error"])
        else:
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("found") is False \
                    and message["content"] == config.FALLBACK_MESSAGE:
                st.caption("Not found in the dataset.")
        if message["role"] == "assistant" and show_sources:
            render_sources(message.get("sources", []), message.get("threshold", 0.0))


def main() -> None:
    init_state()
    settings = sidebar()

    st.title("🎓 Dataset Question-Answering Chatbot")
    st.caption("A Retrieval-Augmented Generation (RAG) chatbot. Answers come **only** from the "
               "loaded dataset; anything else gets a clear \"not found\" reply.")

    loaded = load_bot(settings["upload"])
    if loaded is None:
        st.stop()
    bot, info = loaded
    rep = info.report
    with st.expander("📊 Dataset summary", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows loaded", rep.rows_loaded)
        c2.metric("Duplicates removed", rep.duplicate_rows_removed)
        c3.metric("Empty / incomplete removed", rep.empty_rows_removed + rep.incomplete_rows_removed)
        c4.metric("Searchable documents", info.num_documents)
        st.caption("Index loaded from disk cache." if info.from_cache else "Index built and saved to disk.")

    for message in st.session_state.messages:
        render_message(message, settings["show_sources"])

    typed = st.chat_input("Ask a question about the dataset...")
    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None
    if not question:
        if not st.session_state.messages:
            st.info("👋 Ask a question below or pick a sample question from the sidebar.")
        return

    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    render_message(user_msg, settings["show_sources"])

    try:
        llm = create_llm(settings["provider"], settings["model"] or None, settings["api_key"] or None)
    except LLMError as exc:
        reply = {"role": "assistant", "content": "", "error": f"⚠️ {exc}", "sources": []}
        st.session_state.messages.append(reply)
        render_message(reply, settings["show_sources"])
        return

    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and generating an answer..."):
            response = bot.ask(question, top_k=settings["top_k"],
                               threshold=settings["threshold"], llm=llm)

    reply = {
        "role": "assistant",
        "content": response.answer,
        "error": f"⚠️ {response.error}" if response.error else None,
        "found": response.found,
        "sources": response.sources,
        "threshold": settings["threshold"],
    }
    st.session_state.messages.append(reply)
    st.rerun()


main()
