"""Central configuration. Every value can be overridden with an environment
variable (or a line in the local .env file) without touching the code."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# ---- Paths ---------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET = DATA_DIR / "college_faq.csv"
TEST_QUESTIONS_FILE = DATA_DIR / "test_questions.json"
INDEX_DIR = PROJECT_ROOT / "index"          # persisted FAISS indexes
REPORT_FILE = PROJECT_ROOT / "test_report.md"

# ---- Embeddings ----------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ---- Chunking ------------------------------------------------------------
MAX_CHUNK_CHARS = _env_int("MAX_CHUNK_CHARS", 800)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 100)

# ---- Retrieval -----------------------------------------------------------
TOP_K = _env_int("TOP_K", 3)
# Cosine similarity (embeddings are L2-normalised, so inner product == cosine).
# Records scoring below this are treated as irrelevant and never reach the LLM.
# Calibrate with `python evaluate.py --retrieval-only` (see README).
SIMILARITY_THRESHOLD = _env_float("SIMILARITY_THRESHOLD", 0.30)

# ---- LLM -----------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT_SECONDS", 30.0)
LLM_MAX_TOKENS = _env_int("LLM_MAX_TOKENS", 400)

# ---- Required fallback ---------------------------------------------------
FALLBACK_MESSAGE = "I could not find this information in the provided dataset."
