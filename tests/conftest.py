"""Shared test helpers: an offline embedder and a mock LLM (no network needed)."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.llm import BaseLLM  # noqa: E402

STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "do", "does", "what", "in", "for",
             "and", "on", "at", "it", "this", "that", "be", "can", "there", "how"}


class FakeEmbedder:
    """Deterministic hashed bag-of-words embedder (L2-normalised)."""

    model_name = "fake-hash-embedder"
    dim = 512

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in STOPWORDS:
                continue
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts, batch_size: int = 32) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query])


class MockLLM(BaseLLM):
    name = "mock"

    def __init__(self, reply: str = "mock answer") -> None:
        self.reply = reply
        self.calls: list[tuple[str, list]] = []

    def generate(self, question, documents):
        self.calls.append((question, documents))
        return self.reply


@pytest.fixture()
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture()
def dataset_path() -> Path:
    return config.DEFAULT_DATASET
