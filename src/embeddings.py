"""Step 4 - turn text into embeddings with Sentence Transformers.

Any object with `model_name`, `encode(list[str])` and `encode_query(str)` can be
used in place of `EmbeddingModel` (the unit tests rely on this).
"""

from __future__ import annotations

import logging

import numpy as np

from src import config

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when the embedding model cannot be loaded or used."""


class EmbeddingModel:
    """Thin wrapper around a SentenceTransformer model.

    The same instance is used for dataset documents and user queries, and the
    vectors are L2-normalised so that inner product equals cosine similarity.
    """

    def __init__(self, model_name: str = config.EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise EmbeddingError(
                    f"Could not load the embedding model '{self.model_name}'. "
                    "The first run needs an internet connection to download it "
                    f"(about 90 MB). Details: {exc}"
                ) from exc
        return self._model

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim)."""
        if not texts:
            raise EmbeddingError("No text was provided to embed.")
        model = self._load()
        try:
            vectors = model.encode(
                list(texts),
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Return a float32 array of shape (1, dim)."""
        return self.encode([query])
