"""Step 5 - FAISS vector database with disk persistence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np

from src.preprocessing import Document

INDEX_FILE = "index.faiss"
DOCS_FILE = "documents.json"
META_FILE = "meta.json"


class VectorStoreError(Exception):
    """Raised for invalid vectors or a corrupt / missing saved index."""


def compute_fingerprint(documents: list[Document], model_name: str) -> str:
    """Identify an index: the same documents + model always give the same value."""
    digest = hashlib.sha256(model_name.encode("utf-8"))
    for doc in documents:
        digest.update(b"\x00" + doc.doc_id.encode("utf-8") + b"\x01" + doc.text.encode("utf-8"))
    return digest.hexdigest()


class FaissVectorStore:
    """Exact cosine-similarity search (IndexFlatIP over normalised vectors)."""

    def __init__(self) -> None:
        self.index: faiss.Index | None = None
        self.documents: list[Document] = []
        self.model_name: str = ""
        self.fingerprint: str = ""

    def __len__(self) -> int:
        return len(self.documents)

    # ---- build / search ---------------------------------------------------
    def build(self, documents: list[Document], embeddings: np.ndarray, model_name: str) -> None:
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise VectorStoreError("Embeddings must be a non-empty 2-D array.")
        if vectors.shape[0] != len(documents):
            raise VectorStoreError(
                f"{vectors.shape[0]} embeddings do not match {len(documents)} documents."
            )
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self.index = index
        self.documents = list(documents)
        self.model_name = model_name
        self.fingerprint = compute_fingerprint(documents, model_name)

    def search(self, query_embedding: np.ndarray, k: int) -> list[tuple[Document, float]]:
        if self.index is None or not self.documents:
            raise VectorStoreError("The vector store is empty. Build or load an index first.")
        query = np.ascontiguousarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.index.d:
            raise VectorStoreError(
                f"Query dimension {query.shape[1]} does not match index dimension {self.index.d}. "
                "Was a different embedding model used?"
            )
        k = max(1, min(int(k), self.index.ntotal))
        scores, ids = self.index.search(query, k)
        return [
            (self.documents[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0
        ]

    # ---- persistence ------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        if self.index is None:
            raise VectorStoreError("Nothing to save: the index has not been built.")
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / INDEX_FILE))
        (folder / DOCS_FILE).write_text(
            json.dumps([d.to_dict() for d in self.documents], ensure_ascii=False), encoding="utf-8"
        )
        # meta is written last, so its presence marks a complete save
        (folder / META_FILE).write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "fingerprint": self.fingerprint,
                    "count": len(self.documents),
                    "dimension": int(self.index.d),
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path, expected_fingerprint: str | None = None) -> "FaissVectorStore":
        folder = Path(directory)
        try:
            meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
            docs = [
                Document.from_dict(d)
                for d in json.loads((folder / DOCS_FILE).read_text(encoding="utf-8"))
            ]
            index = faiss.read_index(str(folder / INDEX_FILE))
        except Exception as exc:
            raise VectorStoreError(f"Could not load the saved index from {folder}: {exc}") from exc

        if expected_fingerprint and meta.get("fingerprint") != expected_fingerprint:
            raise VectorStoreError("The saved index is out of date for this dataset/model.")
        if index.ntotal != len(docs):
            raise VectorStoreError("The saved index is corrupt (vector/document count mismatch).")

        store = cls()
        store.index = index
        store.documents = docs
        store.model_name = meta.get("model_name", "")
        store.fingerprint = meta.get("fingerprint", "")
        return store
