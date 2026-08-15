"""
Embedding layer — wraps an open-source sentence-embedding model (BGE / E5
family per the tech stack) behind a small interface so the rest of the
system never depends on the specific model implementation.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List

from config import settings


class Embedder:
    """Thin wrapper around sentence-transformers, with BGE/E5-style query
    prefixing handled automatically (these model families need different
    text at index time vs. query time to get good retrieval quality)."""

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or settings.embedding_model
        self._model = SentenceTransformer(self.model_name)
        self._is_bge_family = "bge" in self.model_name.lower()
        self._is_e5_family = "e5" in self.model_name.lower()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        prefixed = texts
        if self._is_e5_family:
            prefixed = [f"passage: {t}" for t in texts]
        vectors = self._model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        if self._is_bge_family:
            text = f"Represent this sentence for searching relevant passages: {text}"
        elif self._is_e5_family:
            text = f"query: {text}"
        vector = self._model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        return vector.tolist()


@lru_cache(maxsize=1)
def get_default_embedder() -> Embedder:
    """Process-wide singleton so Streamlit reruns don't reload the model."""
    return Embedder()
