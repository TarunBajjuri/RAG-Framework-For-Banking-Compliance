"""
Vector store interface. Both `ChromaStore` (local/dev) and `PgVectorStore`
(on-prem/VPC production, for RBI/DPDP data-residency requirements)
implement this contract, so the retriever and ingestion pipeline are
backend-agnostic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SearchResult:
    chunk_id: str
    text: str
    score: float
    metadata: dict


class VectorStore(ABC):
    @abstractmethod
    def upsert(
        self,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[dict],
    ) -> None:
        ...

    @abstractmethod
    def similarity_search(
        self, query_embedding: List[float], top_k: int = 5, category: Optional[str] = None
    ) -> List[SearchResult]:
        ...

    @abstractmethod
    def get_all_texts(self) -> List[SearchResult]:
        """Used by the keyword (BM25) side of hybrid retrieval."""
        ...


def get_vector_store(backend: Optional[str] = None) -> VectorStore:
    """Factory — reads `VECTOR_STORE_BACKEND` from settings unless overridden."""
    from config import settings

    backend = backend or settings.vector_store_backend
    if backend == "chroma":
        from src.vectorstore.chroma_store import ChromaStore

        return ChromaStore()
    if backend == "pgvector":
        from src.vectorstore.pgvector_store import PgVectorStore

        return PgVectorStore()
    raise ValueError(f"Unknown vector store backend: {backend}")
