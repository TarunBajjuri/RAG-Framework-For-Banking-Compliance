"""
ChromaDB-backed vector store — local/dev backend, no external services
required. Persists to disk so the knowledge base survives restarts.
"""
from __future__ import annotations

from typing import List, Optional

from config import settings
from src.vectorstore.base import SearchResult, VectorStore


class ChromaStore(VectorStore):
    def __init__(self, persist_dir: Optional[str] = None, collection_name: Optional[str] = None):
        import chromadb

        self.client = chromadb.PersistentClient(path=persist_dir or settings.chroma_persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name or settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[dict],
    ) -> None:
        self.collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    def similarity_search(
        self, query_embedding: List[float], top_k: int = 5, category: Optional[str] = None
    ) -> List[SearchResult]:
        where = {"category": category} if category else None
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )
        out: List[SearchResult] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        dists = result.get("distances", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        for chunk_id, text, dist, meta in zip(ids, docs, dists, metas):
            # cosine distance -> similarity score
            score = 1.0 - dist
            out.append(SearchResult(chunk_id=chunk_id, text=text, score=score, metadata=meta or {}))
        return out

    def get_all_texts(self) -> List[SearchResult]:
        result = self.collection.get()
        out: List[SearchResult] = []
        for chunk_id, text, meta in zip(result.get("ids", []), result.get("documents", []), result.get("metadatas", [])):
            out.append(SearchResult(chunk_id=chunk_id, text=text, score=0.0, metadata=meta or {}))
        return out
