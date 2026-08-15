"""
Hybrid retriever: semantic (vector) similarity + keyword (BM25) search,
combined by reciprocal rank fusion. This is the "Semantic Retrieval"
pipeline stage — pure vector search alone misses exact-term matches
(clause numbers, defined terms like "FREE-AI") that compliance officers
often query verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from config import settings
from src.embeddings.embedder import Embedder
from src.vectorstore.base import SearchResult, VectorStore


@dataclass
class RetrievedPassage:
    chunk_id: str
    text: str
    score: float
    title: str
    category: str
    source_path: str


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, embedder: Embedder):
        self.vector_store = vector_store
        self.embedder = embedder
        self._bm25 = None
        self._bm25_corpus_ids: List[str] = []

    def _ensure_bm25_index(self) -> None:
        """Lazily build a BM25 index over everything currently in the store.
        Rebuilding on first use keeps this simple; for large corpora, persist
        the BM25 index alongside the vector store instead."""
        if self._bm25 is not None:
            return
        from rank_bm25 import BM25Okapi

        all_results = self.vector_store.get_all_texts()
        tokenized = [r.text.lower().split() for r in all_results]
        self._bm25_lookup = {i: r for i, r in enumerate(all_results)}
        self._bm25_corpus_ids = [r.chunk_id for r in all_results]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def _keyword_search(self, query: str, top_k: int) -> List[SearchResult]:
        self._ensure_bm25_index()
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            SearchResult(
                chunk_id=self._bm25_lookup[i].chunk_id,
                text=self._bm25_lookup[i].text,
                score=float(scores[i]),
                metadata=self._bm25_lookup[i].metadata,
            )
            for i in ranked
            if scores[i] > 0
        ]

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        category: Optional[str] = None,
        rrf_k: int = 60,
    ) -> List[RetrievedPassage]:
        top_k = top_k or settings.top_k
        fetch_k = max(top_k * 3, 10)

        query_vec = self.embedder.embed_query(query)
        semantic_results = self.vector_store.similarity_search(query_vec, top_k=fetch_k, category=category)
        keyword_results = self._keyword_search(query, top_k=fetch_k)

        # reciprocal rank fusion
        fused_scores: dict[str, float] = {}
        lookup: dict[str, SearchResult] = {}
        for rank, result in enumerate(semantic_results):
            fused_scores[result.chunk_id] = fused_scores.get(result.chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)
            lookup[result.chunk_id] = result
        for rank, result in enumerate(keyword_results):
            fused_scores[result.chunk_id] = fused_scores.get(result.chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)
            lookup.setdefault(result.chunk_id, result)

        ranked_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)[:top_k]

        passages = []
        for chunk_id in ranked_ids:
            r = lookup[chunk_id]
            passages.append(
                RetrievedPassage(
                    chunk_id=r.chunk_id,
                    text=r.text,
                    score=fused_scores[chunk_id],
                    title=r.metadata.get("title", "Unknown source"),
                    category=r.metadata.get("category", "policy"),
                    source_path=r.metadata.get("source_path", ""),
                )
            )
        return passages
