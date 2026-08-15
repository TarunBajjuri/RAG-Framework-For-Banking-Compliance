"""
Orchestrates the full "Grounded Q&A Interface" functional requirement:

    query -> hybrid retrieval -> grounded prompt -> LLM -> citation
    extraction -> groundedness scoring -> audit log -> RAGAnswer

`RAGAnswer.sources` gives the UI everything it needs to show "retrieved
source passages" inline (explainability requirement), and low-confidence
answers are flagged rather than silently returned as fact.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import List, Optional

from config import settings
from src.embeddings.embedder import Embedder, get_default_embedder
from src.evaluation.metrics import groundedness_score
from src.generation.llm_client import LLMClient
from src.generation.prompt_templates import build_grounded_prompt
from src.retrieval.retriever import HybridRetriever, RetrievedPassage
from src.utils.audit_log import AuditEntry, AuditLogger, check_permission
from src.vectorstore.base import VectorStore, get_vector_store

_CITATION_PATTERN = re.compile(r"\[S(\d+)\]")


@dataclass
class CitedSource:
    tag: str  # e.g. "S1"
    title: str
    category: str
    source_path: str
    excerpt: str


@dataclass
class RAGAnswer:
    query: str
    answer: str
    sources: List[CitedSource]
    groundedness: float
    latency_ms: float
    low_confidence: bool


def extract_cited_sources(answer: str, passages: List[RetrievedPassage]) -> List[CitedSource]:
    """Maps [S#] tags in the answer back to the retrieved passage they
    reference. Tags the LLM invents beyond the provided passage count are
    dropped — never trust an unverifiable citation."""
    cited_indices = sorted({int(m) for m in _CITATION_PATTERN.findall(answer)})
    sources = []
    for idx in cited_indices:
        if 1 <= idx <= len(passages):
            p = passages[idx - 1]
            sources.append(
                CitedSource(
                    tag=f"S{idx}",
                    title=p.title,
                    category=p.category,
                    source_path=p.source_path,
                    excerpt=p.text[:400],
                )
            )
    return sources


class RAGPipeline:
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedder: Optional[Embedder] = None,
        llm_client: Optional[LLMClient] = None,
        audit_logger: Optional[AuditLogger] = None,
    ):
        self.embedder = embedder or get_default_embedder()
        self.vector_store = vector_store or get_vector_store()
        self.retriever = HybridRetriever(self.vector_store, self.embedder)
        self.llm_client = llm_client or LLMClient()
        self.audit_logger = audit_logger or AuditLogger()

    def answer(
        self,
        query: str,
        user_id: str = "unknown",
        role: str = "compliance_officer",
        top_k: Optional[int] = None,
        category: Optional[str] = None,
    ) -> RAGAnswer:
        check_permission(role, "can_query")
        start = time.perf_counter()

        passages = self.retriever.retrieve(query, top_k=top_k, category=category)
        prompt = build_grounded_prompt(query, passages)
        raw_answer = self.llm_client.generate(prompt)

        sources = extract_cited_sources(raw_answer, passages)
        score = groundedness_score(raw_answer, passages)
        low_confidence = score < settings.min_groundedness_score or not sources

        latency_ms = (time.perf_counter() - start) * 1000

        self.audit_logger.log(
            AuditEntry(
                timestamp=time.time(),
                user_id=user_id,
                role=role,
                query=query,
                answer=raw_answer,
                cited_source_ids=[s.tag for s in sources],
                groundedness_score=score,
                latency_ms=latency_ms,
                flagged_low_confidence=low_confidence,
            )
        )

        return RAGAnswer(
            query=query,
            answer=raw_answer,
            sources=sources,
            groundedness=score,
            latency_ms=latency_ms,
            low_confidence=low_confidence,
        )
