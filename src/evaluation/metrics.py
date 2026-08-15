"""
Technical KPIs from the brief:
  - Retrieval Precision@5 (>= 90% target)
  - Answer Groundedness (>= 85% target) — how fully the answer is
    supported by its cited passages; the core defense against hallucination.
"""
from __future__ import annotations

import re
from typing import List

from src.retrieval.retriever import RetrievedPassage


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    """Fraction of the top-k retrieved chunk ids that are in the labeled
    relevant set. `relevant_ids` comes from a hand-labeled eval set."""
    if not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / min(k, len(top_k))


def _sentence_tokens(text: str) -> List[set]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [set(re.findall(r"[a-zA-Z0-9%]+", s.lower())) for s in sentences if s.strip()]


def groundedness_score(answer: str, passages: List[RetrievedPassage]) -> float:
    """Lexical-overlap proxy for groundedness: for each sentence in the
    answer, check whether a meaningful fraction of its content words
    appear in at least one cited passage. Returns the fraction of answer
    sentences that are well-supported.

    This is a fast, dependency-light proxy. Swap in an NLI-based entailment
    model (e.g. a cross-encoder trained for faithfulness) for production use.
    """
    if not answer.strip():
        return 0.0

    passage_word_sets = [set(re.findall(r"[a-zA-Z0-9%]+", p.text.lower())) for p in passages]
    if not passage_word_sets:
        return 0.0

    sentence_word_sets = _sentence_tokens(answer)
    if not sentence_word_sets:
        return 0.0

    supported = 0
    for words in sentence_word_sets:
        if not words:
            continue
        best_overlap = max(
            (len(words & pw) / len(words) for pw in passage_word_sets if words),
            default=0.0,
        )
        if best_overlap >= 0.4:
            supported += 1

    return supported / len(sentence_word_sets)
