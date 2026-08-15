"""
Prompt templates that force "Grounded Generation" — the model must
answer only from retrieved passages and tag every claim with a source
id, so the citation extractor downstream can verify and surface sources.
"""
from __future__ import annotations

from typing import List

from src.retrieval.retriever import RetrievedPassage

SYSTEM_PROMPT = """You are a compliance research assistant for a bank's regulatory \
compliance team. You answer questions ONLY using the numbered source passages \
provided below. Rules:

1. Every factual claim must end with a citation tag like [S1] or [S2] referencing \
   the passage it came from.
2. If the passages do not contain enough information to answer, say so explicitly \
   instead of guessing — do not use outside knowledge.
3. Be precise and concise. Prefer quoting exact clause language when it matters \
   (e.g. thresholds, deadlines, defined terms).
4. Never fabricate a source id. Only cite ids that appear in the passages below.
"""


def build_grounded_prompt(query: str, passages: List[RetrievedPassage]) -> str:
    source_blocks = []
    for i, p in enumerate(passages, start=1):
        source_blocks.append(
            f"[S{i}] (source: {p.title} | category: {p.category})\n{p.text}"
        )
    sources_text = "\n\n".join(source_blocks) if source_blocks else "(no relevant passages found)"

    return f"""SOURCE PASSAGES:
{sources_text}

COMPLIANCE OFFICER QUESTION:
{query}

Answer the question using only the source passages above, citing each claim \
with its [S#] tag."""
