"""
Unit tests covering the pieces that don't require a live LLM, embedding
model, or vector DB — chunking, citation extraction, groundedness scoring,
and RBAC. Run with: pytest tests/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.evaluation.metrics import groundedness_score, precision_at_k
from src.ingestion.chunker import _split_text
from src.rag.pipeline import extract_cited_sources
from src.retrieval.retriever import RetrievedPassage
from src.utils.audit_log import PermissionError, check_permission


def make_passage(idx: int, text: str) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=f"chunk-{idx}",
        text=text,
        score=1.0,
        title=f"Doc {idx}",
        category="circular",
        source_path=f"/data/doc{idx}.pdf",
    )


def test_split_text_respects_chunk_size():
    text = "Sentence one. Sentence two. Sentence three. " * 20
    chunks = _split_text(text, chunk_size=100, overlap=10, separators=["\n\n", "\n", ". ", " ", ""])
    assert all(len(c) <= 130 for c in chunks)  # allow slack for overlap prefix
    assert "".join(chunks).replace(" ", "") != ""


def test_extract_cited_sources_maps_tags_to_passages():
    passages = [make_passage(1, "KYC must be refreshed every 2 years for high risk customers.")]
    answer = "High-risk customers require KYC refresh every 2 years [S1]."
    sources = extract_cited_sources(answer, passages)
    assert len(sources) == 1
    assert sources[0].tag == "S1"
    assert sources[0].title == "Doc 1"


def test_extract_cited_sources_drops_invented_tags():
    passages = [make_passage(1, "Some clause text.")]
    answer = "This claim cites a source that doesn't exist [S5]."
    sources = extract_cited_sources(answer, passages)
    assert sources == []


def test_groundedness_score_high_for_supported_answer():
    passages = [make_passage(1, "Banks must report suspicious transactions within 7 days to FIU-IND.")]
    answer = "Banks must report suspicious transactions within 7 days to FIU-IND [S1]."
    score = groundedness_score(answer, passages)
    assert score >= 0.9


def test_groundedness_score_low_for_unsupported_answer():
    passages = [make_passage(1, "Banks must report suspicious transactions within 7 days to FIU-IND.")]
    answer = "The bank's quarterly profits exceeded all analyst expectations this year."
    score = groundedness_score(answer, passages)
    assert score < 0.4


def test_precision_at_k():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = ["a", "c", "z"]
    assert precision_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 5)


def test_rbac_blocks_unknown_role():
    with pytest.raises(PermissionError):
        check_permission("intern", "can_query")


def test_rbac_allows_compliance_officer_to_query():
    check_permission("compliance_officer", "can_query")  # should not raise
