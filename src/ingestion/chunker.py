"""
Splits regulatory text into passages ("Chunk & Embed" step of the pipeline).

Uses a recursive character splitter with sentence/paragraph-aware
separators so a clause isn't cut mid-sentence — that matters when the
citation layer later quotes the exact clause an answer relies on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from config import settings
from src.ingestion.loaders import RawDocument

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    title: str
    category: str
    source_path: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


def _split_text(text: str, chunk_size: int, overlap: int, separators: List[str]) -> List[str]:
    """Recursively split on the first separator that yields small-enough pieces."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = separators[0] if separators else ""
    remaining_seps = separators[1:]

    if sep == "":
        # base case: hard character split
        pieces = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            pieces.append(text[start:end])
            start = end - overlap if end - overlap > start else end
        return pieces

    parts = text.split(sep)
    chunks: List[str] = []
    current = ""
    for part in parts:
        candidate = (current + sep + part) if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > chunk_size:
                chunks.extend(_split_text(part, chunk_size, overlap, remaining_seps))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current)

    # apply overlap between adjacent chunks
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-overlap:]
            overlapped.append(prev_tail + sep + chunks[i])
        return overlapped
    return chunks


def chunk_document(
    doc: RawDocument,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> List[Chunk]:
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    pieces = _split_text(doc.text, chunk_size, overlap, _SEPARATORS)
    chunks = [
        Chunk(
            chunk_id=f"{doc.doc_id}-{i}",
            doc_id=doc.doc_id,
            text=piece.strip(),
            title=doc.title,
            category=doc.category,
            source_path=doc.source_path,
            chunk_index=i,
            metadata=doc.metadata,
        )
        for i, piece in enumerate(pieces)
        if piece.strip()
    ]
    return chunks
