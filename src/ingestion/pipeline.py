"""
End-to-end ingestion: load -> chunk -> embed -> upsert into the vector store.

This is the "Document Ingestion Pipeline" functional requirement —
designed to be re-run safely (chunk ids are stable per file+index, so
re-ingesting an updated circular overwrites its old chunks rather than
duplicating them).
"""
from __future__ import annotations

from typing import List

from src.embeddings.embedder import Embedder
from src.ingestion.chunker import Chunk, chunk_document
from src.ingestion.loaders import load_directory
from src.vectorstore.base import VectorStore


def run_ingestion(source_dir: str, vector_store: VectorStore, embedder: Embedder) -> int:
    """Ingests every supported document under `source_dir`.

    Returns the number of chunks written.
    """
    all_chunks: List[Chunk] = []
    for doc in load_directory(source_dir):
        all_chunks.extend(chunk_document(doc))

    if not all_chunks:
        print(f"[ingestion] no documents found under {source_dir}")
        return 0

    texts = [c.text for c in all_chunks]
    vectors = embedder.embed_documents(texts)

    vector_store.upsert(
        ids=[c.chunk_id for c in all_chunks],
        texts=texts,
        embeddings=vectors,
        metadatas=[
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "category": c.category,
                "source_path": c.source_path,
                "chunk_index": c.chunk_index,
            }
            for c in all_chunks
        ],
    )
    print(f"[ingestion] upserted {len(all_chunks)} chunks from {source_dir}")
    return len(all_chunks)
