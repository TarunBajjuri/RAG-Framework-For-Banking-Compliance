#!/usr/bin/env python
"""
CLI: build or refresh the compliance knowledge base.

Usage:
    python scripts/ingest_documents.py --source data/raw --vector-store chroma
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embeddings.embedder import Embedder
from src.ingestion.pipeline import run_ingestion
from src.vectorstore.base import get_vector_store


def main():
    parser = argparse.ArgumentParser(description="Ingest regulatory documents into the vector store.")
    parser.add_argument("--source", default="data/raw", help="Directory of source documents.")
    parser.add_argument(
        "--vector-store", default=None, choices=[None, "chroma", "pgvector"],
        help="Overrides VECTOR_STORE_BACKEND from settings.",
    )
    args = parser.parse_args()

    embedder = Embedder()
    vector_store = get_vector_store(args.vector_store)
    n_chunks = run_ingestion(args.source, vector_store, embedder)
    print(f"Done. {n_chunks} chunks indexed from '{args.source}'.")


if __name__ == "__main__":
    main()
