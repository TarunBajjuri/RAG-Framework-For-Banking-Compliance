"""
Postgres + pgvector backed vector store — production / on-prem backend.

Meets the "host within the bank's own environment" non-functional
requirement (RBI / DPDP data-residency): everything runs against a
Postgres instance in the bank's own VPC, no external vector DB service.
"""
from __future__ import annotations

import json
from typing import List, Optional

from config import settings
from src.vectorstore.base import SearchResult, VectorStore

_TABLE = "compliance_chunks"


class PgVectorStore(VectorStore):
    def __init__(self, dim: int = 768):
        import psycopg2
        from pgvector.psycopg2 import register_vector

        self.dim = dim
        self.conn = psycopg2.connect(
            host=settings.pgvector_host,
            port=settings.pgvector_port,
            dbname=settings.pgvector_db,
            user=settings.pgvector_user,
            password=settings.pgvector_password,
        )
        self.conn.autocommit = True
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(self.conn)
        self._ensure_table()

    def _ensure_table(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {_TABLE} (
                    chunk_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    embedding VECTOR({self.dim}) NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
                );
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {_TABLE}_embedding_idx "
                f"ON {_TABLE} USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);"
            )

    def upsert(
        self,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[dict],
    ) -> None:
        with self.conn.cursor() as cur:
            for chunk_id, text, emb, meta in zip(ids, texts, embeddings, metadatas):
                cur.execute(
                    f"""
                    INSERT INTO {_TABLE} (chunk_id, text, embedding, metadata)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE
                    SET text = EXCLUDED.text, embedding = EXCLUDED.embedding, metadata = EXCLUDED.metadata;
                    """,
                    (chunk_id, text, emb, json.dumps(meta)),
                )

    def similarity_search(
        self, query_embedding: List[float], top_k: int = 5, category: Optional[str] = None
    ) -> List[SearchResult]:
        where_clause = "WHERE metadata->>'category' = %s" if category else ""
        params: list = []
        if category:
            params.append(category)
        params.extend([query_embedding, top_k])

        query = f"""
            SELECT chunk_id, text, metadata, 1 - (embedding <=> %s) AS score
            FROM {_TABLE}
            {where_clause}
            ORDER BY embedding <=> %s
            LIMIT %s;
        """
        # embedding needs to be bound twice (SELECT + ORDER BY) plus once for WHERE if used
        with self.conn.cursor() as cur:
            if category:
                cur.execute(
                    f"""
                    SELECT chunk_id, text, metadata, 1 - (embedding <=> %s) AS score
                    FROM {_TABLE}
                    WHERE metadata->>'category' = %s
                    ORDER BY embedding <=> %s
                    LIMIT %s;
                    """,
                    (query_embedding, category, query_embedding, top_k),
                )
            else:
                cur.execute(
                    f"""
                    SELECT chunk_id, text, metadata, 1 - (embedding <=> %s) AS score
                    FROM {_TABLE}
                    ORDER BY embedding <=> %s
                    LIMIT %s;
                    """,
                    (query_embedding, query_embedding, top_k),
                )
            rows = cur.fetchall()

        return [
            SearchResult(chunk_id=r[0], text=r[1], score=float(r[3]), metadata=r[2] or {})
            for r in rows
        ]

    def get_all_texts(self) -> List[SearchResult]:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT chunk_id, text, metadata FROM {_TABLE};")
            rows = cur.fetchall()
        return [SearchResult(chunk_id=r[0], text=r[1], score=0.0, metadata=r[2] or {}) for r in rows]
