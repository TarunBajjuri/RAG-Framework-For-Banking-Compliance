"""
Centralized configuration for the RAG Banking Compliance system.

All modules import `settings` from here rather than reading env vars
directly, so behavior stays consistent across the ingestion pipeline,
the RAG orchestrator, and the Streamlit app.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    llm_api_base: str = "https://api.openai.com/v1"
    llm_api_key: str = "changeme"
    llm_model: str = "gpt-4o-mini"

    # Embeddings
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    # Vector store
    vector_store_backend: str = "chroma"  # "chroma" | "pgvector"
    chroma_persist_dir: str = "./data/processed/chroma"
    chroma_collection: str = "banking_compliance"

    pgvector_host: str = "localhost"
    pgvector_port: int = 5432
    pgvector_db: str = "rag_compliance"
    pgvector_user: str = "postgres"
    pgvector_password: str = "changeme"

    # Retrieval / chunking
    top_k: int = 5
    chunk_size: int = 800
    chunk_overlap: int = 120

    # Audit
    audit_log_path: str = "./data/processed/audit_log.jsonl"

    # Groundedness gate — answers below this score are flagged, not silently returned
    min_groundedness_score: float = 0.55


settings = Settings()
