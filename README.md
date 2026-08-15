<<<<<<< HEAD
# RAG Framework for Banking Compliance

A Retrieval-Augmented Generation system that grounds every compliance answer in a
bank's own regulatory documents and internal policies — citation-backed answers
instead of manual document search.

Built to match the project brief: continuous document ingestion, grounded Q&A
with inline citations, regulatory update alerts, sub-10s responses, full
explainability, and role-based audit logging.

## Architecture

```
                        ┌─────────────────────────┐
                        │   Document Sources        │
                        │  RBI / SEBI / FATF / Basel │
                        │  Internal policies, audits │
                        └────────────┬────────────┘
                                     │
                        ┌────────────▼────────────┐
                        │   Ingestion Pipeline       │
                        │  loaders → cleaners → chunker │
                        └────────────┬────────────┘
                                     │
                        ┌────────────▼────────────┐
                        │   Embedding Layer          │
                        │  BGE / E5 sentence embeddings │
                        └────────────┬────────────┘
                                     │
                        ┌────────────▼────────────┐
                        │   Vector Store             │
                        │  Chroma (dev) / pgvector (prod)│
                        └────────────┬────────────┘
                                     │
        ┌────────────────────────────▼────────────────────────────┐
        │                    RAG Orchestrator                        │
        │  Hybrid Retriever (semantic + keyword)                     │
        │  → Grounded Prompt Builder → LLM → Citation Extractor      │
        │  → Groundedness Scorer → Audit Logger                      │
        └────────────────────────────┬────────────────────────────┘
                                     │
                        ┌────────────▼────────────┐
                        │   Interface                 │
                        │  Streamlit chat dashboard   │
                        │  (source passages inline)   │
                        └─────────────────────────┘
```

## Project layout

```
rag_banking_compliance/
├── config.py                  # Centralized settings (pydantic)
├── requirements.txt
├── .env.example
├── docker-compose.yml         # app + postgres/pgvector
├── Dockerfile
├── src/
│   ├── ingestion/              # Load, clean, chunk regulatory documents
│   │   ├── loaders.py
│   │   ├── chunker.py
│   │   └── pipeline.py
│   ├── embeddings/              # Embedding model wrapper (BGE / E5)
│   │   └── embedder.py
│   ├── vectorstore/              # Pluggable vector store backends
│   │   ├── base.py
│   │   ├── chroma_store.py
│   │   └── pgvector_store.py
│   ├── retrieval/                # Hybrid semantic + keyword retriever
│   │   └── retriever.py
│   ├── generation/                # LLM client + grounded prompt templates
│   │   ├── llm_client.py
│   │   └── prompt_templates.py
│   ├── rag/                       # Orchestrates retrieval → generation → citations
│   │   └── pipeline.py
│   ├── evaluation/                 # Retrieval precision@5, groundedness
│   │   └── metrics.py
│   └── utils/
│       ├── logger.py
│       └── audit_log.py            # Role-based access + query/answer audit trail
├── app/
│   └── streamlit_app.py            # Chat UI with inline citations
├── scripts/
│   ├── ingest_documents.py         # CLI: build/refresh the knowledge base
│   └── run_evaluation.py           # CLI: run the eval suite, print a report
└── tests/
    └── test_pipeline.py
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in LLM_API_KEY etc.
```

### 1. Ingest documents

Drop regulatory PDFs / policy docs into `data/raw/`, then:

```bash
python scripts/ingest_documents.py --source data/raw --vector-store chroma
```

### 2. Run the app

```bash
streamlit run app/streamlit_app.py
```

### 3. Evaluate

```bash
python scripts/run_evaluation.py --eval-set data/processed/eval_set.jsonl
```

## Design notes

- **Vector store is pluggable** (`src/vectorstore/base.py`): `ChromaStore` for local
  dev, `PgVectorStore` for on-prem/VPC production deployment (data-residency
  requirement from the brief).
- **Every generated answer is grounded**: the LLM is prompted to answer *only*
  from retrieved passages and to tag each claim with a source ID; ungrounded
  claims are stripped by the citation extractor before the answer is returned.
- **Groundedness scoring** (`src/evaluation/metrics.py`) checks lexical/semantic
  overlap between the answer and its cited passages — the technical proxy for
  "no hallucination."
- **Audit log** (`src/utils/audit_log.py`) records every query, the officer's
  role, retrieved source IDs, and the final answer — for regulator review.
- **LLM client is provider-agnostic** — point it at a private enterprise LLM
  endpoint (OpenAI-compatible) to keep data in-VPC.
=======
# RAG-Framework-For-Banking-Compliance
RAG system that answers banking compliance questions using the bank's own regulatory documents instead of guessing. It retrieves relevant passages via semantic + keyword search, then grounds every LLM answer in them with source citations — cutting manual search time and hallucination risk.
>>>>>>> 521ca353aae0e095eb7e0239fc2bf148881c8c7a
