#!/usr/bin/env python
"""
CLI: run retrieval precision@5 and answer groundedness over a labeled
eval set, and print a report matching the brief's KPI targets
(Retrieval Precision@5 >= 90%, Answer Groundedness >= 85%).

Eval set format (JSON Lines), one object per line:
    {"query": "...", "relevant_chunk_ids": ["id1", "id2"]}

Usage:
    python scripts/run_evaluation.py --eval-set data/processed/eval_set.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import groundedness_score, precision_at_k
from src.rag.pipeline import RAGPipeline


def load_eval_set(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--eval-set", required=True, help="Path to a JSONL eval set.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    eval_set = load_eval_set(args.eval_set)
    pipeline = RAGPipeline()

    precisions, groundedness_scores, latencies = [], [], []

    for item in eval_set:
        query = item["query"]
        relevant_ids = item.get("relevant_chunk_ids", [])

        passages = pipeline.retriever.retrieve(query, top_k=args.top_k)
        retrieved_ids = [p.chunk_id for p in passages]
        precisions.append(precision_at_k(retrieved_ids, relevant_ids, k=args.top_k))

        result = pipeline.answer(query, user_id="eval_runner", role="auditor", top_k=args.top_k)
        groundedness_scores.append(result.groundedness)
        latencies.append(result.latency_ms)

    n = len(eval_set) or 1
    print("=== Evaluation Report ===")
    print(f"Queries evaluated:       {len(eval_set)}")
    print(f"Retrieval Precision@{args.top_k}:  {sum(precisions) / n:.1%}  (target: >= 90%)")
    print(f"Answer Groundedness:      {sum(groundedness_scores) / n:.1%}  (target: >= 85%)")
    print(f"Avg latency:              {sum(latencies) / n:.0f} ms  (target: < 10000 ms)")


if __name__ == "__main__":
    main()
