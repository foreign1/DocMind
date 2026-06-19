"""
eval_retrieval.py

Evaluates retrieval quality for the DocMind RAG pipeline using a
hand-labeled query set with known relevant documents.

Metrics:
    Recall@k   — fraction of queries where a relevant chunk appears in top-k results
    MRR        — Mean Reciprocal Rank (position of the first relevant result)
    Hit@1      — fraction of queries where top-1 result is relevant

Design note (see corpus/02_embeddings_and_retrieval.md):
    "A common engineering mistake is treating retrieval as a solved component
    and spending all tuning effort on the prompt or the generation model."
    This script exists precisely to avoid that mistake — retrieval is evaluated
    in isolation before trusting the full pipeline.

Usage:
    python eval_retrieval.py
    python eval_retrieval.py --top_k 6
    python eval_retrieval.py --corpus_dir corpus/
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "rag"))
from retriever import load_and_chunk, TfidfRetriever


# ---------------------------------------------------------------------------
# Hand-labeled evaluation set
# Each entry: (query, [list of relevant doc_id substrings])
# doc_id is the file stem, e.g. "01_rag_fundamentals"
# A result is considered relevant if its source path contains any listed substring.
# ---------------------------------------------------------------------------
LABELED_QUERIES: list[tuple[str, list[str]]] = [
    # RAG fundamentals
    ("What is Retrieval-Augmented Generation?",         ["01_rag_fundamentals"]),
    ("What are the four stages of a RAG pipeline?",     ["01_rag_fundamentals"]),
    ("When should I use RAG instead of fine-tuning?",   ["01_rag_fundamentals", "05_decision_framework"]),
    ("How does RAG ground generation in retrieved context?", ["01_rag_fundamentals"]),

    # Embeddings and retrieval quality
    ("What is hybrid retrieval?",                        ["02_embeddings_and_retrieval"]),
    ("How does re-ranking improve RAG?",                 ["02_embeddings_and_retrieval"]),
    ("Why does chunking strategy matter for retrieval?", ["02_embeddings_and_retrieval"]),
    ("What is query rewriting in RAG?",                  ["02_embeddings_and_retrieval"]),

    # LoRA
    ("What is LoRA and how does it work?",               ["03_lora_explained"]),
    ("How are LoRA matrices A and B initialized?",       ["03_lora_explained"]),
    ("What layers does LoRA target in a transformer?",   ["03_lora_explained"]),
    ("How does merging LoRA adapters work at inference?", ["03_lora_explained"]),

    # QLoRA
    ("What is QLoRA?",                                   ["04_qlora_quantization"]),
    ("What is NF4 quantization?",                        ["04_qlora_quantization"]),
    ("What are paged optimizers?",                       ["04_qlora_quantization"]),
    ("What GPU memory is needed for QLoRA?",             ["04_qlora_quantization"]),

    # Decision framework
    ("When should I fine-tune instead of using RAG?",    ["05_decision_framework"]),
    ("What is knowledge distillation via synthetic data?", ["05_decision_framework"]),
    ("Why evaluate before changing a RAG system?",       ["05_decision_framework"]),
    ("What is the right order: prompt engineering, RAG, or fine-tuning?", ["05_decision_framework"]),
]


def is_relevant(chunk, relevant_doc_ids: list[str]) -> bool:
    """Return True if the chunk's source doc matches any of the expected doc ids."""
    return any(rel in chunk.source_path for rel in relevant_doc_ids)


def evaluate(corpus_dir: str, top_k: int = 4) -> dict:
    chunks = load_and_chunk(corpus_dir)
    retriever = TfidfRetriever()
    retriever.fit(chunks)

    print(f"{'='*70}")
    print(f"DocMind Retrieval Evaluation  |  {len(chunks)} chunks  |  top_k={top_k}")
    print(f"{'='*70}")
    print(f"{'Query':<55} {'Hit@1':>5} {'Rel?':>5} {'Rank':>5}")
    print(f"{'-'*70}")

    n_queries = len(LABELED_QUERIES)
    recall_at_k_hits = 0
    hit_at_1_hits = 0
    reciprocal_ranks = []

    per_query_results = []

    for query, relevant_ids in LABELED_QUERIES:
        results = retriever.retrieve(query, top_k=top_k)

        # find rank of first relevant result (1-indexed, or None if not found)
        first_rel_rank = None
        for rank, (chunk, _score) in enumerate(results, start=1):
            if is_relevant(chunk, relevant_ids):
                first_rel_rank = rank
                break

        hit_k = first_rel_rank is not None
        hit_1 = first_rel_rank == 1

        recall_at_k_hits += int(hit_k)
        hit_at_1_hits += int(hit_1)
        reciprocal_ranks.append(1.0 / first_rel_rank if first_rel_rank else 0.0)

        rank_str = str(first_rel_rank) if first_rel_rank else "—"
        short_query = (query[:52] + "...") if len(query) > 52 else query
        print(f"  {short_query:<53} {'✓' if hit_1 else '✗':>5} {'✓' if hit_k else '✗':>5} {rank_str:>5}")

        per_query_results.append({
            "query": query,
            "relevant_doc_ids": relevant_ids,
            "hit@1": hit_1,
            f"recall@{top_k}": hit_k,
            "first_relevant_rank": first_rel_rank,
            "rr": reciprocal_ranks[-1],
            "top_results": [
                {"source": c.source_path, "score": float(s)}
                for c, s in results
            ],
        })

    recall_at_k = recall_at_k_hits / n_queries
    hit_at_1 = hit_at_1_hits / n_queries
    mrr = sum(reciprocal_ranks) / n_queries

    print(f"\n{'='*70}")
    print(f"RESULTS ({n_queries} queries)")
    print(f"  Hit@1      : {hit_at_1_hits}/{n_queries} = {hit_at_1:.1%}")
    print(f"  Recall@{top_k:<2}  : {recall_at_k_hits}/{n_queries} = {recall_at_k:.1%}")
    print(f"  MRR        : {mrr:.4f}")
    print(f"{'='*70}\n")

    return {
        "n_queries": n_queries,
        "top_k": top_k,
        "hit_at_1": hit_at_1,
        f"recall_at_{top_k}": recall_at_k,
        "mrr": mrr,
        "per_query": per_query_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate DocMind retrieval quality.")
    parser.add_argument("--corpus_dir", default="corpus",
                        help="Path to the corpus directory containing .md files.")
    parser.add_argument("--top_k", type=int, default=4,
                        help="Number of results to retrieve per query.")
    parser.add_argument("--save_json", type=str, default=None,
                        help="Optional path to save full results as JSON.")
    args = parser.parse_args()

    results = evaluate(args.corpus_dir, top_k=args.top_k)

    if args.save_json:
        import json
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Full results saved to: {args.save_json}")


if __name__ == "__main__":
    main()
