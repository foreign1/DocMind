"""
generate_training_data.py

Generates a supervised fine-tuning dataset (instruction -> response pairs)
grounded in the corpus, for the LoRA fine-tuning step.

Two modes:

--use-llm
    Production mode. Runs a list of question templates through the actual
    RAG pipeline (retrieval + a real LLM generator), so every training
    target is a real model-generated answer grounded in retrieved context -
    this is the "distill a big model's RAG-grounded answers into a small
    fine-tuned model" pattern described in
    corpus/05_decision_framework.md. Requires ANTHROPIC_API_KEY or
    OPENAI_API_KEY to be set.

(default)
    Offline mode. Uses a curated set of instruction/response pairs authored
    directly from the corpus — clean, correct target text for the LoRA
    training step, no API access required.

Output: data/train.jsonl, one {"instruction": ..., "response": ...} per line.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "rag"))

OUT_PATH = Path(__file__).parent.parent / "data" / "train.jsonl"

# Curated pairs (offline mode) - authored directly from the corpus so the
# small from-scratch model below has clean, correct text to learn from.
CURATED_PAIRS = [
    ("What is RAG?", "RAG combines a retrieval system with a generative model. It retrieves relevant passages from an external knowledge source and conditions the model's generation on that retrieved context, separating factual recall from language ability."),
    ("What are the four stages of a RAG pipeline?", "Ingestion, indexing, retrieval, and generation. Documents are chunked and embedded, then at query time the question is embedded, top-k similar chunks are retrieved, and the model generates an answer grounded in those chunks."),
    ("When should I use RAG instead of fine-tuning?", "Use RAG when knowledge changes frequently, when answers must be traceable to a source, or when the knowledge base is too large to memorize in model weights. Use fine-tuning when the problem is about behavior or style rather than facts."),
    ("What is hybrid retrieval?", "Hybrid retrieval combines a sparse lexical method like BM25 or TF-IDF with dense embeddings, catching both exact keyword matches and semantic matches. Pure dense retrieval often underperforms on rare tokens the embedding model hasn't seen often."),
    ("Why does re-ranking improve retrieval?", "A cheap first-pass retriever pulls a wide candidate set, then a cross-encoder re-ranker scores each candidate against the query directly. This models query-document interaction directly rather than comparing independently computed vectors, which is more accurate than a single retrieval pass."),
    ("What is LoRA?", "LoRA, Low-Rank Adaptation, freezes the original pretrained weights and injects small trainable low-rank matrices alongside them. Only these small matrices are trained, reducing trainable parameters by orders of magnitude compared to full fine-tuning."),
    ("How are the LoRA matrices A and B initialized?", "B is initialized to zero and A is initialized with a small random distribution, so that B times A equals zero at the start of training. This means the adapted model is identical to the base model before any training has happened."),
    ("Which layers is LoRA typically applied to?", "LoRA is typically applied to the attention projection matrices, most commonly the query and value projections, sometimes also key and output projections, and occasionally the feed-forward layers."),
    ("What is QLoRA?", "QLoRA extends LoRA by quantizing the frozen base model to 4-bit precision before training the adapters, dramatically reducing the GPU memory needed to fine-tune large models, since the frozen weights never need full precision."),
    ("What is NF4 quantization?", "4-bit NormalFloat, NF4, is a quantization data type designed for normally distributed weights, which is how neural network weights are typically distributed. It gives lower quantization error than standard 4-bit integer quantization at the same bit width."),
    ("What are paged optimizers in QLoRA?", "Paged optimizers handle GPU memory spikes during training by paging optimizer state to CPU memory automatically when GPU memory is nearly full, avoiding out-of-memory crashes during occasional spikes."),
    ("What size model can QLoRA fine-tune on a single GPU?", "QLoRA makes it possible to fine-tune a 7-8B parameter model on a single GPU with 16-24GB of VRAM, and a 65-70B model on a single 48GB GPU."),
    ("What should I try before fine-tuning a model?", "Try prompt engineering first: clearer instructions, few-shot examples, explicit output format, and chain-of-thought scaffolding solve a large share of quality issues at zero training cost with instant iteration speed."),
    ("What is knowledge distillation via synthetic data?", "It means using a strong general-purpose model with RAG to generate a labeled dataset of high-quality input-output pairs for a narrow task, then fine-tuning a smaller, cheaper model on that dataset so it inherits the larger model's quality on that narrow task without its cost or latency."),
    ("Why evaluate before changing a RAG or fine-tuning system?", "Without a held-out test set and a clear metric, it's impossible to tell whether a prompt change, a fine-tune, or a retrieval adjustment actually improved the system, or just shifted failures from one query pattern to another."),
    ("What is a common mistake when debugging a RAG system?", "Treating retrieval as solved and spending all tuning effort on the prompt or generation model. If the right chunk was never retrieved, no amount of prompt engineering can recover the missing fact, so retrieval should be evaluated in isolation first."),
]


def build_offline_dataset() -> list[dict]:
    return [{"instruction": q, "response": a} for q, a in CURATED_PAIRS]


def build_llm_dataset(questions: list[str]) -> list[dict]:
    from rag_pipeline import RagPipeline

    pipeline = RagPipeline()
    pairs = []
    for q in questions:
        result = pipeline.answer(q, return_debug=True)
        pairs.append({"instruction": q, "response": result["answer"]})
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-llm", action="store_true",
                         help="Generate pairs via the live RAG pipeline (requires an API key).")
    args = parser.parse_args()

    if args.use_llm:
        questions = [q for q, _ in CURATED_PAIRS]
        pairs = build_llm_dataset(questions)
        print(f"Generated {len(pairs)} pairs via live RAG pipeline.")
    else:
        pairs = build_offline_dataset()
        print(f"Built {len(pairs)} curated offline pairs (no API key required).")

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    print(f"Wrote training data to {OUT_PATH}")


if __name__ == "__main__":
    main()