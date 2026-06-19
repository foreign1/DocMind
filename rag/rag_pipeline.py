"""
rag_pipeline.py

Orchestrates retrieval + generation into a single callable pipeline.
Run directly for a quick interactive demo:

    python rag_pipeline.py "What is the difference between LoRA and QLoRA?"
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retriever import load_and_chunk, TfidfRetriever
from generator import get_generator

CORPUS_DIR = str(Path(__file__).parent.parent / "corpus")


class RagPipeline:
    def __init__(self, corpus_dir: str = CORPUS_DIR, top_k: int = 4):
        self.top_k = top_k
        self.retriever = TfidfRetriever()
        chunks = load_and_chunk(corpus_dir)
        self.retriever.fit(chunks)
        self.generator = get_generator()
        print(f"[RagPipeline] indexed {len(chunks)} chunks from {corpus_dir}")

    def answer(self, query: str, return_debug: bool = False):
        results = self.retriever.retrieve(query, top_k=self.top_k)
        context = "\n\n---\n\n".join(
            f"[source: {c.source_path}, chunk {c.chunk_id}]\n{c.text}" for c, _ in results
        )
        answer = self.generator.generate(query, context)

        if return_debug:
            return {
                "query": query,
                "answer": answer,
                "retrieved": [
                    {"source": c.source_path, "chunk_id": c.chunk_id, "score": float(score), "text": c.text}
                    for c, score in results
                ],
                "generator": type(self.generator).__name__,
            }
        return answer


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "What is the difference between LoRA and QLoRA?"
    pipeline = RagPipeline()
    result = pipeline.answer(query, return_debug=True)

    print("\n" + "=" * 70)
    print(f"QUERY: {result['query']}")
    print(f"GENERATOR: {result['generator']}")
    print("=" * 70)
    print("\nTOP RETRIEVED CHUNKS:")
    for r in result["retrieved"]:
        print(f"  - {r['source']} (chunk {r['chunk_id']}, score={r['score']:.4f})")
    print("\nANSWER:\n" + result["answer"])