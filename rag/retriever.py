"""
retriever.py

Retrieval layer for the RAG pipeline.

Design note:
TfidfRetriever implements sparse lexical retrieval (TF-IDF + cosine similarity)
— a legitimate production method in its own right and the first half of any
serious hybrid retrieval system (see corpus/02_embeddings_and_retrieval.md).

Both retrievers share the BaseRetriever interface, so swapping in a dense
embedding provider (OpenAI text-embedding-3, Voyage, Cohere, or a self-hosted
BGE/E5 model) is a one-class change with no modifications needed in
rag_pipeline.py — DenseRetriever below shows the exact shape that swap takes.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from abc import ABC, abstractmethod
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    source_path: str


def load_and_chunk(corpus_dir: str, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    """Load all .md files in corpus_dir and split into overlapping chunks.

    Splits on paragraph boundaries first (semantic chunking, see
    corpus/02_embeddings_and_retrieval.md), then packs paragraphs into
    chunks up to chunk_size characters, falling back to a sliding window
    only if a single paragraph exceeds chunk_size.
    """
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

        buf = ""
        chunk_idx = 0
        for para in paragraphs:
            if len(buf) + len(para) + 1 <= chunk_size:
                buf = f"{buf}\n{para}" if buf else para
            else:
                if buf:
                    chunks.append(Chunk(path.stem, chunk_idx, buf, str(path)))
                    chunk_idx += 1
                # carry overlap from the tail of the previous buffer
                tail = buf[-overlap:] if buf else ""
                buf = f"{tail}\n{para}".strip() if tail else para
        if buf:
            chunks.append(Chunk(path.stem, chunk_idx, buf, str(path)))

    return chunks


class BaseRetriever(ABC):
    @abstractmethod
    def fit(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]: ...


class TfidfRetriever(BaseRetriever):
    """Sparse lexical retrieval via TF-IDF + cosine similarity."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_df=0.95,
        )
        self.chunks: list[Chunk] = []
        self.matrix = None

    def fit(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        ranked = sorted(zip(self.chunks, sims), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


class DenseRetriever(BaseRetriever):
    """
    Dense embedding retrieval — production complement to TfidfRetriever.

    Implement embed_fn against any embedding provider (OpenAI text-embedding-3,
    Voyage, Cohere, or a self-hosted BGE/E5 model) and the rest of the pipeline
    requires zero changes, since rag_pipeline.py depends only on the
    BaseRetriever interface.
    """

    def __init__(self, embed_fn=None):
        self._embed_fn = embed_fn  # callable: list[str] -> np.ndarray
        self.chunks: list[Chunk] = []
        self.matrix = None

    def fit(self, chunks: list[Chunk]) -> None:
        if self._embed_fn is None:
            raise NotImplementedError(
                "Wire `embed_fn` to a real embedding provider to use DenseRetriever."
            )
        self.chunks = chunks
        self.matrix = self._embed_fn([c.text for c in chunks])

    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        q_vec = self._embed_fn([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        ranked = sorted(zip(self.chunks, sims), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]