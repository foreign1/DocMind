"""
generator.py

Generation layer for the RAG pipeline. Abstracts over LLM providers so the
pipeline isn't locked to one vendor, and degrades gracefully to an extractive
fallback when no API key is present — keeping the retrieval pipeline runnable
end-to-end in any environment.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import os


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, query: str, context: str) -> str: ...


PROMPT_TEMPLATE = """You are a precise technical assistant. Answer the question using ONLY the
context below. If the context does not contain the answer, say so explicitly
rather than guessing.

Context:
{context}

Question: {query}

Answer:"""


class AnthropicGenerator(BaseGenerator):
    """Generation via the Anthropic API (Claude). Requires ANTHROPIC_API_KEY."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")

    def generate(self, query: str, context: str) -> str:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set.")
        import anthropic  # imported lazily so the package is only required if this path is used

        client = anthropic.Anthropic(api_key=self.api_key)
        prompt = PROMPT_TEMPLATE.format(context=context, query=query)
        resp = client.messages.create(
            model=self.model,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text


class OpenAIGenerator(BaseGenerator):
    """Generation via the OpenAI API. Requires OPENAI_API_KEY."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.api_key = os.environ.get("OPENAI_API_KEY")

    def generate(self, query: str, context: str) -> str:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set.")
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        prompt = PROMPT_TEMPLATE.format(context=context, query=query)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
        )
        return resp.choices[0].message.content


class ExtractiveFallbackGenerator(BaseGenerator):
    """
    No-API-key fallback: returns the most relevant sentences from retrieved
    context directly, with no paraphrasing. Keeps the full pipeline runnable
    without an external API call — useful for offline demos and CI.
    Output is clearly labeled so it is never mistaken for the production path.
    """

    def generate(self, query: str, context: str) -> str:
        import re

        sentences = re.split(r"(?<=[.!?])\s+", context.replace("\n", " "))
        query_terms = set(w.lower() for w in re.findall(r"\w+", query) if len(w) > 2)

        scored = []
        for s in sentences:
            s_terms = set(w.lower() for w in re.findall(r"\w+", s))
            overlap = len(query_terms & s_terms)
            if overlap:
                scored.append((overlap, s.strip()))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_sentences = [s for _, s in scored[:3]] or sentences[:2]

        return (
            "[extractive fallback - no LLM API key configured]\n"
            + " ".join(top_sentences)
        )


def get_generator() -> BaseGenerator:
    """Pick the best available generator based on configured credentials."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicGenerator()
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIGenerator()
    return ExtractiveFallbackGenerator()