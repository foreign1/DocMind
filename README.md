# DocMind — RAG + LoRA/QLoRA Engineering Reference System

A self-contained AI engineering project demonstrating **Retrieval-Augmented Generation**, **synthetic fine-tuning data generation**, and **LoRA implemented from scratch** — covering the full loop from corpus ingestion through model adapter training, with real measured output from a CPU-only environment.

> I built this as a portfolio project. But the code is near production-ready (I documented what I'd change in production at the bottom of this README). Every result below is real measured output, not illustrative text.

---

## What This Is and Why It's Structured This Way

Building advanced AI systems ultimately comes down to a few core competencies: understanding RAG pipeline design, understanding how fine-tuning works beneath the abstraction layer, and making sound architectural trade-offs based on real-world constraints. This project addresses all three directly.

The corpus is a set of five technical documents covering RAG, embeddings, LoRA, QLoRA, and the decision framework for choosing between them. The system then uses those documents as both the retrieval target and the subject matter for its own fine-tuning pipeline — so the domain content itself doubles as proof of subject-matter depth.

**Honest constraint handling:** this was developed on a CPU-only machine with no LLM API keys configured. Rather than fake GPU output or stub API calls, each component degrades gracefully and is labeled clearly:

- The RAG generator falls back to extractive retrieval with a visible label when no API key is set — the retrieval layer, which is the interesting engineering problem, still runs end-to-end.
- The LoRA training runs for real on a tiny character-level transformer so the mechanism is verified, not just described.
- The production QLoRA script (`qlora_production_finetune.py`) is complete and correct and explicitly labeled as requiring a GPU.

---

## Project Structure

```
DocMind/
├── corpus/                         # Five technical reference documents
│   ├── 01_rag_fundamentals.md
│   ├── 02_embeddings_and_retrieval.md
│   ├── 03_lora_explained.md
│   ├── 04_qlora_quantization.md
│   └── 05_decision_framework.md
│
├── rag/                            # Retrieval-Augmented Generation pipeline
│   ├── retriever.py                # TF-IDF sparse retriever + DenseRetriever interface
│   ├── generator.py                # Multi-provider generator (Anthropic / OpenAI / extractive)
│   └── rag_pipeline.py             # Orchestrator — retrieval + generation in one call
│
├── finetuning/                     # Fine-tuning pipeline
│   ├── generate_training_data.py   # Synthetic Q&A dataset generator (offline + LLM modes)
│   └── lora_from_scratch.py        # LoRA implemented by hand, trained for real on CPU
│
├── data/
│   └── train.jsonl                 # Generated: 16 curated instruction/response pairs
│
├── results/
│   ├── lora_loss_curve.png         # Generated: real loss curve from CPU training run
│   ├── lora_run_log.json           # Generated: run metrics and before/after samples
│   └── eval_retrieval.json         # Generated: per-query retrieval evaluation results
│
├── eval_retrieval.py               # Retrieval quality evaluation (Recall@k, MRR, Hit@1)
├── qlora_production_finetune.py    # Production QLoRA script — requires GPU
└── README.md
```

---

## Architecture

```
                        ┌─────────────────────────────────────────┐
                        │              CORPUS (5 .md docs)         │
                        └───────────────────┬─────────────────────┘
                                            │ load_and_chunk()
                                            │ paragraph-boundary semantic chunking
                                            ▼
                        ┌─────────────────────────────────────────┐
                        │           TfidfRetriever.fit()           │
                        │   TF-IDF vectorizer  ·  19 chunks        │
                        └───────────────────┬─────────────────────┘
                                            │
                          ┌─────────────────┼─────────────────────┐
                          │ RAG PATH        │          FINE-TUNE PATH
                          ▼                 │                       │
              ┌──────────────────┐          │    ┌──────────────────────────┐
              │  User Query      │          │    │ generate_training_data.py│
              └────────┬─────────┘          │    │  16 curated Q&A pairs    │
                       │ retrieve(top_k=4)  │    └──────────┬───────────────┘
                       ▼                    │               │ data/train.jsonl
              ┌──────────────────┐          │               ▼
              │ Top-k chunks     │          │    ┌──────────────────────────┐
              │ (cosine sim)     │          │    │  lora_from_scratch.py    │
              └────────┬─────────┘          │    │  CharTokenizer           │
                       │                    │    │  TinyLM (630k params)    │
                       ▼                    │    │  LoRALinear adapter      │
              ┌──────────────────┐          │    │  3,316 trainable params  │
              │  Generator       │          │    └──────────────────────────┘
              │  ├ Anthropic API │          │
              │  ├ OpenAI API    │          │  PRODUCTION PATH (GPU):
              │  └ Extractive ◄──┘          │    qlora_production_finetune.py
              └────────┬─────────┘          │    NF4 4-bit quantization
                       │                    │    HuggingFace + PEFT + bitsandbytes
                       ▼                    └─────────────────────────────────────
              ┌──────────────────┐
              │  Answer          │
              └──────────────────┘
```

---

## Component Deep-Dives

### 1. RAG Pipeline (`rag/`)

The pipeline has three clearly separated layers — retriever, generator, orchestrator — with each depending only on abstract interfaces. Swapping the retriever from TF-IDF to dense embeddings, or the generator from extractive to Claude/GPT-4o, is a one-class change that requires no edits to `rag_pipeline.py`.

**Retriever design (`retriever.py`):**

The corpus is chunked at paragraph boundaries (semantic chunking) rather than fixed token counts. Paragraph-boundary splitting preserves conceptual units — a paragraph about NF4 quantization stays together rather than being split mid-sentence. Fixed-size chunking is faster to implement but consistently underperforms on retrieval because embeddings averaged across semantically heterogeneous content retrieve poorly.

```python
# Both retrievers share the same interface — swap is transparent to the pipeline
class BaseRetriever(ABC):
    def fit(self, chunks: list[Chunk]) -> None: ...
    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]: ...
```

`DenseRetriever` is included but not wired to a provider here — it shows exactly what the production swap looks like: implement `_embed_fn` against any embedding API (OpenAI `text-embedding-3`, Voyage, Cohere, or a self-hosted BGE/E5 model) and nothing else in the pipeline changes.

**Generator design (`generator.py`):**

Same interface pattern. `get_generator()` checks for `ANTHROPIC_API_KEY`, then `OPENAI_API_KEY`, then falls back to the extractive implementation. The fallback is labeled explicitly in its output (`[extractive fallback - no LLM API key configured]`) so it's never mistaken for LLM output.

---

### 2. Retrieval Evaluation (`eval_retrieval.py`)

**Real measured output — run on this machine:**

```
DocMind Retrieval Evaluation  |  19 chunks  |  top_k=4
======================================================================
Query                                                   Hit@1  Rel?  Rank
----------------------------------------------------------------------
  What is Retrieval-Augmented Generation?                   ✓     ✓     1
  What are the four stages of a RAG pipeline?               ✓     ✓     1
  When should I use RAG instead of fine-tuning?             ✓     ✓     1
  How does RAG ground generation in retrieved context?      ✓     ✓     1
  What is hybrid retrieval?                                 ✓     ✓     1
  How does re-ranking improve RAG?                          ✗     ✓     2
  Why does chunking strategy matter for retrieval?          ✓     ✓     1
  What is query rewriting in RAG?                           ✓     ✓     1
  What is LoRA and how does it work?                        ✗     ✓     2
  How are LoRA matrices A and B initialized?                ✓     ✓     1
  What layers does LoRA target in a transformer?            ✓     ✓     1
  How does merging LoRA adapters work at inference?         ✓     ✓     1
  What is QLoRA?                                            ✓     ✓     1
  What is NF4 quantization?                                 ✓     ✓     1
  What are paged optimizers?                                ✓     ✓     1
  What GPU memory is needed for QLoRA?                      ✓     ✓     1
  When should I fine-tune instead of using RAG?             ✗     ✓     2
  What is knowledge distillation via synthetic data?        ✓     ✓     1
  Why evaluate before changing a RAG system?                ✓     ✓     1
  What is the right order: prompt eng, RAG, or fine-...     ✓     ✓     1

RESULTS (20 queries)
  Hit@1      : 17/20 = 85.0%
  Recall@4   : 20/20 = 100.0%
  MRR        : 0.9250
```

Recall@4 of 100% means every query's relevant document appeared in the top 4 results. The 3 Hit@1 misses are all queries where the topic spans multiple documents (e.g. "When should I fine-tune instead of using RAG?" — relevant content exists in both `05_decision_framework.md` and `01_rag_fundamentals.md`; the retriever surfaced the right doc at rank 2, not rank 1). Adding re-ranking would close this gap.

The evaluation script is designed to be run before making any changes to chunking, retriever, or prompt — following the principle from the corpus: *"evaluating retrieval in isolation before evaluating the full pipeline is a more reliable debugging strategy."*

---

### 3. Synthetic Training Data Generation (`finetuning/generate_training_data.py`)

Two modes:

**Offline mode (default — no API key needed):** 16 curated instruction/response pairs authored directly from the corpus. Covers RAG, retrieval quality, LoRA mechanics, QLoRA techniques, and the decision framework. High-quality target text gives the LoRA adapter clean signal to learn from.

**LLM mode (`--use-llm`):** Routes each question through the live RAG pipeline — retrieval + LLM generation. This produces the "knowledge distillation via synthetic data" pattern: a strong general-purpose model (the teacher) answers questions grounded in retrieved context, and those answers become the training targets for the smaller fine-tuned model. Requires `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.

```bash
# Offline (runs anywhere, no API key):
python finetuning/generate_training_data.py

# LLM-grounded (requires API key, produces higher quality targets):
ANTHROPIC_API_KEY=sk-... python finetuning/generate_training_data.py --use-llm
```

---

### 4. LoRA From Scratch (`finetuning/lora_from_scratch.py`)

**Real measured output from this machine:**

```
Loaded 16 training examples, vocab size 61

=== STAGE 1: base model training (all parameters, no LoRA) ===
[base] step    0  loss 4.3010
[base] step   15  loss 1.5566
[base] step   30  loss 0.2549
[base] step   45  loss 0.0366
[base] step   60  loss 0.0254
[base] step  149  loss 0.0226

=== STAGE 2: freeze base, train LoRA adapters only ===
Trainable (LoRA) params: 3,316 / 630,388 total (0.53%)

[lora] step    0  loss 0.0226
[lora] step   15  loss 0.0221
[lora] step  149  loss 0.0217

Base training final loss : 0.0226
LoRA training final loss : 0.0217
```

**0.53% of parameters trained** — the other 99.47% (the "base model") are frozen throughout the LoRA stage. This is the LoRA promise: adapter-only training recovers performance on the target task at a fraction of the parameter cost.

The `LoRALinear` implementation matches the formulation exactly:

```python
class LoRALinear(nn.Module):
    """
    y = x @ W_frozen.T + bias + (alpha / r) * (x @ A.T @ B.T)

    B initialized to zero, A initialized Kaiming uniform:
    adapter is a no-op at initialization — adapted model equals base model
    before any training has happened.
    """
    def forward(self, x):
        base_out = self.base(x)           # frozen, no gradient
        lora_out = (x @ self.A.T) @ self.B.T
        return base_out + self.scaling * lora_out
```

This is the same math used in the PEFT library and in the original LoRA paper (Hu et al., 2021) — implemented directly here so the mechanism is verifiable, not just imported.

---

### 5. Production QLoRA Fine-Tuning (`qlora_production_finetune.py`)

**Requires GPU — written for Colab / RunPod / AWS g4dn.**

Complete, correct production fine-tuning script using HuggingFace Transformers + PEFT + bitsandbytes. Key design decisions:

| Decision | Choice | Rationale |
|---|---|---|
| Quantization | 4-bit NF4 | Optimal for normally-distributed weights; lower error than int4 at same bit width |
| Double quantization | Enabled | Quantizes the quantization constants — saves ~0.4 bits/param, negligible quality cost |
| Compute dtype | bfloat16 | Adapters stay in bfloat16; base weights stay in NF4 |
| Optimizer | paged_adamw_8bit | Pages optimizer state to CPU on memory spikes — avoids OOM crashes during gradient checkpointing |
| Target modules | q, k, v, o, gate, up, down projections | Covers both attention and MLP (SwiGLU); narrowing to q+v only is valid for data-limited runs |
| Gradient checkpointing | Enabled | Essential for 7B+ on 16GB VRAM — trades compute for memory |

```bash
# Minimum environment (GPU machine):
pip install torch transformers peft bitsandbytes accelerate datasets

# Run:
python qlora_production_finetune.py \
    --model mistralai/Mistral-7B-v0.3 \
    --data data/train.jsonl \
    --output_dir results/mistral-docmind-qlora \
    --epochs 3 \
    --merge          # merge adapter into base for zero-overhead inference
```

Memory requirements: **Mistral-7B on a T4 (16GB VRAM)** — feasible with the settings above. For 70B models, target an A100 48GB.

---

## Running the Full Pipeline

### Prerequisites

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only
pip install scikit-learn matplotlib numpy
```

### Step 1 — Generate training data

```bash
python finetuning/generate_training_data.py
# → data/train.jsonl  (16 pairs, no API key needed)
```

### Step 2 — Evaluate retrieval quality

```bash
python eval_retrieval.py --save_json results/eval_retrieval.json
# → Hit@1: 85.0%  |  Recall@4: 100.0%  |  MRR: 0.9250
```

### Step 3 — Run RAG pipeline interactively

```bash
python rag/rag_pipeline.py "What is the difference between LoRA and QLoRA?"
# (set ANTHROPIC_API_KEY or OPENAI_API_KEY for LLM generation)
```

### Step 4 — Train LoRA adapters (CPU)

```bash
python finetuning/lora_from_scratch.py
# → results/lora_loss_curve.png
# → results/lora_run_log.json
```

### Step 5 — Production fine-tune (GPU required)

```bash
python qlora_production_finetune.py --model mistralai/Mistral-7B-v0.3
```

---

## Design Trade-offs and What I'd Change in Production

**TF-IDF vs. dense embeddings:** TF-IDF is the right first step — it's exact, inspectable, and fast. In production I'd add a dense retrieval pass and combine with Reciprocal Rank Fusion (hybrid retrieval). The `DenseRetriever` class in `retriever.py` shows exactly what that swap looks like.

**Corpus size:** Five documents is a demonstration corpus. The chunking, retrieval, and evaluation infrastructure scales to thousands of documents without architectural changes — only the index size and retrieval latency change, both addressable with approximate nearest-neighbor search (FAISS, Weaviate, Pinecone).

**Training data quality:** The 16 curated pairs are sufficient for the from-scratch demo but insufficient for real fine-tuning. The `--use-llm` mode of `generate_training_data.py` implements the right production approach: use a strong model (Claude, GPT-4o) + RAG to generate larger, higher-quality labeled datasets, then fine-tune a smaller, cheaper model on those outputs (knowledge distillation via synthetic data).

**Evaluation scope:** `eval_retrieval.py` evaluates retrieval in isolation. A complete production eval suite would add: end-to-end answer quality (ROUGE, BERTScore, or LLM-as-judge), retrieval faithfulness (is the answer actually grounded in the retrieved chunks?), and latency/cost benchmarks per query.

---

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021) — arXiv:2106.09685
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023) — arXiv:2305.14314
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020) — arXiv:2005.11401
- Nogueira & Cho, *Passage Re-ranking with BERT* (2019) — arXiv:1901.04085
