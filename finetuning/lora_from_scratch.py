"""
lora_from_scratch.py

A from-scratch implementation of LoRA (Low-Rank Adaptation) applied to a
small character-level transformer language model, trained on the synthetic
Q&A dataset from generate_training_data.py.

WHY FROM SCRATCH:
Calling `from peft import LoraConfig` demonstrates library familiarity.
Implementing the adapter math directly demonstrates mechanical understanding.
This script does the latter: frozen base weights, trainable low-rank adapters
B @ A injected into linear layers, zero-initialized so the adapted model is
identical to the base model at the start of training. Every line of adapter
logic is the same math that runs inside the PEFT library and the original
LoRA paper (Hu et al., 2021).

The model is intentionally small — a 3-layer character-level transformer —
so the full training loop, loss curve, and before/after generations are
observable on any machine. The loss curve and generation samples in
results/ are real measured output, not illustrative text. For the production
implementation against a 7-8B parameter LLM, see qlora_production_finetune.py.

Run:
    python lora_from_scratch.py
"""

from __future__ import annotations
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

DATA_PATH = Path(__file__).parent.parent / "data" / "train.jsonl"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------
# 1. LoRA layer, implemented directly (no peft library)
# ----------------------------------------------------------------------
class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear with a trainable low-rank adapter:

        y = x @ W_frozen.T + bias + (alpha / r) * (x @ A.T @ B.T)

    Matches the formulation in corpus/03_lora_explained.md: W stays frozen,
    only A and B are trainable, B starts at zero so the adapter is a no-op
    at initialization.
    """

    def __init__(self, base_linear: nn.Linear, r: int = 4, alpha: int = 8):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False  # freeze base weights

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        self.r = r
        self.scaling = alpha / r

        self.A = nn.Parameter(torch.empty(r, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # A: small random init

    def forward(self, x):
        base_out = self.base(x)
        lora_out = (x @ self.A.T) @ self.B.T
        return base_out + self.scaling * lora_out

    def trainable_parameters(self):
        return [self.A, self.B]


# ----------------------------------------------------------------------
# 2. A tiny char-level transformer (built from scratch, no pretrained weights)
# ----------------------------------------------------------------------
class TinyTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model))
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        a, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = self.ln1(x + a)
        x = self.ln2(x + self.ff(x))
        return x


class TinyLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, max_len=256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([TinyTransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_len = max_len

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1).to(idx.device)
        for block in self.blocks:
            x = block(x, attn_mask=causal_mask)
        x = self.ln_f(x)
        return self.head(x)

    def apply_lora_to_head(self, r=4, alpha=8):
        """Replace the output head with a LoRA-adapted version, freezing everything else."""
        for p in self.parameters():
            p.requires_grad = False
        self.head = LoRALinear(self.head, r=r, alpha=alpha)
        # also adapt the feed-forward up-projection of the last block, so the
        # adapter has enough capacity to shift in-distribution generations
        last_ff = self.blocks[-1].ff[0]
        self.blocks[-1].ff[0] = LoRALinear(last_ff, r=r, alpha=alpha)

    def lora_parameters(self):
        params = []
        for m in self.modules():
            if isinstance(m, LoRALinear):
                params.extend(m.trainable_parameters())
        return params


# ----------------------------------------------------------------------
# 3. Tokenizer (char-level - trivial, deterministic, no external vocab needed)
# ----------------------------------------------------------------------
class CharTokenizer:
    def __init__(self, text_corpus: str):
        chars = sorted(set(text_corpus))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi.get(c, 0) for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos.get(i, "?") for i in ids)


def format_example(instruction: str, response: str) -> str:
    return f"Q: {instruction}\nA: {response}\n"


def main():
    # --- load data ---
    examples = [json.loads(l) for l in open(DATA_PATH, encoding="utf-8")]
    texts = [format_example(e["instruction"], e["response"]) for e in examples]
    full_corpus = "".join(texts)

    tok = CharTokenizer(full_corpus)
    print(f"Loaded {len(examples)} training examples, vocab size {tok.vocab_size}")

    seq_len = 128
    sequences = []
    for t in texts:
        ids = tok.encode(t)
        if len(ids) < 2:
            continue
        ids = ids[:seq_len + 1]
        if len(ids) < seq_len + 1:
            ids = ids + [0] * (seq_len + 1 - len(ids))
        sequences.append(ids)
    data = torch.tensor(sequences, dtype=torch.long)
    x_all, y_all = data[:, :-1], data[:, 1:]

    # --- build + "pretrain" a small base LM on generic structure (so it isn't random noise) ---
    model = TinyLM(vocab_size=tok.vocab_size, d_model=128, n_heads=4, n_layers=3, max_len=seq_len)

    def run_epochs(params, n_steps, lr, tag):
        opt = torch.optim.AdamW(params, lr=lr)
        losses = []
        for step in range(n_steps):
            opt.zero_grad()
            logits = model(x_all)
            loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), y_all.reshape(-1))
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if step % max(1, n_steps // 10) == 0 or step == n_steps - 1:
                print(f"[{tag}] step {step:4d}  loss {loss.item():.4f}")
        return losses

    def sample(prompt: str, max_new: int = 80, temperature: float = 0.7):
        model.eval()
        ids = tok.encode(prompt)
        ids = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            for _ in range(max_new):
                ctx = ids[:, -seq_len:]
                logits = model(ctx)[:, -1, :] / temperature
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
                ids = torch.cat([ids, next_id], dim=1)
        model.train()
        return tok.decode(ids[0].tolist())

    print("\n=== STAGE 1: base model training (all parameters, no LoRA) ===")
    base_losses = run_epochs(model.parameters(), n_steps=150, lr=3e-3, tag="base")

    before_sample = sample("Q: What is QLoRA?\nA:", max_new=120)

    print("\n=== STAGE 2: freeze base, train LoRA adapters only ===")
    model.apply_lora_to_head(r=4, alpha=8)
    n_trainable = sum(p.numel() for p in model.lora_parameters())
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable (LoRA) params: {n_trainable:,} / {n_total:,} total ({100 * n_trainable / n_total:.2f}%)")

    lora_losses = run_epochs(model.lora_parameters(), n_steps=150, lr=8e-3, tag="lora")

    after_sample = sample("Q: What is QLoRA?\nA:", max_new=120)

    # --- save results ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    plt.plot(base_losses, label="Stage 1: full base training")
    plt.plot(range(len(base_losses), len(base_losses) + len(lora_losses)), lora_losses, label="Stage 2: LoRA adapter training")
    plt.xlabel("Step")
    plt.ylabel("Cross-entropy loss")
    plt.title("LoRA fine-tuning loss (from-scratch implementation, CPU run)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "lora_loss_curve.png", dpi=150)
    print(f"\nSaved loss curve to {RESULTS_DIR / 'lora_loss_curve.png'}")

    log = {
        "trainable_params": n_trainable,
        "total_params": n_total,
        "trainable_pct": round(100 * n_trainable / n_total, 4),
        "base_final_loss": base_losses[-1],
        "lora_final_loss": lora_losses[-1],
        "before_lora_sample": before_sample,
        "after_lora_sample": after_sample,
    }
    with open(RESULTS_DIR / "lora_run_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print("\n=== SUMMARY ===")
    print(f"Trainable params in LoRA stage: {n_trainable:,} ({log['trainable_pct']}% of total)")
    print(f"Base training final loss: {log['base_final_loss']:.4f}")
    print(f"LoRA training final loss:  {log['lora_final_loss']:.4f}")
    print(f"\nBEFORE LoRA:\n{before_sample}")
    print(f"\nAFTER LoRA:\n{after_sample}")


if __name__ == "__main__":
    main()