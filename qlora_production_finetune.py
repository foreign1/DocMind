"""
qlora_production_finetune.py

Production QLoRA fine-tuning script for a 7-8B parameter LLM using the
Hugging Face + PEFT + bitsandbytes stack.

EXECUTION REQUIREMENTS — GPU REQUIRED:
    This script is written for and must be run on a machine with a CUDA GPU.
    Minimum specs:
        - Single GPU with 16+ GB VRAM  (e.g. T4/A10G on Colab/RunPod/AWS)
        - 16-24 GB VRAM handles 7-8B models (Mistral-7B, LLaMA-3-8B, Qwen-2-7B)
        - For 70B models: at least one 48GB A100

    Recommended free/cheap options:
        - Google Colab Pro (A100 / L4 / T4)
        - RunPod (A10G / A100 — ~$0.25-$1.50/hr)
        - AWS g4dn.xlarge (T4, 16GB VRAM)
        - Modal / Lightning.ai (free tier sufficient for 7B)

WHY THIS SCRIPT AND lora_from_scratch.py COEXIST:
    finetuning/lora_from_scratch.py implements the LoRA algorithm from scratch
    on a small model — every step inspectable, runs on any machine without GPU
    or API access. This script is the production complement: the correct
    HuggingFace + PEFT + bitsandbytes implementation against a real 7-8B LLM,
    ready to run on the GPU environment of your choice (Colab, RunPod, AWS).

USAGE:
    # 1. Install dependencies (once, on GPU machine):
    pip install torch transformers peft bitsandbytes accelerate datasets

    # 2. Authenticate with Hugging Face (needed for gated models like LLaMA):
    huggingface-cli login

    # 3. Run:
    python qlora_production_finetune.py \\
        --model mistralai/Mistral-7B-v0.3 \\
        --data ../data/train.jsonl \\
        --output_dir ../results/mistral-docmind-qlora \\
        --epochs 3

WHAT IT DOES:
    1. Loads a 7-8B base model quantized to 4-bit NF4 (QLoRA).
    2. Attaches trainable LoRA adapters to attention + FFN projections.
    3. Fine-tunes ONLY the adapters on the DocMind RAG/LoRA/QLoRA Q&A dataset.
    4. Saves the adapter weights (typically 20-80 MB vs 14+ GB for a full checkpoint).
    5. Optionally merges the adapter into the base for single-file deployment.

Design rationale mirrors corpus/05_decision_framework.md:
    Use the strong general-purpose base model as a teacher for domain Q&A,
    fine-tune a task-specific adapter that inherits that quality, then serve
    the merged model at lower cost than a RAG-augmented API call.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

# ---------------------------------------------------------------------------
# These imports require the GPU stack (torch+CUDA, bitsandbytes, peft).
# They are top-level so missing dependencies surface immediately with a clear
# error, rather than failing mid-run after checkpoint download.
# ---------------------------------------------------------------------------
try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        TrainingArguments,
        DataCollatorForSeq2Seq,
        Trainer,
    )
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from datasets import Dataset
except ImportError as exc:
    raise SystemExit(
        f"\nMissing dependency: {exc}\n"
        "Install with: pip install torch transformers peft bitsandbytes accelerate datasets\n"
        "This script requires a CUDA GPU. See the module docstring for environment options."
    ) from exc


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_prompt(instruction: str, response: str) -> str:
    """Alpaca-style prompt format. Consistent with the training data generator."""
    return (
        "### Instruction:\n"
        f"{instruction}\n\n"
        "### Response:\n"
        f"{response}"
    )


def tokenize_dataset(examples: list[dict], tokenizer, max_length: int = 512) -> Dataset:
    texts = [format_prompt(e["instruction"], e["response"]) for e in examples]

    tokenized = tokenizer(
        texts,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    # For causal LM, labels == input_ids (model learns to predict next token).
    # Mask padding tokens so they don't contribute to loss.
    labels = tokenized["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100
    tokenized["labels"] = labels

    return Dataset.from_dict({k: v.tolist() for k, v in tokenized.items()})


# ---------------------------------------------------------------------------
# 2. Model loading with 4-bit NF4 quantization (QLoRA)
# ---------------------------------------------------------------------------
def load_quantized_model(model_id: str):
    """
    Load the base model in 4-bit NF4 (QLoRA paper, Dettmers et al. 2023).

    Key QLoRA ingredients (see corpus/04_qlora_quantization.md):
        - NF4 dtype: optimal quantization for normally-distributed weights
        - double_quant: quantize the quantization constants themselves
        - compute_dtype=bfloat16: adapters stay in bfloat16 during forward/backward
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",           # NormalFloat4 — better than int4 for weights
        bnb_4bit_use_double_quant=True,       # double quantization: saves ~0.4 bits/param
        bnb_4bit_compute_dtype=torch.bfloat16,  # adapter computation in bfloat16
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",          # bitsandbytes + accelerate handle multi-GPU layout
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )

    # Required step: prepares the 4-bit model for gradient checkpointing + adapter training.
    # Casts layer norms to float32 and enables input gradient computation.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    return model, tokenizer


# ---------------------------------------------------------------------------
# 3. LoRA adapter configuration
# ---------------------------------------------------------------------------
def attach_lora_adapters(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """
    Inject trainable LoRA adapters into the attention projections.

    Target modules (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
    covers both attention and feed-forward layers for Mistral/LLaMA architectures.
    Narrowing to only q_proj + v_proj (classic LoRA) halves trainable params at
    some quality cost — valid trade-off for very data-limited fine-tunes.

    See corpus/03_lora_explained.md for the math behind rank, alpha, and initialization.
    """
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",  # attention projections
            "gate_proj", "up_proj", "down_proj",       # MLP (SwiGLU feed-forward)
        ],
        # B is init to zero, A is Kaiming uniform — same as lora_from_scratch.py
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
# 4. Training
# ---------------------------------------------------------------------------
def train(
    model_id: str,
    data_path: str,
    output_dir: str,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 2e-4,
    max_length: int = 512,
    lora_r: int = 16,
    lora_alpha: int = 32,
    merge_on_save: bool = False,
):
    print(f"\n{'='*60}")
    print(f"DocMind QLoRA fine-tune")
    print(f"  Base model : {model_id}")
    print(f"  Data       : {data_path}")
    print(f"  Output     : {output_dir}")
    print(f"  LoRA r={lora_r}, alpha={lora_alpha}")
    print(f"{'='*60}\n")

    # --- load data ---
    examples = load_jsonl(data_path)
    print(f"Loaded {len(examples)} training examples.")

    # --- load quantized model ---
    model, tokenizer = load_quantized_model(model_id)
    model = attach_lora_adapters(model, r=lora_r, alpha=lora_alpha)

    # --- tokenize ---
    dataset = tokenize_dataset(examples, tokenizer, max_length=max_length)
    print(f"Tokenized dataset: {len(dataset)} sequences of length {max_length}.")

    # --- training arguments ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,   # effective batch = batch_size * grad_accum
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=False,
        bf16=True,                      # bfloat16 matches the compute dtype of the quantized model
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        optim="paged_adamw_8bit",       # paged optimizer — handles GPU memory spikes (QLoRA paper)
        report_to="none",               # set to "wandb" to enable W&B logging
        gradient_checkpointing=True,    # trade compute for memory — essential for 7B+ on 16GB GPU
        dataloader_pin_memory=False,    # avoid pinned memory contention with bitsandbytes
    )

    # --- trainer ---
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    # --- save adapter ---
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nAdapter saved to: {output_dir}")
    print("Adapter size (MB):", sum(
        p.stat().st_size for p in Path(output_dir).rglob("*.bin")
    ) / 1e6, "MB")

    if merge_on_save:
        print("\nMerging adapter into base model weights for single-file deployment...")
        merged = model.merge_and_unload()
        merged_path = str(output_dir) + "_merged"
        merged.save_pretrained(merged_path)
        tokenizer.save_pretrained(merged_path)
        print(f"Merged model saved to: {merged_path}")
        print("(Merged model can be served directly — no PEFT dependency needed at inference time.)")


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tuning for DocMind (GPU required).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--model", default="mistralai/Mistral-7B-v0.3",
                        help="HuggingFace model ID for the base model.")
    parser.add_argument("--data", default="../data/train.jsonl",
                        help="Path to the training data JSONL file.")
    parser.add_argument("--output_dir", default="../results/qlora-adapter",
                        help="Directory to save the adapter weights.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps (effective batch = batch_size * grad_accum).")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--merge", action="store_true",
                        help="Merge adapter into base model after training for zero-overhead inference.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("\nWARNING: No CUDA GPU detected.")
        print("This script requires a GPU with 16+ GB VRAM.")
        print("See the module docstring for Colab/RunPod/AWS options.")
        print("For a CPU-runnable LoRA demo, see: finetuning/lora_from_scratch.py\n")
        raise SystemExit(1)

    train(
        model_id=args.model,
        data_path=args.data,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        merge_on_save=args.merge,
    )


if __name__ == "__main__":
    main()
