# LoRA: Low-Rank Adaptation

Fine-tuning a large language model by updating every parameter (full fine-tuning) is expensive: it requires storing optimizer state for billions of parameters, and produces a full copy of the model for every task. LoRA (Low-Rank Adaptation) avoids this by freezing the original pretrained weights entirely and injecting small trainable matrices alongside them.

For a frozen weight matrix W (shape d x k), LoRA adds an update:

    W' = W + (alpha / r) * B @ A

where A has shape (r x k) and B has shape (d x r), and r (the "rank") is a small number - typically 4, 8, 16, or 32, far smaller than d or k. Only A and B are trained; W never changes. Because r is small, the number of trainable parameters drops by roughly two to three orders of magnitude compared to full fine-tuning, while empirically recovering most of the performance gain on the target task.

A few practical details that matter in implementation:

- **Initialization**: B is initialized to zero and A is initialized with a small random distribution (e.g. Kaiming uniform), so that B @ A = 0 at the start of training - the adapted model is identical to the base model before any training has happened.
- **Target modules**: LoRA is typically applied to the attention projection matrices (query and value projections most commonly, sometimes also key and output projections) and occasionally to the feed-forward layers. Applying it everywhere increases trainable parameters with diminishing returns.
- **Alpha and rank**: alpha is a scaling factor that controls how much influence the adapter has relative to its rank; a common heuristic is to set alpha equal to twice the rank, then tune from there.
- **Merging at inference**: after training, B @ A can be merged directly into W for zero-overhead inference, or kept separate to allow hot-swapping between multiple task-specific adapters on top of the same base model.

LoRA's main advantage over full fine-tuning isn't just compute - it's that the resulting adapter is tiny (often tens of megabytes versus tens of gigabytes for a full model checkpoint), making it practical to train, store, and swap many task-specific adapters cheaply on top of a single shared base model.