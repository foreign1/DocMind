# QLoRA: Quantized Low-Rank Adaptation

QLoRA extends LoRA by quantizing the frozen base model to 4-bit precision before training the adapters, dramatically reducing the GPU memory needed to fine-tune large models. The key insight is that the base weights only need to be accurate enough to compute a forward and backward pass through frozen layers - they are never updated - so storing them at full 16-bit or 32-bit precision during training is wasteful.

Three techniques make QLoRA work without degrading quality compared to standard LoRA:

1. **4-bit NormalFloat (NF4) quantization**: a quantization data type designed for normally-distributed weights (which is how neural network weights are typically distributed), giving lower quantization error than standard 4-bit integer quantization at the same bit width.
2. **Double quantization**: the quantization constants themselves (the scaling factors used to map 4-bit values back to approximate full precision) are quantized again, saving additional memory with negligible quality impact.
3. **Paged optimizers**: GPU memory spikes during training (particularly from gradient checkpointing) are handled by paging optimizer state to CPU memory automatically when GPU memory is close to full, avoiding out-of-memory crashes during occasional spikes rather than requiring a permanently larger GPU.

In practice, QLoRA makes it possible to fine-tune a 7-8B parameter model on a single consumer or prosumer GPU with 16-24GB of VRAM, and a 65-70B model on a single 48GB GPU - configurations that would be impossible with full fine-tuning or even standard 16-bit LoRA, which still requires the full-precision base model resident in memory.

The trade-off is forward/backward pass compute overhead from on-the-fly dequantization, and a small but measurable quality gap on some benchmarks relative to a full-precision base with standard LoRA - in most applied settings this gap is within noise relative to dataset quality and training hyperparameters, but it is worth validating on held-out evaluation data rather than assuming the lower-precision result is interchangeable with full-precision results.