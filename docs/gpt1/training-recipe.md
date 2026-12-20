# Training recipe

## Pre-training settings

!!! note "From the paper"

    | Setting | Value |
    |---|---|
    | Optimizer | Adam |
    | Peak learning rate | 2.5 &times; 10<sup>&minus;4</sup> |
    | Warmup | Linear from 0 over the first 2,000 updates |
    | Decay | Cosine schedule down to 0 |
    | Batch | 64 sequences of 512 contiguous tokens (32,768 tokens per update) |
    | Epochs | 100 |
    | Dropout | 0.1 (embeddings, residuals, attention) |
    | Weight decay | Modified L2, w = 0.01, not on biases or gains |
    | Activation | GELU |
    | Hardware (OpenAI blog) | 8 GPUs for about 1 month |

<iframe class="viz-frame" src="../interactive/training.html" height="1060" loading="lazy" title="Gradient descent and the learning-rate schedule"></iframe>
<p class="viz-link"><a href="../interactive/training.html">Open the training visual in its own tab</a></p>

[Stage 5](../stages/stage5-small-gpt.md) tests warmup, cosine decay and dropout on our own 13.9M-parameter model, one at a time.

## One training step

1. Take a batch: 64 slices of 512 tokens from the books.
2. **Forward pass**: run them through the model, getting a next-token probability at every one of the 64 &times; 512 positions.
3. **Loss**: average \(-\log p\) of the real next token.
4. **Backward pass** (backpropagation): compute the gradient (slope) of the loss for every one of the 117M weights.
5. **Update**: Adam moves each weight a small step downhill, scaled by the current learning rate.
6. Repeat, a few million times.

## Why each piece is there

- **Adam**: keeps a running average of each weight's gradient and of its size, so every weight effectively gets its own step size. It works well on transformers with little tuning.
- **Warmup**: at the start, weights are random and Adam's running averages are empty, so early gradients are unreliable. Ramping the learning rate up over 2,000 steps avoids wrecking the model in its first minutes.
- **Cosine decay to 0**: big steps early to make fast progress, then smaller and smaller steps so the model can settle into a good minimum.
- **Large batches of contiguous text**: 32,768 tokens per step gives a stable gradient estimate, and keeping each 512-token slice contiguous is what lets the model learn long-range structure.

## Rough compute

!!! tip "Estimate"
    Compute is roughly \(6 \times \text{parameters} \times \text{tokens}\). With 117M parameters and roughly 1 billion tokens per epoch &times; 100 epochs, that's on the order of \(10^{19}\) to \(10^{20}\) operations. The uncertainty comes from the exact token count of BooksCorpus after BPE, which the paper doesn't state.

## Fine-tuning settings (for later)

!!! note "From the paper"
    Learning rate 6.25 &times; 10<sup>&minus;5</sup>, batch size 32, usually 3 epochs, linear decay with warmup over 0.2% of training, classifier dropout 0.1, and the language-modeling loss kept as a helper with weight &lambda; = 0.5.

The ablation found the helper loss helps on larger fine-tuning datasets but not smaller ones.
