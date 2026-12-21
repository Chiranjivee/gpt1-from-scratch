# Learning roadmap: from a word counter to GPT-1

Each stage adds **one idea** to the previous one, so when something improves (or breaks) you know exactly why. Stages 0 to 5 train on a laptop GPU in seconds to minutes. Stage 6 does not train: it builds the full GPT-1 model, measures its speed for a few steps, and estimates the training time on different hardware.

<iframe class="viz-frame" src="interactive/scaler.html" height="1080" loading="lazy" title="Model designer"></iframe>
<p class="viz-link"><a href="interactive/scaler.html">Open the model designer in its own tab</a> and click the stage buttons to see each one.</p>

| Stage | What's new | Shape | Parameters | Data | Question it answers |
|---|---|---|---|---|---|
| [0. Bigram](stages/stage0-bigram.md) | Next-token prediction, loss, sampling | a 65 &times; 65 table | 4K | Tiny Shakespeare (characters) | What does "predict the next token" mean? |
| [1. Embeddings + MLP](stages/stage1-embeddings-mlp.md) | Learned vectors instead of counts | d = 32, hidden 64, 3 previous characters (also 1 and 8) | 12.5K | Tiny Shakespeare | Why turn tokens into vectors? |
| [2. One attention layer](stages/stage2-single-attention.md) | Q, K, V, masking, softmax, position embeddings | 1 attention layer only, d = 64, 1 head, context 128 | 29K | Tiny Shakespeare | How does a token pick what to look at? |
| [3. Full transformer blocks](stages/stage3-full-block.md) | Multi-head, feed-forward, residual, LayerNorm | 2 layers, d = 64, 4 heads, context 128 | 117K | Tiny Shakespeare | Why does a block have all these parts? |
| [4. Real tokenizer](stages/stage4-bpe-tinystories.md) | BPE tokens, bigger dataset | 4 layers, d = 128, 4 heads, context 256, vocab 4,096 | 1.35M | TinyStories | What changes when tokens are word pieces? |
| [5. Small GPT](stages/stage5-small-gpt.md) | Depth and width scaling, LR schedule, dropout | 6 layers, d = 384, 6 heads, context 256, vocab 8,192 | 13.9M | TinyStories | What do more layers and width buy? |
| [6. GPT-1 configuration, timed not trained](stages/stage6-gpt1-timing.md) | The full model built in code and timed for a few steps; training-time estimates for different hardware | 12 layers, d = 768, 12 heads, context 512, vocab 40,478 | 116.5M | none (timing only) | How long would GPT-1 take on this laptop, and on a Mac Studio (M5 Max, 128 GB)? |

Parameter counts for stages 3 to 6 come from the formula on the [architecture page](gpt1/architecture.md): \(L(12d^2 + 13d) + Vd + Cd + 2d\).

## What to measure at every stage

1. **Validation loss**: the average \(-\log p(\text{next token})\) on text the model never trained on. Lower is better. Watch for the gap between training and validation loss (overfitting).
2. **Samples**: generate text every few hundred steps and keep a few in the [research log](research-log.md). Seeing words appear out of noise is the best intuition builder there is.
3. **Attention maps**: from stage 2 on, plot which tokens each head attends to and compare with the [attention explorer](interactive/attention.html).
4. **Cost**: tokens per second and GPU memory, to check the estimates on [Training on my laptop](scaling/my-hardware.md).

## The rule for growing a model

Change **one** thing at a time and write down what happened. The order that teaches the most:

1. More data before a bigger model (a bigger model on tiny data just memorises it).
2. Depth and width together, keeping each head at 64 numbers and the feed-forward layer at 4&times; the width (the GPT-1 ratios).
3. Then context length, which costs memory with the square of its size in attention.
