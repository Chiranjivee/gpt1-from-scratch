# Interactive lab

Each visual is a standalone HTML page in this folder. They need no install and no internet: open them from the published site, from `mkdocs serve`, or by double-clicking the file.

| Visual | What you can do | Used on |
|---|---|---|
| [Bigram table](bigram.html) | See which character follows which, replay training, sample text one character at a time | [Stage 0](../stages/stage0-bigram.md) |
| [Embeddings + a small network](embeddings-mlp.html) | Run the trained stage-1 model in the browser, compare 1, 3 and 8 characters of context, explore the embedding map | [Stage 1](../stages/stage1-embeddings-mlp.md), [Embeddings](../concepts/03-embeddings.md) |
| [One attention layer, live](single-attention.html) | Run the trained stage-2 attention head on your own text: scores, mask, weights, with and without position embeddings | [Stage 2](../stages/stage2-single-attention.md), [Attention](../concepts/04-attention.md) |
| [The transformer block, part by part](full-block.html) | Switch the parts of a block on one at a time and see the loss and the writing change; then run the finished 2-layer, 4-head model and watch its 8 heads | [Stage 3](../stages/stage3-full-block.md) |
| [Word pieces](bpe-tinystories.html) | Cut your own text with our trained BPE tokenizer at any vocabulary size from 81 to 4,096; then watch the trained model read a story token by token | [Stage 4](../stages/stage4-bpe-tinystories.md), [Tokenization](../concepts/02-tokenization.md) |
| [A small GPT and its training recipe](small-gpt.html) | Four training recipes on one 13.9M-parameter model: learning-rate schedules you can reshape, a dropout demo, and the stories each run writes | [Stage 5](../stages/stage5-small-gpt.md), [Training recipe](../gpt1/training-recipe.md) |
| [How long would GPT-1 take to train?](hardware-estimate.html) | Measured speed of the full GPT-1 on this laptop, cool and hot, and a training-time estimator for other hardware with every assumption adjustable | [Stage 6](../stages/stage6-gpt1-timing.md), [Training on my laptop](../scaling/my-hardware.md) |
| [Forward pass, step by step](forward-pass.html) | Follow the matrices from text to next-token probabilities, tiny model vs GPT-1 | [Architecture](../gpt1/architecture.md) |
| [BPE merge stepper](bpe.html) | Build a tokenizer one merge at a time and watch sequence length shrink | [Tokenization](../concepts/02-tokenization.md) |
| [Attention explorer](attention.html) | Pick a query word, switch heads, toggle the mask | [Attention](../concepts/04-attention.md) |
| [Model designer](scaler.html) | Change layers, width, heads, context and vocabulary; see parameters, memory and training time | [Roadmap](../roadmap.md), [Scaling](../scaling/tiny-to-gpt1.md) |
| [Training visual](training.html) | Gradient descent with different learning rates; GPT-1's warmup + cosine schedule | [Training recipe](../gpt1/training-recipe.md) |

## Forward pass

<iframe class="viz-frame" src="forward-pass.html" height="720" loading="lazy" title="Forward pass"></iframe>

## Ideas for future visuals

- A live attention map from our own trained stage-3 model, with several heads side by side.
- A loss-curve dashboard comparing all stages, read from training logs.
