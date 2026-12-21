# GPT-1 from scratch

A visual research wiki. The goal: train a **small model that works the same way as GPT-1**, then understand every step needed to grow it into GPT-1 itself: the design decisions, the dataset decisions, how each layer is built, what the weights are, and why the numbers are what they are.

!!! abstract "GPT-1 in one paragraph"
    GPT-1 (OpenAI, June 2018) is a 12-layer, decoder-only Transformer with 768-number vectors, 12 attention heads and about **117 million parameters**. It was pre-trained to predict the next token on BooksCorpus (about 7,000 unpublished books), then fine-tuned on specific tasks. Its main idea, pre-train a big language model on plain text and then adapt it, is the recipe every GPT since has followed.

## Start here

<div class="grid cards" markdown>

- **[Learning roadmap](roadmap.md)**: seven stages, from a word-pair counter to the full GPT-1 configuration.
- **[Stage 0: bigram model](stages/stage0-bigram.md)**: the first working model, a 65 &times; 65 table trained on Shakespeare.
- **[Stage 1: embeddings + MLP](stages/stage1-embeddings-mlp.md)**: learned vectors and a small network that reads 3 characters.
- **[Stage 2: one attention layer](stages/stage2-single-attention.md)**: a real trained attention head you can run on your own text.
- **[Stage 3: the full transformer block](stages/stage3-full-block.md)**: residual, feed-forward, LayerNorm, heads and layers added one at a time, each one measured.
- **[Stage 4: word pieces and TinyStories](stages/stage4-bpe-tinystories.md)**: a BPE tokenizer written from scratch, and the same model trained on characters and on word pieces.
- **[Stage 5: a small GPT](stages/stage5-small-gpt.md)**: 13.9 million parameters, trained four ways to show what warmup, learning-rate decay and dropout each do.
- **[Stage 6: GPT-1, timed not trained](stages/stage6-gpt1-timing.md)**: the full 116.5M-parameter model built and timed on the laptop, and how long training would take here, on a Mac Studio and on bigger GPUs.
- **[Interactive lab](interactive/index.md)**: tokenizer, attention, forward pass, model designer and training visuals.
- **[GPT-1 architecture](gpt1/architecture.md)**: every matrix and its parameter count.
- **[Design decisions](gpt1/design-decisions.md)**: why 12 layers, 768 wide, 512 tokens, 40,000 merges.

</div>

## How to read this wiki

Pages separate two kinds of statement, because the GPT-1 paper explains *what* was done far more often than *why*:

!!! note "From the paper"
    Facts stated in the GPT-1 paper or other primary sources. These are listed in [Sources](reference/sources.md).

!!! tip "Interpretation"
    Our best explanation of a choice the authors didn't justify, based on the research of the time and later work. Treat these as reasoned guesses.

## The model at a glance

<iframe class="viz-frame" src="interactive/forward-pass.html" height="720" loading="lazy" title="One forward pass through GPT-1"></iframe>
<p class="viz-link"><a href="interactive/forward-pass.html">Open the forward-pass walkthrough in its own tab</a></p>

| Setting | GPT-1 value |
|---|---|
| Layers | 12 |
| Width (hidden size) | 768 |
| Attention heads | 12 (64 numbers each) |
| Feed-forward inner size | 3,072 |
| Context length | 512 tokens |
| Vocabulary | 40,478 tokens (40,000 BPE merges) |
| Parameters | about 117M |
| Training data | BooksCorpus, 7,000+ books |
| Training | 100 epochs, batches of 64 &times; 512 tokens, Adam at 2.5e-4 |
