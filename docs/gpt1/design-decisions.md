# Design decisions: why GPT-1 looks the way it does

The paper states its settings but rarely explains them. This page lists each decision, what the paper says, and the most likely reasoning.

## Summary

| Decision | GPT-1 choice | Alternative at the time | Most likely reason |
|---|---|---|---|
| Model family | Transformer | LSTM (used by ELMo, ULMFiT) | Better at long-range dependencies; trains in parallel. The paper's own ablation confirms it. |
| Which half of the Transformer | Decoder only, masked | Full encoder-decoder | Next-token prediction needs nothing else |
| Depth | 12 layers | 6 in the original Transformer | Scale up within a compute budget |
| Width | 768 | 512 in the original Transformer | Same |
| Heads | 12 &times; 64 | 8 &times; 64 | Kept 64 numbers per head |
| Feed-forward | 3,072 (4&times;) | 2,048 (4&times;) | Kept the 4&times; ratio |
| Context | 512 tokens | | Long enough for paragraphs; attention cost grows as the square |
| Positions | Learned | Sine waves | Simple; worked as well |
| Activation | GELU | ReLU | Smoother; newer results suggested it helped |
| Tokenizer | BPE, 40,000 merges | Words or characters | Handles rare words with a moderate vocabulary |
| Data | BooksCorpus | 1B Word Benchmark | Long, contiguous text (stated in the paper) |

## The big one: Transformer over LSTM

!!! note "From the paper"
    Replacing the Transformer with a single-layer, 2048-unit LSTM (keeping everything else) dropped the average score by 5.6 points (74.7 to 69.1). The LSTM only won on one dataset (MRPC). The authors also saw the Transformer's zero-shot abilities improve more steadily during pre-training, and credit its structure ("inductive bias") for transferring better.

## Why 12 layers, 768 wide, 12 heads?

!!! tip "Interpretation"
    The paper gives no justification, so this is reconstruction. The original Transformer "base" model (2017) had 6 layers, width 512, 8 heads and a 2,048 feed-forward layer. GPT-1:

    - **doubled the depth** (6 &rarr; 12),
    - **grew the width by 1.5&times;** (512 &rarr; 768),
    - **kept every head at 64 numbers** (768 / 12),
    - **kept the feed-forward ratio at 4&times;** (3,072).

    The overall size was most likely set by the budget: about a month on 8 GPUs. Within a budget, researchers usually grow depth and width together, because very deep and thin or very wide and shallow models use parameters less well. Keeping per-head size and FFN ratio fixed meant reusing settings already known to train well.

    This shape became a standard: BERT-base (late 2018) used exactly the same 12 / 768 / 12 shape, partly so it could be compared fairly with GPT-1, and GPT-2 small kept it too.

## Does depth actually help?

!!! note "From the paper"
    The authors fine-tuned while transferring different numbers of pre-trained layers. Transferring the embeddings helped, and **each additional transformer layer helped further**, with full transfer giving up to 9% on MultiNLI. So every layer was carrying useful knowledge, not just the first few.

This is one of the experiments worth repeating with our own small models: train a 6-layer model, then fine-tune using only the first 0, 2, 4 or 6 layers.

## Why 512 tokens of context?

!!! tip "Interpretation"
    The attention score table grows with the square of the context, so memory per layer roughly quadruples each time it doubles. 512 tokens is about one to two pages of a book: enough to learn dependencies across paragraphs, which was the point of choosing BooksCorpus. GPT-2 doubled it to 1,024 a year later as hardware allowed.

## What GPT-2 changed (and what that says about GPT-1)

| GPT-1 (2018) | GPT-2 (2019) | Lesson |
|---|---|---|
| LayerNorm after each sub-layer | LayerNorm before each sub-layer, plus one at the end | Pre-LN trains more stably as models get deeper |
| 512 context | 1,024 | More context once memory allowed |
| 40K BPE on cleaned text | 50,257 byte-level BPE | Byte-level BPE can encode any text, no "unknown" tokens |
| One shape (117M) | Four sizes up to 1.5B | Same design keeps improving with scale |
