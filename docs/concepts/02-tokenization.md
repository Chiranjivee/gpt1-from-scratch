# 2. Tokenization: cutting text into pieces

A model can't read letters; it reads numbers. The tokenizer decides what the pieces are and gives each one an id.

## Three options

| Approach | Vocabulary | Sequence length | Problem |
|---|---|---|---|
| Characters | about 100 | very long | The model spends its context and compute spelling things out |
| Whole words | hundreds of thousands | short | Rare and new words become "unknown"; the embedding table is huge |
| **Sub-words (BPE)** | 10K to 100K | medium | A compromise: common words are one token, rare words are a few pieces |

## Byte-pair encoding (BPE)

Start from single characters. Count every pair of neighbouring symbols across the training text, merge the most common pair into a new symbol, and repeat. After enough merges, frequent words like "the" are single tokens, while a rare word like "unfathomable" breaks into pieces like "un", "fath", "om", "able".

<iframe class="viz-frame" src="../interactive/bpe.html" height="980" loading="lazy" title="BPE merge stepper"></iframe>
<p class="viz-link"><a href="../interactive/bpe.html">Open the BPE stepper in its own tab</a></p>

The stepper uses a toy text. [Stage 4](../stages/stage4-bpe-tinystories.md) trains a real BPE tokenizer on 100 MB of stories, and its [word pieces visual](../interactive/bpe-tinystories.html) cuts any text you type with the merges it learned.

!!! note "From the paper"
    GPT-1 used a BPE vocabulary with **40,000 merges**. The text was first cleaned with the `ftfy` library (to fix broken Unicode and standardise punctuation and whitespace) and pre-split with the `spaCy` tokenizer.

The final vocabulary is **40,478** tokens: the 40,000 merges plus the base characters and a few special tokens. That number is the row count of GPT-1's embedding table.

## Why about 40,000?

!!! tip "Interpretation"
    The paper doesn't explain the number. The trade-off it balances:

    - **Bigger vocabulary**: shorter sequences (so 512 tokens cover more text), but a bigger embedding table (each extra token adds 768 parameters) and rarer tokens that get fewer training examples each.
    - **Smaller vocabulary**: a cheaper table, but longer sequences, and attention cost grows with the square of sequence length.

    At 40,478 tokens the embedding table is already 31M of GPT-1's 117M parameters (27%), so going much larger would have made the table the biggest part of the model. Vocabularies of 30K to 50K were typical for the time; GPT-2 moved to 50,257 using byte-level BPE, which can encode any text without "unknown" tokens.

## For our small models

- Stages 0 to 3: characters (vocabulary about 65 for Tiny Shakespeare). Nothing hides the model's behaviour.
- Stage 4 onward: train our own BPE with a small vocabulary (4,096 to 8,192), then try the GPT-2 tokenizer (`tiktoken`) for the GPT-1-size run.
