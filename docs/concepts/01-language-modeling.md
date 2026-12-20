# 1. Language modeling: predict the next token

A language model does one thing: given some text, give a probability for every possible next token. Everything GPT-1 can do comes from getting very good at that.

## The objective

Given tokens \(u_1, \dots, u_{i-1}\), the model outputs \(P(u_i \mid u_1, \dots, u_{i-1})\). Training maximises the probability of the real next token across the whole dataset, which is the same as minimising the **cross-entropy loss**:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i} \log P(u_i \mid u_{<i})
$$

!!! note "From the paper"
    GPT-1's pre-training objective is exactly this standard language-modeling likelihood, computed over a context window of previous tokens with a multi-layer Transformer decoder.

## Why such a simple task teaches so much

To guess the next word well in "The trophy didn't fit in the suitcase because **it** was too ___", the model has to work out what "it" refers to, know about sizes, and follow grammar. Prediction forces understanding as a side effect. The GPT-1 paper showed this by fine-tuning the pre-trained model on 12 tasks and improving the state of the art on 9 of them.

## Pre-training, then fine-tuning

GPT-1 has two stages:

1. **Pre-training** on unlabeled text (BooksCorpus) with the next-token objective. This is the expensive part and is what this wiki focuses on.
2. **Fine-tuning** on a small labeled dataset per task (for example, entailment or question answering). A single linear layer is added on top, and the language-modeling loss is kept as a helper with weight 0.5.

## Reading the loss

| Loss (nats per token) | What it means |
|---|---|
| \(\ln V\) (10.6 for 40,478 tokens) | Random guessing: every token equally likely |
| about 4 to 5 | Has learned common words and simple grammar |
| about 3 | Fluent-looking sentences |
| \(\ln 18.4 \approx 2.9\) | GPT-1's reported perplexity of 18.4 on BooksCorpus |

Perplexity is \(e^{\text{loss}}\): roughly, "the model is as unsure as if it were choosing among this many tokens".

!!! tip "Interpretation"
    The middle rows are rough rules of thumb for small models on English text, not exact thresholds. Losses are only comparable between models that use the same tokenizer and the same data.

## Try it

[Stage 0](../stages/stage0-bigram.md) of the [roadmap](../roadmap.md) is a bigram model: a table of how often each character follows each other one. It already has a loss, can generate text, and shows the whole training loop with nothing else in the way.
