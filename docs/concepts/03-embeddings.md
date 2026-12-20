# 3. Embeddings: tokens become vectors

After tokenizing, each token is just an id like 2,043. An **embedding table** turns each id into a list of numbers (a vector) that the network can do maths on.

## The token embedding table

A matrix with one row per vocabulary token and one column per model dimension:

| Model | Table shape | Parameters |
|---|---|---|
| Stage 1 (characters) | 65 &times; 32 | 2,080 |
| Stage 2 (characters) | 65 &times; 64 | 4,160 |
| Stage 4 | 4,096 &times; 128 | 524K |
| GPT-1 | 40,478 &times; 768 | 31.1M |

"Looking up" token 2,043 just means taking row 2,043. The rows start random. Training nudges them so that tokens used in similar ways end up with similar vectors, because that helps predict the next token.

## See it on a real model

[Stage 1](../stages/stage1-embeddings-mlp.md) trains a 65 &times; 32 embedding table on Shakespeare characters. In the [embeddings visual](../interactive/embeddings-mlp.html) you can watch the rows move from random to organised during training and look up which characters ended up closest to each other.

## The position embedding table

Attention treats its input as a *set*: by itself it can't tell "dog bites man" from "man bites dog". So each position (1, 2, …, 512) gets its own learned vector, which is **added** to the token's vector.

!!! note "From the paper"
    GPT-1 used **learned** position embeddings, a 512 &times; 768 table (393K parameters), not the fixed sine-wave encodings of the original Transformer.

!!! tip "Interpretation"
    The original Transformer paper had reported that learned and sine-wave positions worked about equally well. Learned ones are simpler to implement and let the model decide what positional information is useful. The cost is a hard limit: GPT-1 can't handle position 513, because there is no row for it.

## Reusing the table at the output

At the end of the network, GPT-1 compares each final 768-number vector with **every row of the same token embedding table** to score each possible next token. This is called **weight tying**. It saves a second 31M-parameter matrix and links "what a token means as input" to "when to predict it as output". The step-by-step version is in the [forward-pass walkthrough](../interactive/forward-pass.html) (steps 2 and 10).

## Width = embedding size

The embedding size *is* the model's width \(d\). Every vector in the model, from the first lookup to the last layer, is \(d\) numbers long. That's why width shows up squared in the parameter count: every weight matrix maps a \(d\)-long vector to another vector.
