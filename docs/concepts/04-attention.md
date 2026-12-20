# 4. Attention: letting tokens look at each other

Attention is how information moves *between* tokens. Without it, each token would be processed alone and "it" could never find out it refers to "cat".

<iframe class="viz-frame" src="../interactive/attention.html" height="1020" loading="lazy" title="Masked self-attention explorer"></iframe>
<p class="viz-link"><a href="../interactive/attention.html">Open the attention explorer in its own tab</a></p>

The patterns in this explorer are hand-made. [Stage 2](../stages/stage2-single-attention.md) trains a real attention head and lets you run it on your own text in the [live attention visual](../interactive/single-attention.html).

## Query, key, value

For every token, three vectors are made from its current vector \(x\) by three learned matrices:

- **Query** \(q = xW_Q\): what am I looking for?
- **Key** \(k = xW_K\): what do I contain?
- **Value** \(v = xW_V\): what do I pass on if someone attends to me?

Each query is compared with every key using a dot product. The scores become weights through softmax, and the output is the weighted sum of values:

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

- \(\sqrt{d_k}\) keeps the scores from growing too large as vectors get longer (\(d_k = 64\) in GPT-1, so it divides by 8).
- \(M\) is the **causal mask**: \(-\infty\) for every later position, so a token can only attend to itself and earlier tokens.

## Why the mask matters

GPT-1 learns by predicting the next token at *every* position of a 512-token sequence at once. If position 10 could see position 11, it could just copy the answer. The mask makes all 512 predictions honest, so one forward pass gives 512 training examples.

## Multiple heads

!!! note "From the paper"
    GPT-1 uses **12 attention heads** with 768-dimensional states, so each head works with 768 / 12 = **64** numbers.

Instead of one big attention, the 768 numbers are split into 12 groups of 64, and each group (head) runs its own attention with its own Q, K and V. Different heads can specialise: one follows the previous word, another links pronouns to nouns, another tracks the start of a sentence. Their outputs are joined back into 768 numbers and mixed by an output matrix \(W_O\).

## Parameters

| Matrix | Shape in GPT-1 | Parameters (with bias) |
|---|---|---|
| \(W_Q, W_K, W_V\) combined | 768 &times; 2,304 | 1,771,776 |
| \(W_O\) | 768 &times; 768 | 590,592 |
| **Per layer** | | **2.36M (one third of a block)** |

The attention scores themselves aren't parameters. They're computed fresh for every input, which is what makes attention flexible.

## The cost of context

The score table is \(T \times T\) per head. Doubling the context from 512 to 1,024 makes it 4&times; bigger. This is the main reason GPT-1 stopped at 512 tokens.
