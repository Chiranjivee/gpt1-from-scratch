# 5. Feed-forward, residuals and LayerNorm

Attention moves information between tokens. The rest of a block processes it, and keeps a deep stack trainable.

## The feed-forward network (FFN)

Applied to each token separately, with the same weights for every position:

$$
\text{FFN}(x) = \text{GELU}(xW_1 + b_1)\,W_2 + b_2
$$

| Part | Shape in GPT-1 | Parameters |
|---|---|---|
| \(W_1\): expand | 768 &rarr; 3,072 | 2,362,368 |
| \(W_2\): shrink | 3,072 &rarr; 768 | 2,360,064 |
| **Per layer** | | **4.72M (two thirds of a block)** |

!!! note "From the paper"
    The position-wise feed-forward networks use **3,072**-dimensional inner states and the **GELU** activation.

**Why expand 4&times;?** The original Transformer used a 4&times; inner size (512 &rarr; 2,048), and GPT-1 kept the ratio (768 &rarr; 3,072). The wider middle gives each token room to compute features before compressing back.

**Why GELU?** An activation adds the bend that makes a network more than one big matrix multiply. ReLU cuts negatives to zero with a sharp corner; GELU is a smooth version of that. GPT-1 was one of the first major models to use it, and most later models kept it or a close relative.

!!! tip "Interpretation"
    Research since 2020 suggests the feed-forward layers act partly like a key-value memory, storing patterns and facts the model has learned. That's consistent with them holding most of the parameters.

## Residual connections

Each sub-layer's output is **added** to its input: \(x \leftarrow x + \text{Sublayer}(x)\). Without this, a signal passing through 24 sub-layers (12 blocks &times; 2) would get distorted, and gradients flowing back would fade. With it, each layer only learns a *correction* to what's already there, and there's always a direct path from the output back to the embeddings.

## LayerNorm

LayerNorm rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift (768 + 768 parameters). It keeps numbers in a stable range layer after layer.

!!! note "Placement"
    GPT-1 follows the original Transformer: LayerNorm comes **after** the residual addition ("post-LN"). GPT-2 moved it to the **start** of each sub-layer ("pre-LN") and added one more at the end of the stack, which trains more stably for deep models. For our small models, try both and compare.

## One block, all together

```
x = LayerNorm(x + Attention(x))      # tokens share information
x = LayerNorm(x + FFN(x))            # each token processes it
```

Repeat 12 times. Each block takes 512 &times; 768 numbers in and gives 512 &times; 768 numbers out, which is why blocks can be stacked as deep as you like.
