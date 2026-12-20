# GPT-1 architecture and parameter count

Every learned number in GPT-1, where it sits, and how the counts add up to about 117 million.

<iframe class="viz-frame" src="../interactive/forward-pass.html" height="720" loading="lazy" title="Forward pass walkthrough"></iframe>
<p class="viz-link"><a href="../interactive/forward-pass.html">Open the forward-pass walkthrough in its own tab</a></p>

## The stack

```
text ──► BPE tokens (≤ 512) ──► token embedding (40,478 × 768)
                                   + position embedding (512 × 768)
                                          │
                      ┌───────────────────▼───────────────────┐
                      │  Transformer block  (× 12)            │
                      │   masked multi-head attention (12×64) │
                      │   add input back + LayerNorm          │
                      │   feed-forward 768 → 3,072 → 768      │
                      │   add input back + LayerNorm          │
                      └───────────────────┬───────────────────┘
                                          │
                 compare with token embedding (tied) ──► 40,478 scores ──► softmax
```

## Parameter table

| Part | Shape | Parameters | Count |
|---|---|---|---|
| Token embedding | 40,478 &times; 768 | 31,087,104 | once |
| Position embedding | 512 &times; 768 | 393,216 | once |
| Attention Q, K, V (+ bias) | 768 &times; 2,304 | 1,771,776 | per block |
| Attention output (+ bias) | 768 &times; 768 | 590,592 | per block |
| Feed-forward expand (+ bias) | 768 &times; 3,072 | 2,362,368 | per block |
| Feed-forward shrink (+ bias) | 3,072 &times; 768 | 2,360,064 | per block |
| 2 LayerNorms (scale + shift) | 4 &times; 768 | 3,072 | per block |
| **One block** | | **7,087,872** | |
| **12 blocks** | | **85,054,464** | |
| Output layer | reuses the token embedding | 0 | |
| **Total** | | **116,534,784 &asymp; 117M** | |

!!! note "Check"
    This matches the commonly quoted 117M. The Papers with Code entry lists 85M parameters, which is the 12 blocks without the embeddings.

## The general formula

For any GPT-style model with \(L\) layers, width \(d\), context \(C\) and vocabulary \(V\):

$$
\text{params} \approx \underbrace{L\,(12d^2 + 13d)}_{\text{blocks}} + \underbrace{Vd}_{\text{tokens}} + \underbrace{Cd}_{\text{positions}}
$$

- \(12d^2\): four \(d \times d\) attention matrices plus two feed-forward matrices of \(d \times 4d\).
- \(13d\): the biases and LayerNorm scales and shifts.

Width is squared, depth is not. Doubling \(d\) roughly quadruples the block parameters; doubling \(L\) only doubles them.

## Where the parameters are

| Group | Parameters | Share |
|---|---|---|
| Feed-forward (12 blocks) | 56.7M | 49% |
| Attention (12 blocks) | 28.3M | 24% |
| Token embedding | 31.1M | 27% |
| Position embedding + LayerNorms | 0.43M | under 1% |

Try changing the shape in the [model designer](../interactive/scaler.html) to see these shares move. In small models the embedding table dominates; in very large models the blocks do.
