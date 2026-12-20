# From tiny to GPT-1: how a model grows

Growing a model means choosing bigger values for a handful of settings. The code builds the same blocks either way, just larger and more of them.

<iframe class="viz-frame" src="../interactive/scaler.html" height="1080" loading="lazy" title="Model designer"></iframe>
<p class="viz-link"><a href="../interactive/scaler.html">Open the model designer in its own tab</a></p>

## The settings

| Setting | Symbol | What it controls | Parameter cost |
|---|---|---|---|
| Layers | \(L\) | How many processing steps each token goes through | Linear in \(L\) |
| Width | \(d\) | How many numbers describe each token | Squared: \(12d^2\) per layer |
| Heads | \(h\) | How many separate attention patterns per layer | Free (splits \(d\)) |
| Feed-forward size | \(4d\) | Room for per-token computation | Included in \(12d^2\) |
| Context | \(C\) | How far back a token can look | \(Cd\) params, but memory grows as \(C^2\) |
| Vocabulary | \(V\) | How text is cut up | \(Vd\) params |

## The path, stage by stage

| Step | Change | Parameters | Multiplier |
|---|---|---|---|
| Stage 2 &rarr; 3 | 1 &rarr; 2 layers, 1 &rarr; 4 heads, add FFN + residual + LayerNorm | 62K &rarr; 112K | 1.8&times; |
| Stage 3 &rarr; 4 | Width 64 &rarr; 128, 2 &rarr; 4 layers, characters &rarr; 4K BPE | 112K &rarr; 1.35M | 12&times; |
| Stage 4 &rarr; 5 | Width 128 &rarr; 384, 4 &rarr; 6 layers, vocab 8K | 1.35M &rarr; 13.9M | 10&times; |
| Stage 5 &rarr; 6 | Width 384 &rarr; 768, 6 &rarr; 12 layers, context 512, vocab 40K | 13.9M &rarr; 116.5M | 8.4&times; |

Each 2&times; in width and 2&times; in depth gives about 8&times; the block parameters (\(2^2 \times 2\)).

## The ratios GPT-1 kept fixed

These are the "design rules" that let you scale without redesigning:

- **Head size = 64**: so \(h = d / 64\) (768 &rarr; 12 heads, 384 &rarr; 6 heads).
- **Feed-forward = 4 &times; width**.
- **Depth and width grow together**: GPT-1 has 64 numbers of width per layer (768 / 12).

## What to expect as you scale

!!! tip "From scaling-law research (2020 onward)"
    - Validation loss falls smoothly and predictably as parameters, data and compute grow together, following a power law. Small models let you **measure the curve and predict** the bigger model's loss before training it.
    - Growing the model without growing the data stops helping: the model starts memorising (training loss keeps falling, validation loss doesn't).
    - The exact shape (deeper vs wider) matters much less than the total size, within reasonable ratios.

## Experiments worth running

1. **Depth vs width at equal size**: a 12-layer, 256-wide model vs a 3-layer, 512-wide one (both about 9-10M block parameters). Which reaches a lower loss?
2. **The scaling curve**: train stages 3 to 5 for the same number of tokens and plot loss against parameters on a log scale. Extend the line to predict stage 6.
3. **Layer transfer**: repeat GPT-1's experiment from the [design decisions](../gpt1/design-decisions.md#does-depth-actually-help) page on a small fine-tuning task.
