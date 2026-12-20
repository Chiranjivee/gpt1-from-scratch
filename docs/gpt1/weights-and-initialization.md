# Weights: what they are and how they start

## Nobody assigns the weights

All 117 million numbers in GPT-1 start out **random**. Training changes them, a tiny amount at each step, in whichever direction lowers the loss. No person ever sets an individual weight, and most single weights don't mean anything on their own; what the model knows is spread across many of them.

What people *do* decide:

1. The **shape**: how many weights there are and how they connect (the architecture).
2. The **starting distribution**: how big the random starting values are.
3. The **rules for changing them**: optimizer, learning rate, schedule, regularisation.

## How GPT-1 initialised them

!!! note "From the paper"
    Weights were initialised from a normal distribution \(\mathcal{N}(0, 0.02)\): mostly small numbers near zero, about 95% of them between -0.04 and +0.04. The paper notes this simple scheme was enough because LayerNorm is used throughout the model.

**Why random, not all zeros?** If every weight in a layer started equal, every neuron would compute the same thing and receive the same update, forever. Randomness breaks that symmetry so different neurons can learn different features.

**Why small?** Each layer multiplies its input by a matrix. Large weights would make activations grow layer by layer until the numbers overflow; very small ones would make them shrink to nothing. 0.02 keeps a 768-wide layer's outputs in a sensible range, and LayerNorm resets the scale after every sub-layer anyway.

!!! tip "Later refinement"
    GPT-2 additionally scaled down the weights of each residual-path output layer by \(1/\sqrt{N}\), where \(N\) is the number of residual layers, so the sum of many residual additions doesn't grow with depth. Worth trying at stage 5 or 6 if deep models train badly.

## What the weights end up doing

| Weights | After training |
|---|---|
| Token embedding rows | Similar words get similar vectors |
| Position embedding rows | Nearby positions get similar vectors |
| \(W_Q, W_K\) per head | Decide *which* tokens a head connects (for example, pronoun to noun) |
| \(W_V, W_O\) | Decide *what* information moves along those connections |
| Feed-forward \(W_1, W_2\) | Detect patterns in a token's vector and write in related information |
| LayerNorm scale and shift | Rescale features layer by layer |

Studying these after training (looking inside the model) is called interpretability. With our own small models we can do it directly: plot embeddings, draw attention maps, and see which inputs make a feed-forward neuron fire.

## Regularisation: keeping weights in check

!!! note "From the paper"
    GPT-1 used **dropout of 0.1** on the embeddings, the residual connections and the attention weights, plus a modified **L2 penalty** (\(w = 0.01\)) on all weights except biases and LayerNorm gains.

- **Dropout** randomly zeroes 10% of values during training, so the model can't rely on any single path.
- **L2 / weight decay** pulls weights gently towards zero, discouraging extreme values. The "modified" version means applying it separately from the Adam update, the method later called **AdamW**.
