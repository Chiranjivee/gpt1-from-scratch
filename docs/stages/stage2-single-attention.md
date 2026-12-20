# Stage 2: one attention layer

Stage 1 read a fixed number of characters by laying their vectors side by side. Stage 2 replaces that with **attention**: each character looks back over everything before it and decides, by itself, how much each earlier character matters.

This stage is attention and nothing else. The hidden layer from stage 1 is removed on purpose, so the result shows what attention does alone.

| | |
|---|---|
| Code | `code/stage2_single_attention/train.py` in this repo |
| Data | Tiny Shakespeare characters, same as before |
| Model | 1 attention layer, 1 head, 64 numbers per character, context 128: 29,057 numbers |
| Result | validation loss 2.325. Better than the bigram table (2.488), **worse than stage 1** (1.867) |

<iframe class="viz-frame" src="../interactive/single-attention.html" height="2240" loading="lazy" title="One attention layer, live"></iframe>
<p class="viz-link"><a href="../interactive/single-attention.html">Open the live attention visual in its own tab</a>. The earlier <a href="../interactive/attention.html">attention explorer</a> uses hand-made patterns; this one runs our trained weights.</p>

## The idea in one picture

```
characters           T   o   ␣   b   e                       (up to 128 of them)
                     │   │   │   │   │
what + where       token embedding + position embedding   ──►  one 64-number vector each
                     │   │   │   │   │
three views        every vector is multiplied by three matrices:
                     query  "what am I looking for?"
                     key    "what do I contain?"
                     value  "what do I hand over if chosen?"

for the last "e":
  1. score         its query · every key           ──►  one score per character
  2. mask          hide characters that come later ──►  −∞
  3. weight        softmax                         ──►  shares that add up to 100%
  4. mix           weighted average of the values  ──►  one 64-number vector
                     │
output layer       64 × 65 matrix                  ──►  65 scores  ──►  softmax
```

The same four steps run for every position at once, which is the square pattern in the visual.

## What is new in the code

1. **Position embeddings.** Attention treats its input as a bag of vectors with no order. So a second table gives each position (1st, 2nd, … 128th) its own 64 numbers, added to the character's vector.
2. **Query, key and value.** Three matrices, each 64 &times; 64.
3. **The mask.** A triangle of allowed pairs: position *t* may look at positions up to *t* and no further.
4. **Every position is a training example.** A stretch of 128 characters gives 128 predictions at once: position 1 predicts character 2, position 2 predicts character 3, and so on. The mask is what makes this honest, because no position can see its own answer. Stages 0 and 1 got one prediction per example.

The loss, the optimizer, the four-step training loop and sampling are unchanged.

## Where the 29,057 numbers are

| Part | Shape | Parameters |
|---|---|---|
| Token embedding | 65 &times; 64 | 4,160 |
| Position embedding | 128 &times; 64 | 8,192 |
| Query, key, value (+ bias) | 3 &times; (64 &times; 64 + 64) | 12,480 |
| Output layer (+ bias) | 64 &times; 65 | 4,225 |
| **Total** | | **29,057** |

!!! note "Roadmap correction"
    The roadmap listed 62K parameters for this stage. That number came from the formula for a *full* transformer block, which includes the feed-forward layer and LayerNorms. Those belong to stage 3. The attention-only model built here has 29,057.

## The experiment: with and without positions

Position embeddings are a second new thing in this stage, so I ran the model both ways.

| Model | Parameters | Train loss | Validation loss | Like choosing among | Steps/s | Peak GPU memory |
|---|---|---|---|---|---|---|
| Stage 0: bigram table | 4,225 | 2.455 | 2.488 | 12.0 | 1,100 | 514 MB |
| Stage 1: network, 3 characters | 12,513 | 1.689 | 1.867 | 6.5 | 667 | 93 MB |
| Attention, no positions | 20,865 | 2.429 | 2.496 | 12.1 | 299 | 188 MB |
| **Attention, with positions** | 29,057 | 2.241 | 2.325 | 10.2 | 296 | 188 MB |

Each run: 10,000 steps of 128 stretches &times; 128 characters, Adam at 0.003, about 34 seconds, 4.9 million characters per second.

![Validation loss for stage 2](../assets/stage2-loss.png)

Sample (with positions):

```
So dis, ay mint, an toy thepirs. Ras bete faspoy hendely aker spowat's to thy so hmove
For ces thed wile nigilvear:
Al reren ble, path bolt you ie de wad.
```

This reads worse than stage 1's samples, which matches the loss.

## What the attention head learned

Measured over about 19,000 characters of validation text, for positions that have at least 40 characters behind them:

| Looking at | With positions | Without positions |
|---|---|---|
| itself | 52% | 22% |
| 1 character back | 20% | 1.3% |
| 2 back | 6% | 1.0% |
| 3 back | 4% | 1.1% |
| the last 12 characters in total | 88% | 35% |

- **With positions**, the head learned "look at myself and the few characters just before me". Nobody told it that nearby characters matter most; it found that from the data. Of 128 characters available, it mostly uses the last 3 or 4.
- **Without positions**, it can't tell near from far. Apart from itself, every earlier character gets about the same 1%. The loss lands at the bigram level, because a blurry average of the whole past carries almost no usable information.
- In both models, sentence-ending punctuation (`.` `?` `!`) receives more attention than other characters.

## Why it is worse than stage 1

!!! tip "Interpretation"
    Stage 2 sees 128 characters and has more than twice the parameters of stage 1, yet loses to it. The likely reason is what happens *after* the mixing. The output here is computed directly from a weighted average of value vectors. An average blends: once "t", "h" and "e" are averaged into one vector, the model knows roughly which characters were nearby but has little way to react to their exact combination and order. Stage 1's hidden layer could do exactly that for its 3 characters: it had separate weights for each position and a bend (tanh) to combine them.

    So attention is a good way to *gather* information from a long context, and a poor way to *process* it. A transformer block pairs attention with a feed-forward network for this reason, and adds a shortcut (residual connection) so a character's own identity doesn't get diluted in the average. That is stage 3. I haven't yet tested which of those parts recovers the most; stage 3 can add them one at a time.

## How this connects to GPT-1

!!! note "From the paper"
    GPT-1 is a 12-layer decoder-only Transformer with masked self-attention heads: 768-dimensional states and 12 attention heads. It uses learned position embeddings rather than the sinusoidal version of the original Transformer, with a context of 512 tokens. Each layer applies multi-headed self-attention followed by a position-wise feed-forward layer.

!!! tip "Interpretation"
    The four steps in this stage (score, mask, weight, mix) are the same computation GPT-1 runs 144 times: 12 heads in each of 12 layers. Each GPT-1 head works on 64 numbers, the same size as our single head. The differences are that GPT-1 runs 12 heads side by side so that different heads can look for different things, and it always follows attention with a feed-forward layer.

| | Stage 2 | GPT-1 |
|---|---|---|
| Attention layers &times; heads | 1 &times; 1 | 12 &times; 12 |
| Numbers per head | 64 | 64 |
| Context | 128 characters | 512 tokens |
| Position embedding | learned, 128 &times; 64 | learned, 512 &times; 768 |
| After attention | straight to the output | feed-forward layer, residual connections, LayerNorm |
| Parameters | 29,057 | about 117 million |

## Run it yourself

```
.venv\Scripts\python code\stage2_single_attention\train.py
.venv\Scripts\python code\stage2_single_attention\train.py nopos
```

Results go to `code/stage2_single_attention/results/positions/` and `results/no_positions/`, and both runs update the visual on this page.

Things to try, one at a time:

- `CONTEXT = 8`: the head mostly uses the last few characters anyway. Does the loss change?
- `D = 128`: do more numbers per character help an attention-only model?
- In the visual, type a long sentence and click a space. What does a space look at?

## Next

[Stage 3](stage3-full-block.md) builds the full transformer block around this attention layer: several heads, a feed-forward network, residual connections and LayerNorm.
