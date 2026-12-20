# Stage 1: embeddings + a small network

Stage 0 kept one row of scores per character. That can't grow: a table for the last 3 characters needs \(65^3 = 274{,}625\) rows, and for the last 8 it needs more rows than there are characters in every book ever written. Stage 1 replaces the table with something that can read several characters without that explosion.

| | |
|---|---|
| Code | `code/stage1_embeddings_mlp/train.py` in this repo |
| Data | Tiny Shakespeare characters, same as stage 0 |
| Model | 32 learned numbers per character, then a two-layer network: 12,513 numbers for 3 characters of context |
| Result | validation loss 1.867 with 3 characters of context (stage 0: 2.488) |

<iframe class="viz-frame" src="../interactive/embeddings-mlp.html" height="2360" loading="lazy" title="Embeddings and a small network"></iframe>
<p class="viz-link"><a href="../interactive/embeddings-mlp.html">Open the embeddings visual in its own tab</a></p>

## The idea in one picture

```
last 3 characters      "o"          " "          "b"
                        │            │            │
look up 32 numbers   [32 nums]    [32 nums]    [32 nums]       embedding table: 65 × 32
                        └────────────┼────────────┘
lay side by side               [96 numbers]
                                     │
hidden layer         multiply by a 96 × 64 matrix, add bias, tanh  ──►  [64 numbers]
                                     │
output layer         multiply by a 64 × 65 matrix, add bias        ──►  [65 scores]  ──►  softmax
```

Two new ideas:

- **Embedding.** Each character gets a row of 32 numbers. The numbers start random and are learned like every other weight. Nobody tells the model what they mean; they become whatever description of the character helps predict the next one.
- **A network instead of a lookup.** The scores are *computed* from the embeddings by two matrix multiplies with a bend (tanh) in between. Because similar characters get similar embeddings, what the network learns about one context carries over to similar contexts it has never seen. A table can't do that: every row is separate.

## Where the 12,513 numbers are

| Part | Shape | Parameters |
|---|---|---|
| Embedding table | 65 &times; 32 | 2,080 |
| Hidden layer (+ bias) | 96 &times; 64 | 6,208 |
| Output layer (+ bias) | 64 &times; 65 | 4,225 |
| **Total** (3 characters of context) | | **12,513** |

A table for 3 characters of context would need \(65^3 \times 65\) = 17.9 million numbers. This model uses 12,513.

## What changed in the code

Data, loss, training loop and sampling are the same as [stage 0](stage0-bigram.md). The differences:

1. **Each training example is now several characters**, not one: `x` is `CONTEXT` characters in a row and `y` is the character after them.
2. **The model is an `nn.Module`** with three parts (`embed`, `hidden`, `out`) and a `forward` function that does the four steps in the picture.
3. **Sampling keeps a sliding window**: after each new character, drop the oldest one and add the new one.
4. Training runs longer (20,000 steps instead of 3,000) because there is more to learn.

## The experiment: one change at a time

Swapping the table for a network *and* giving it more context would be two changes at once. So the script takes the context size as a setting, and I ran it three times.

| Context | Parameters | Train loss | Validation loss | Like choosing among | Speed (steps/s) | Peak GPU memory |
|---|---|---|---|---|---|---|
| Stage 0 table | 4,225 | 2.455 | 2.488 | 12.0 | 1,100 | 514 MB |
| 1 character | 8,417 | 2.456 | 2.487 | 12.0 | 667 | 75 MB |
| 3 characters | 12,513 | 1.689 | 1.867 | 6.5 | 667 | 93 MB |
| 8 characters | 22,753 | 1.603 | 1.822 | 6.2 | 644 | 135 MB |

Each run: 20,000 steps of 4,096 examples, Adam at 0.003, about 30 seconds, 2.7 million characters per second. Memory is lower than stage 0 only because the loss on the full text is now measured in chunks.

![Validation loss for each context size](../assets/stage1-loss.png)

Sample with 3 characters of context:

```
MERLANUS:
My good to Nor'd say hou and a so uncomman triunce,
With the ranishow the clar: If ones are hition tight this do helpsin; sir,
```

Sample with 8 characters of context:

```
Will awas ounornous wretnrenor:
How to tronce, knath for ten black of our onfend time might this dust with.

BRUTUS:
```

Real short words now appear ("My good to", "this", "for ten black of our"), which the bigram model could never do.

## What this stage shows

- **With 1 character of context, the network lands exactly on the bigram result** (2.487 against 2.488). The new machinery alone buys nothing. It is a different way to store the same table.
- **Context is what lowers the loss.** Going from 1 to 3 characters takes the loss from 2.49 to 1.87. The model goes from "choosing among 12 characters" to "choosing among 6.5".
- **Going from 3 to 8 characters helps only a little** (1.867 to 1.822), even though it nearly doubles the parameters.
- **Similar characters get similar embeddings, to a degree.** In the trained 3-character model the comma's nearest neighbours are `;` `:` `?` `!` `.` and the nearest neighbour of `t` is `T`. Vowels are only weakly grouped. The 2D map shows less than this, because it keeps 2 of 32 directions.
- **The gap between training and validation loss grew**, from 0.03 in stage 0 to 0.18 and 0.22 here.

!!! tip "Interpretation"
    Why 8 characters barely beats 3: two likely reasons, neither tested yet. First, the hidden layer is still 64 numbers, so everything the model knows about 8 characters has to squeeze through the same narrow layer. Second, laying embeddings side by side gives every position its own separate weights. What the model learns about "the" in positions 1 to 3 does not help it recognise "the" in positions 4 to 6. Attention (stage 2) is a way for a model to use a long context without that waste.

    Why the gap grew: probably some of both of these. The model now has enough capacity to pick up habits of the training text that don't carry over. And the validation text is the last 10% of the file, which is a different play from most of the training text, so names and vocabulary differ. Splitting at random instead would tell these apart; I haven't done that.

## How this connects to GPT-1

!!! note "From the paper"
    GPT-1 uses a token embedding matrix and a position embedding matrix, with 768-dimensional states. Each of its 12 blocks contains a position-wise feed-forward network with 3,072-dimensional inner states and GELU activations. The output is a softmax over the vocabulary computed with the same token embedding matrix.

!!! tip "Interpretation"
    Stage 1 already has three of GPT-1's parts in small form. The embedding table (65 &times; 32 here, 40,478 &times; 768 there). A two-layer network with a bend in the middle, which is what GPT-1's feed-forward network is (64 wide with tanh here, 3,072 wide with GELU there). And scores for every token turned into probabilities by softmax. What is missing is how GPT-1 combines the tokens in its context: it uses attention where this stage just lays vectors side by side. The embedding + network design itself is older than GPT-1; it goes back to Bengio et al. (2003).

| | Stage 1 | GPT-1 |
|---|---|---|
| Embedding table | 65 &times; 32 | 40,478 &times; 768 |
| Context | 3 characters (also tried 1 and 8) | 512 tokens |
| How the context is combined | laid side by side | attention, 12 layers |
| Two-layer network | 96 → 64 → 65, tanh | 768 → 3,072 → 768, GELU, in every block |
| Parameters | 12,513 | about 117 million |

## Run it yourself

```
.venv\Scripts\python code\stage1_embeddings_mlp\train.py 3
```

The number is the context size. Each run writes to `code/stage1_embeddings_mlp/results/context<N>/` and updates the visual on this page. The visual expects runs for 1, 3 and 8.

Things to try, one at a time:

- `HIDDEN = 256` with context 8: does the extra context start to pay off?
- `EMBED_DIM = 2`: the embedding map then shows everything, with nothing hidden. How much loss does it cost?
- `STEPS = 60000`: does the training loss keep falling while the validation loss stops?

## Next

[Stage 2](stage2-single-attention.md) replaces "lay the vectors side by side" with one attention layer, so each character can choose which earlier characters to look at.
