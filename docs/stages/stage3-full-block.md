# Stage 3: the full transformer block

Stage 2 was attention and nothing else, and it lost to the small network of stage 1. Stage 3 builds the rest of the **transformer block** around that same attention layer: a residual connection, a feed-forward layer, LayerNorm, several heads, and a second block on top.

The rule of this wiki is one change per stage. A block has five new parts, so this stage adds them **one at a time** and trains each version the same way. That shows what each part is worth.

| | |
|---|---|
| Code | `code/stage3_full_block/train.py` in this repo |
| Data | Tiny Shakespeare characters, same as before |
| Model | 2 blocks, 4 heads each, 64 numbers per character, context 128: 116,545 numbers |
| Result | validation loss 1.643. The first attention model to beat stage 1 (1.867) |

<iframe class="viz-frame" src="../interactive/full-block.html" height="2520" loading="lazy" title="The transformer block, part by part"></iframe>
<p class="viz-link"><a href="../interactive/full-block.html">Open the block visual in its own tab</a>.</p>

## The idea in one picture

```
characters + positions          one 64-number vector per character  (call it h)
        │
┌───────▼──────────────────────────────────────────────  one block  ───┐
│  attention, 4 heads      GATHER: each character collects from         │
│        │                 earlier ones (stage 2, four times in parallel)│
│  h = h + what attention returned          ◄── residual connection     │
│  h = LayerNorm(h)                         ◄── keep the numbers in range│
│        │                                                               │
│  feed-forward            PROCESS: 64 → 256 → 64, on each character     │
│        │                 alone (the stage 1 hidden layer comes back)   │
│  h = h + what feed-forward returned       ◄── residual connection     │
│  h = LayerNorm(h)                                                      │
└───────┬────────────────────────────────────────────────────────────────┘
        │   the same block again, with its own weights (block 2)
        ▼
output layer                    64 × 65 matrix  ──►  65 scores  ──►  softmax
```

## The five parts

1. **Residual connection.** Instead of replacing a character's vector with what attention returned, *add* the two. The character keeps what it already knew (which character it is, where it sits) and gains what it gathered. In code it is one `+`.
2. **Feed-forward layer.** A small network applied to each position by itself: widen 64 numbers to 256, bend them with GELU, narrow back to 64. This is stage 1's hidden layer returning. Attention moves information between positions; the feed-forward layer works on what arrived.
3. **LayerNorm.** After each part, rescale every position's 64 numbers to mean 0 and spread 1, then apply a learned stretch and shift. It stops the numbers from growing or shrinking as they pass through many layers.
4. **Several heads.** Cut the 64 numbers into 4 pieces of 16. Each piece runs its own attention with its own query, key and value weights, so four different "what should I look at?" questions are asked at once. The parameter count doesn't change.
5. **A second block.** Stack the same structure again with new weights. Block 2's attention reads vectors that block 1 has already enriched, so it can look for things like "the character after a space", which no single character holds.

The data, loss, optimizer, training loop and sampling are unchanged from stage 2.

## Where the 116,545 numbers are

| Part | Shape | Parameters |
|---|---|---|
| Token embedding | 65 &times; 64 | 4,160 |
| Position embedding | 128 &times; 64 | 8,192 |
| Attention: query, key, value, output mix (+ bias) | 4 &times; (64 &times; 64 + 64) | 16,640 |
| Feed-forward (+ bias) | 64 &times; 256 + 256, then 256 &times; 64 + 64 | 33,088 |
| Two LayerNorms | 2 &times; (64 + 64) | 256 |
| *One block* | | *49,984* |
| Two blocks | | 99,968 |
| Output layer (+ bias) | 64 &times; 65 | 4,225 |
| **Total** | | **116,545** |

Two thirds of each block is the feed-forward layer. The same holds for GPT-1.

!!! note "Roadmap correction"
    The roadmap said 112K. That figure assumed the output layer reuses the token embedding table, as GPT-1 does (weight tying). This stage keeps a separate output layer, as in stage 2, so that tying stays its own change for later. That adds 4,225 numbers.

## Experiment 1: add one part at a time

Each row adds one thing to the row above. Every run: 10,000 steps of 128 stretches &times; 128 characters, Adam at 0.003, the same seed.

| Version | Parameters | Train loss | Validation loss | Change | Steps/s | Peak GPU memory |
|---|---|---|---|---|---|---|
| Stage 1: network, 3 characters | 12,513 | 1.689 | 1.867 | | 667 | 93 MB |
| 1. Attention only (stage 2 again) | 33,217 | 2.255 | 2.330 | | 326 | 188 MB |
| 2. + residual | 33,217 | 2.072 | 2.182 | &minus;0.148 | 300 | 188 MB |
| 3. + feed-forward | 66,305 | 1.561 | 1.768 | **&minus;0.414** | 214 | 236 MB |
| 4. + LayerNorm | 66,561 | 1.524 | 1.757 | &minus;0.011 | 189 | 236 MB |
| 5. + 4 heads | 66,561 | 1.459 | 1.693 | &minus;0.064 | 135 | 380 MB |
| **6. + second block** | 116,545 | 1.352 | 1.643 | &minus;0.050 | 58 | 509 MB |

![Validation loss for stage 3](../assets/stage3-loss.png)

Row 1 has 4,160 more numbers than stage 2's model because the block always includes the "output mix" matrix after attention. With one head and nothing else it adds no ability, and the loss matches stage 2 (2.330 against 2.325).

## Experiment 2: take one part out of the finished model

The order of adding matters: a part added early gets credit for the easy gains. So the second experiment starts from the finished model (1.643) and removes one part.

| Finished model, but | Parameters | Validation loss | Worse by |
|---|---|---|---|
| nothing removed | 116,545 | 1.643 | |
| no feed-forward | 50,369 | 1.775 | **+0.132** |
| no residual | 116,545 | 1.691 | +0.048 |
| 1 head instead of 4 | 116,545 | 1.654 | +0.011 |
| no LayerNorm | 116,033 | 1.643 | 0.000 |

Without the residual connection the model also starts much more slowly: after 250 steps its validation loss is 2.99, when the finished model and the other three versions in this table are between 2.17 and 2.43.

!!! warning "How far to trust these numbers"
    Each version was trained once, with one seed. I haven't measured how much the loss moves between seeds, so differences of about 0.01 (LayerNorm, the number of heads in the 2-block model) should be read as "no clear effect at this size", not as a ranking.

## What this stage shows

- **The feed-forward layer is the part that matters most here.** It gives the largest gain when added (&minus;0.41) and the largest loss when removed (+0.13). This answers the question left open in stage 2.
- **The residual connection comes second** (&minus;0.15 when added, +0.05 when removed), and it speeds up early training.
- **LayerNorm makes no measurable difference** in a model this shallow.
- **Four heads helped a single block** (&minus;0.06) but barely mattered once there were two blocks (+0.01 when removed).
- **The finished model overfits a little.** Validation loss is flat from step 5,000 (1.647) to step 10,000 (1.643) while training loss keeps falling (1.403 to 1.352). The gap between the two is now 0.29.
- **It is 5 to 6 times slower** than attention alone: 58 steps per second against 326, and 0.95 million characters per second against 5.3 million.

Sample from the finished model:

```
VALERIA:
Say he wake my successary weep,
It is thou art him comes be his a south.

KING EDWARD IV:
So sorry time then all your me be cause of digence:
Be not.
```

Speaker names in capitals, a colon, a new line, lines of verse length, and mostly real words. Stage 2 produced `So dis, ay mint, an toy thepirs`.

## What the 8 heads learned

Measured over about 23,000 positions of validation text (positions with at least 40 characters behind them): the share of each head's attention on the character itself, and on the characters 1, 2 and 3 steps back.

| Head | Itself | 1 back | 2 back | 3 back | Last 12 in total | In words |
|---|---|---|---|---|---|---|
| Block 1, head 1 | 1% | 1% | 1% | 1% | 16% | spread evenly over the whole context |
| Block 1, head 2 | 0% | 100% | 0% | 0% | 100% | always the previous character |
| Block 1, head 3 | 9% | 14% | 12% | 11% | 84% | the last dozen characters, fading |
| Block 1, head 4 | 8% | 10% | 9% | 8% | 74% | the last dozen and beyond, fading slowly |
| Block 2, head 1 | 16% | 35% | 23% | 13% | 100% | the last 4 |
| Block 2, head 2 | 11% | 17% | 11% | 8% | 81% | the last dozen, fading |
| Block 2, head 3 | 18% | 47% | 19% | 7% | 100% | the last 3 |
| Block 2, head 4 | 25% | 31% | 19% | 11% | 100% | the last 4 |

Stage 2's single head had to be a compromise (52% itself, 20% one back). With several heads the work is divided: one head does nothing but fetch the previous character, another takes a broad average of the whole context. In the visual, click different characters and watch block 1, head 2 stay on its diagonal.

!!! tip "Interpretation"
    Why the feed-forward layer matters so much, and why this matches the guess from stage 2: attention returns a weighted *average*, and an average can say "an `h` is one step back" but can't by itself turn "`t` two back and `h` one back" into "`e` is likely". That needs a step that combines several facts and reacts to the combination, which is what a hidden layer with a bend (GELU) does. Experiment 2 supports this reading, but it doesn't prove the mechanism; I only measured loss.

    Why LayerNorm shows nothing here: its job is to keep numbers in range across many layers, and two layers aren't many. I expect it to matter in the deeper models of stages 4 and 5. That is a prediction to check there, not a result.

    Why heads matter less with two blocks: a second block is another way to ask more than one question about the context, so the two overlap. Untested.

## How this connects to GPT-1

!!! note "From the paper"
    GPT-1 is a 12-layer decoder-only Transformer with masked self-attention: 768-dimensional states, 12 attention heads, and position-wise feed-forward networks with 3,072-dimensional inner states. It uses the GELU activation. The paper notes that because LayerNorm is used extensively throughout the model, a simple weight initialization of N(0, 0.02) was sufficient. The block structure follows the original Transformer decoder (Vaswani et al., 2017), where each sub-layer is wrapped as LayerNorm(x + Sublayer(x)).

!!! tip "Interpretation"
    The block built here is GPT-1's block at a smaller size, with the same order of operations: attention, add, normalize, feed-forward, add, normalize. The feed-forward layer is 4 times the width in both (64 &rarr; 256 here, 768 &rarr; 3,072 in GPT-1). GPT-1 stacks 12 of these blocks; nothing else new happens inside the model. What is still missing compared with GPT-1 is outside the block: word-piece tokens (stage 4), then dropout, a learning-rate schedule and weight tying (stages 4 and 5).

| | Stage 3 | GPT-1 |
|---|---|---|
| Blocks &times; heads | 2 &times; 4 | 12 &times; 12 |
| Numbers per token | 64 | 768 |
| Numbers per head | 16 | 64 |
| Feed-forward inner width | 256 (4 &times;) | 3,072 (4 &times;) |
| Activation | GELU | GELU |
| Normalization | LayerNorm after each part | LayerNorm after each part |
| Dropout | none | 0.1 |
| Output layer | separate | shared with the token embedding |
| Context | 128 characters | 512 tokens |
| Parameters | 116,545 | about 117 million |

GPT-1 is almost exactly 1,000 times larger than this model.

## Run it yourself

```
.venv\Scripts\python code\stage3_full_block\train.py
.venv\Scripts\python code\stage3_full_block\train.py 3_feedforward
```

The first line trains the finished model (about 3 minutes). The second trains one of the other versions; the names are listed at the top of `train.py`. Each run writes to `code/stage3_full_block/results/<version>/` and updates the visual on this page.

Things to try, one at a time:

- A different `SEED` for the finished model and for `full_no_layernorm`: is the difference between seeds bigger than the difference between the two?
- Add a row to `VARIANTS` with 4 blocks. Does LayerNorm start to matter?
- In the visual, type a speaker name in capitals and a colon. Which heads change when you click the colon?

## Next

[Stage 4](stage4-bpe-tinystories.md) keeps this block and changes the input: word pieces from a BPE tokenizer instead of characters, and a larger dataset (TinyStories).
