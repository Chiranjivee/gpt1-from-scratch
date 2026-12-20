# Stage 0: the bigram model

The smallest model that still does everything a language model does: it predicts the next token, has a loss, is trained by gradient descent, and can generate text. It looks at **one** character and guesses the next.

| | |
|---|---|
| Code | `code/stage0_bigram/train.py` in this repo |
| Data | Tiny Shakespeare: 1,115,394 characters, 65 distinct ones |
| Model | one 65 &times; 65 table = 4,225 numbers |
| Result | validation loss 2.488 (random guessing: 4.174) |

<iframe class="viz-frame" src="../interactive/bigram.html" height="2240" loading="lazy" title="The bigram table"></iframe>
<p class="viz-link"><a href="../interactive/bigram.html">Open the bigram table in its own tab</a></p>

## The idea in one picture

"Bigram" means a pair of neighbouring tokens. The model is a table with one row per current character and one column per possible next character. To predict, it finds the row for the current character and reads off 65 numbers.

```
current character "t"  ──►  row "t" of the table  ──►  65 scores  ──►  softmax  ──►  65 probabilities
                                                                                      h 34%, space 24%, o 9%, ...
```

That's the entire model. Everything GPT-1 adds (embeddings, attention, 12 layers) is a smarter way to produce those scores, using more than one previous token.

## The five steps in the code

**1. Text to integers.** The 65 distinct characters are sorted and numbered 0 to 64. The text becomes one long list of 1.1 million integers. The first 90% is for training; the last 10% (validation) is held back to test on text the model has never seen.

**2. The table.** A 65 &times; 65 grid of numbers called *logits*, all starting at 0. `table[a, b]` is the score for "b comes after a".

**3. The loss.** For one pair (current, next), softmax turns the current character's row into probabilities, and the loss is \(-\ln p(\text{the real next character})\). If the model gave the right answer 100%, the loss is 0; if it gave it 1%, the loss is 4.6. Averaged over many pairs this is the **cross-entropy loss**:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i} \ln P(u_i \mid u_{i-1})
$$

**4. The training loop.** Repeat 3,000 times: pick 4,096 random positions in the text, compute the loss on those pairs, ask PyTorch for the gradient (for each of the 4,225 numbers: would raising it make the loss go up or down?), and nudge every number a little in the direction that lowers the loss.

**5. Sampling.** Start from a character, turn its row into probabilities, pick the next character at random in proportion to them, and repeat with the new character. The "Sample the next character" part of the visual above does exactly this, one roll at a time.

## Results

| Measure | Value |
|---|---|
| Loss before training | 4.174 = \(\ln 65\), every character equally likely |
| Training loss after 3,000 steps | 2.455 |
| Validation loss after 3,000 steps | 2.488 |
| Counted table (no training), validation | 2.482 |
| Perplexity \(e^{2.488}\) | 12.0: as unsure as choosing among 12 characters instead of 65 |
| Speed | about 1,100 steps per second, 4.5 million characters per second |
| Training time | 2.7 seconds |
| Peak GPU memory | 514 MB (almost all of it from measuring the loss on the whole text at once; the model itself is 17 KB) |

![Loss curve for stage 0](../assets/stage0-loss.png)

Sample before training (all 65 characters equally likely):

```
?qf;xbDkRZkNdc'wj,ZTkOLlT,ebtK
b:!PjCkMBbzA$3:XaSvgO-33SM:d?gLTa
```

Sample after training:

```
He t dlyong ho ndrkeloiomnte fe, orsthy bens:
IABANged avendesithacest g.
Wigof th I sar Tham me,
```

It has learned word lengths, where spaces and line breaks go, that names in capitals end in a colon, and common letter pairs like "th" and "he". It can't spell a word, because spelling needs more than one character of memory.

## What this stage shows

- **Training rediscovers counting.** You can build the same table without any training by counting how often each character follows each other one (the "Counted from the text" button). Gradient descent, starting from zeros and knowing nothing about counting, ends up at almost the same table: training loss 2.4549 against 2.4546 for counting. For a bigram model, counting *is* the best possible answer, so this is a check that the training loop works.
- **The loss has a floor.** No amount of extra training gets a bigram model below about 2.45. The limit is the model's design (one character of context), not the training. Every later stage lowers this floor by letting the model see more.
- **Validation is slightly worse than training** (2.488 against 2.455). The gap is small because 4,225 numbers can't memorise 1 million characters. It will grow in later stages when the model gets big compared with the data.

## How this connects to GPT-1

!!! note "From the paper"
    GPT-1 is trained to maximise \(\sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)\), where \(k\) is the size of the context window and \(\Theta\) are the parameters, using stochastic gradient descent. The optimizer is Adam, with a maximum learning rate of 2.5e-4. GPT-1's context is 512 tokens.

!!! tip "Interpretation"
    The bigram model is the same objective with \(k = 1\): one token of context instead of 512. The loss, the training loop and the sampling loop in this stage stay the same all the way to GPT-1. What changes is the function between "tokens in" and "scores out": here it is a table lookup, in GPT-1 it is 12 transformer blocks. The paper doesn't describe how to generate text from the model; sampling in proportion to the probabilities is the standard way and is our choice here.

| | Stage 0 | GPT-1 |
|---|---|---|
| Tokens | 65 characters | 40,478 word pieces |
| Context | 1 token | 512 tokens |
| Parameters | 4,225 | about 117 million |
| Loss when guessing randomly | \(\ln 65 = 4.17\) | \(\ln 40{,}478 = 10.6\) |
| Objective, loss, optimizer | next token, cross-entropy, Adam | the same |

## Run it yourself

```
.venv\Scripts\python code\stage0_bigram\train.py
```

It downloads Tiny Shakespeare on the first run, trains in a few seconds, and writes the loss curve, samples and speed numbers to `code/stage0_bigram/results/`. It also rewrites `docs/interactive/bigram-data.js`, so the visual on this page always shows your latest run.

Things to try, one at a time:

- `LEARNING_RATE = 0.3` or `0.003`: how does the loss curve change?
- `BATCH_SIZE = 32`: the curve gets noisier. Why?
- `STEPS = 30000`: does the loss go below the counted table's? (It shouldn't.)

## Next

[Stage 1](stage1-embeddings-mlp.md) replaces the table with learned vectors (embeddings) and a small network, so the model can use several previous characters without the table growing to \(65^3\) or \(65^4\) rows.
