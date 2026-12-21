# Stage 5: a small GPT

Stage 5 makes the model ten times larger and adds the **training recipe** that GPT-1 uses: a learning rate that warms up and then decays, and dropout. Nothing changes inside the block.

Stage 4 ended with a warning: its 4-block model refused to learn at a learning rate of 0.001. This stage picks that up. The same 13.9-million-parameter model was trained four times, each run switching on one more piece of the recipe.

| | |
|---|---|
| Code | `code/stage5_small_gpt/train.py` (reuses stage 4's tokenizer code) |
| Data | TinyStories, the same 100 MB, cut into 8,192 word pieces: 25.4 million tokens |
| Model | 6 blocks, 6 heads, 384 numbers per token, context 256, vocabulary 8,192: 13,890,816 numbers |
| Result | best run: validation loss 1.610 per token, 0.398 per character (stage 4: 0.568) |

<iframe class="viz-frame" src="../interactive/small-gpt.html" height="2660" loading="lazy" title="A small GPT and its training recipe"></iframe>
<p class="viz-link"><a href="../interactive/small-gpt.html">Open the small GPT visual in its own tab</a>.</p>

## The idea in one picture

```
learning rate
   0.001 ┤      ╭────╮
         │     ╱      ╲___              warmup: 300 steps from 0 up to the peak
         │    ╱           ╲___          cosine: a smooth slide from the peak down to 0
         │   ╱                ╲____
       0 ┼──╱──────────────────────╲──
         0  300                   4,000   training step

dropout (training only)
   numbers flowing through:   0.4  1.1  0.5  0.8  0.6  0.9  0.2  0.7
   10% switched off at random: 0.4  1.2   0   0.9  0.7  1.0  0.2  0.8     (the rest scaled up by 1/0.9)
   a different random set at every step; none switched off when measuring or writing
```

## What is new in the code

1. **A bigger model.** 6 blocks instead of 4, 384 numbers per token instead of 128, 6 heads, and a vocabulary of 8,192. The tokenizer is stage 4's code asked for twice as many merges; the first 4,015 merges are identical.
2. **The learning-rate schedule.** One function, `learning_rate_at(step)`, and one line in the training loop that hands its value to the optimizer before each update.
3. **Dropout** in three places, as in GPT-1: on the embeddings, on the attention weights, and on what each attention and feed-forward part adds back.
4. **`model.eval()` and `model.train()`.** Dropout must be off when measuring the loss or writing text. These two calls switch it.
5. **Mixed precision.** Most of the arithmetic runs in 16-bit numbers instead of 32-bit. This changes speed and memory, not the model. Without it this stage would take about twice as long.

## Where the 13,890,816 numbers are

| Part | Shape | Parameters | Share |
|---|---|---|---|
| Token embedding (also the output layer) | 8,192 &times; 384 | 3,145,728 | 23% |
| Position embedding | 256 &times; 384 | 98,304 | 1% |
| 6 blocks | 6 &times; 1,774,464 | 10,646,784 | 77% |
| **Total** | | **13,890,816** | |

One block here has more numbers than the whole stage 4 model. The count grows with the *square* of the width: tripling 128 to 384 makes each block 9 times larger. The token table's share fell from 39% to 23% even though the vocabulary doubled.

## The experiment: one model, four recipes

Every run: 64 stretches &times; 256 tokens per step, Adam, the same seed, 4,000 steps (2.6 passes over the training text).

| Recipe | Training loss | Validation loss | Gap | Loss per character |
|---|---|---|---|---|
| 1. Constant 0.0003 (stage 4's recipe) | 1.707 | 1.769 | 0.062 | 0.437 |
| 2. Constant 0.001 | 5.837 | 5.853 | | 1.446 |
| 3. Warmup + cosine, peak 0.001 | 1.507 | **1.610** | 0.102 | **0.398** |
| 4. &hellip; + dropout 0.1 (the full GPT-1 recipe) | 1.594 | 1.660 | 0.066 | 0.410 |

Run 2 was stopped after 1,000 steps because it was not learning.

![Loss curves for stage 5](../assets/stage5-loss.png)

**Run 2 against run 3 is the main result.** Both use a learning rate of 0.001. Without warmup the loss drops to 5.86 within 250 steps and stays there (5.85 at step 1,000). That is the same failure as in stage 4: guessing tokens from their frequency alone scores 5.83 on this data. With 300 steps of warmup the same learning rate trains well and gives the best model. The only difference between a useless model and the best one is how the first 300 steps were taken.

**Run 1 against run 3.** The safe constant rate works, but it is slower all the way: 2.36 against 2.03 after 1,000 steps, 1.77 against 1.61 at the end. Warmup is what makes the larger steps usable, and the decay lets the model settle at the end.

**Run 3 against run 4: dropout did not help here.** It did what it is meant to do: the gap between training and validation loss shrank from 0.102 to 0.066. But the validation loss itself is slightly *worse* (1.660 against 1.610). In 4,000 steps the model sees the training text only 2.6 times, so it has barely begun to memorize, and dropout mostly slows learning down.

!!! tip "Interpretation"
    Dropout is insurance against memorizing, and insurance costs something. It pays when the model would otherwise overfit: a large model, a small dataset, many passes. GPT-1 trained for 100 passes over its data; these runs make 2.6. I expect dropout to win if this model is trained several times longer on the same 100 MB, because the gap in run 3 is growing (0.034 at step 1,000, 0.069 at 2,000, 0.102 at 4,000). That is a prediction from the trend, not something I measured.

    Why warmup works is discussed on the [training recipe page](../gpt1/training-recipe.md): at the start the weights are random and Adam's running averages are empty, so the first updates are unreliable, and large unreliable updates can push the model into a state it doesn't leave. I measured that the failure happens and that warmup prevents it, not the mechanism.

## Bigger model, better stories

| | Stage 4 | Stage 5 (run 3) |
|---|---|---|
| Parameters | 1,350,144 | 13,890,816 |
| Loss per character | 0.568 | 0.398 |
| Average probability given to the real next token (same unseen story) | 54% | 63% |

Sample from run 3:

```
Once upon a time, there was a red bird. This bird loved to fly in the sky. It
was a very important thing to be. The bright bird had a new nest where it lived.
He thought the best thing the nest was his.
One day, a big bird saw the purple bird with its beak. The bird looked up at
the blue bird and said, "Why are you so happy?" The bird said, "I am happy to
see you. I am glad because I was here with the bird bread."
The big bird and the little bird became friends. They played in the sky
together every day.
```

Stage 4's sample was grammatical nonsense ("One ice cream crystal had a big space"). This one has characters that stay in the story, a conversation and a resolution. It is not yet consistent: the bird changes colour from sentence to sentence, and "bird bread" means nothing.

This comparison is not a clean test of size. Between the two stages the vocabulary, the learning-rate recipe and the number of steps (6,000 against 4,000) also changed.

## Speed and memory

| | Steps/s | Tokens/s | Peak GPU memory | Time for 4,000 steps |
|---|---|---|---|---|
| Measured over full runs (GPU throttled) | 2.0 | 33,000 | 4.3 GB (4.5 GB with dropout) | 33 minutes |
| First 200 steps on a cool GPU | 8.0 | 131,000 | 4.3 GB | would be about 8 minutes |

The laptop GPU again ran at 87 to 89 &deg;C and 50 to 66 W for the whole of each run, a quarter of its speed when cool. Both lines are real measurements; which one applies depends on cooling. This is the main uncertainty going into the hardware estimate of stage 6.

## What this stage shows

- **Warmup is the difference between a model that trains and one that doesn't**, at the same peak learning rate.
- **A schedule with a higher peak beats a safe constant rate** by 0.16 in validation loss over the same number of steps.
- **Dropout narrowed the gap but did not improve validation loss** in a run this short.
- **Ten times the parameters** took the loss per character from 0.57 to 0.40, and the stories from grammatical to mostly coherent.
- **Each block grows with the square of the width**, which is where the parameters of large models are.

One seed per run, as before. The differences here (0.05 to 0.16) are larger than the ones I declined to rank in stage 3, but I still haven't measured the seed-to-seed spread.

## How this connects to GPT-1

!!! note "From the paper"
    GPT-1 was trained with Adam at a maximum learning rate of 2.5e-4. The learning rate was increased linearly from zero over the first 2,000 updates and annealed to 0 using a cosine schedule. Training ran for 100 epochs on minibatches of 64 randomly sampled, contiguous sequences of 512 tokens. Residual, embedding and attention dropouts were applied with a rate of 0.1 for regularization. A modified version of L2 regularization was also used, with w = 0.01 on all non-bias or gain weights.

!!! tip "Interpretation"
    Run 4 is that recipe at small scale: linear warmup, cosine decay to zero, dropout 0.1 in the same three places, batches of 64 contiguous stretches. Two things differ. Our peak is 4 times higher (0.001 against 0.00025), which a smaller model tolerates, and our warmup is 300 steps where GPT-1 uses 2,000. And the L2 regularization (weight decay) is left out; it is another guard against memorizing and would matter for the same reason dropout does.

| | Stage 5 | GPT-1 |
|---|---|---|
| Blocks &times; heads | 6 &times; 6 | 12 &times; 12 |
| Numbers per token | 384 | 768 |
| Numbers per head | 64 | 64 |
| Context | 256 tokens | 512 tokens |
| Vocabulary | 8,192 | 40,478 |
| Peak learning rate | 0.001 | 0.00025 |
| Warmup | 300 steps | 2,000 steps |
| Decay | cosine to 0 | cosine to 0 |
| Dropout | 0.1 | 0.1 |
| Weight decay | none | 0.01 |
| Passes over the data | 2.6 | 100 |
| Parameters | 13.9 million | about 117 million |

Each head now works on 64 numbers, the same as in GPT-1. From here to GPT-1 nothing new is added: twice the depth, twice the width, twice the context and five times the vocabulary give 8.4 times the parameters.

## Run it yourself

```
.venv\Scripts\python code\stage5_small_gpt\train.py schedule
```

Replace `schedule` with `constant_low`, `constant_high` or `schedule_dropout` for the other runs. The first run learns the 8,192-token vocabulary and encodes the text (a few minutes). Stage 4's `bpe.py` must have downloaded the data. Each full run takes 8 to 35 minutes depending on how hot the GPU gets, and needs about 4.5 GB of GPU memory.

Things to try, one at a time:

- `STEPS = 16000` for `schedule` and `schedule_dropout`: does dropout win once the model has seen the text ten times?
- `WARMUP = 50`: how short can the warmup be before the high learning rate fails again?
- In the visual, move the warmup slider to 0 and compare the shape with the "Constant 0.001" line.

## Next

[Stage 6](stage6-gpt1-timing.md) builds GPT-1 at full size and does not train it. It times a few dozen steps on this laptop and uses that to estimate how long training would take here and on other hardware, including a Mac Studio.
