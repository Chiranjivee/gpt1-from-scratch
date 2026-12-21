# Stage 6: GPT-1, timed not trained

Stage 6 builds GPT-1 at its real size and does **not** train it. It measures how fast this laptop can run training steps on it, and turns that speed into an estimate of how long a full training run would take, here and on other hardware.

Nothing new is added to the model. It is the stage 5 code with four numbers changed: 12 blocks instead of 6, 768 numbers per token instead of 384, context 512 instead of 256, and GPT-1's vocabulary of 40,478.

| | |
|---|---|
| Code | `code/stage6_gpt1_config/benchmark.py` |
| Data | none: the tokens are random numbers, because only the clock matters |
| Model | 12 blocks, 12 heads, 768 numbers per token, context 512, vocabulary 40,478: 116,534,784 numbers |
| Result | 26,924 tokens per second while cool, 10,318 once hot. GPT-1's original run would take this laptop about 3.7 months |

<iframe class="viz-frame" src="../interactive/hardware-estimate.html" height="2520" loading="lazy" title="How long would GPT-1 take to train?"></iframe>
<p class="viz-link"><a href="../interactive/hardware-estimate.html">Open the hardware estimate visual in its own tab</a>.</p>

## The idea in one picture

```
                    tokens to train on
training time  =  ──────────────────────
                    tokens per second

tokens to train on   a choice.  GPT-1: about 100 billion (100 passes over about 1 billion)
tokens per second    a measurement.  Run real training steps on the real model, read the clock

this laptop, cool:   100,000,000,000 ÷ 26,924  =  43 days
this laptop, hot:    100,000,000,000 ÷ 10,318  = 112 days
```

A training step costs the same whether the tokens are real text or random numbers: the same multiplications happen either way. So the speed can be measured in minutes, without data and without waiting for the model to learn anything.

## What is new in the code

- **The GPT-1 settings.** `LAYERS, HEADS = 12, 12`, `D = 768`, `CONTEXT = 512`, `VOCAB = 40478`. The block is the one from stage 3 with stage 5's dropout.
- **A timing function.** `one_step` does a complete training step (forward, loss, backward, update) on random tokens and waits for the GPU to finish before the clock is read.
- **A quick sweep.** A few steps at each batch size, in 32-bit and in 16-bit arithmetic, recording tokens per second and peak memory.
- **One comparison with PyTorch's built-in attention**, a function that does the same four steps we wrote by hand in stage 2 (score, mask, softmax, mix).
- **A sustained run.** The fastest setting for 25 minutes, logging speed, temperature and power every 10 seconds, because a laptop slows down as it heats up.

There is no loss curve and no sample text in this stage, because nothing is trained. The one loss it records is the very first one, as a check that the model is built correctly.

## Where the 116,534,784 numbers are

| Part | Numbers |
|---|---|
| Token table (40,478 &times; 768), shared with the output layer | 31,087,104 |
| Position table (512 &times; 768) | 393,216 |
| One block: attention 2,362,368 + feed-forward 4,722,432 + two LayerNorms 3,072 | 7,087,872 |
| 12 blocks | 85,054,464 |
| **Total** | **116,534,784** |

Two checks that this is the right model:

- The count matches the figure usually quoted for GPT-1, about 117 million.
- An untrained model should guess evenly among all 40,478 tokens, which gives a loss of ln(40,478) = 10.61. The measured first loss was 10.76 to 10.78.

## Measurement 1: quick timings

A few seconds per row, before heat builds up. A batch of "16 &times; 512" is 16 stretches of 512 tokens processed together.

| Arithmetic | Batch | Attention | Tokens per second | Peak GPU memory |
|---|---|---|---|---|
| 32-bit | 4 &times; 512 | ours | 9,310 | 5.4 GB |
| 32-bit | 8 &times; 512 | ours | 9,975 | 9.1 GB |
| 16-bit | 4 &times; 512 | ours | 15,252 | 5.0 GB |
| 16-bit | 8 &times; 512 | ours | 17,534 | 7.6 GB |
| 16-bit | 16 &times; 512 | ours | 19,000 | 13.2 GB |
| 16-bit | 16 &times; 512 | built-in | **26,924** | 9.3 GB |

Three things to read off:

- **16-bit arithmetic is worth 1.8 times** at the same batch size (17,534 against 9,975). This is the mixed precision from stage 5.
- **PyTorch's built-in attention is 1.4 times faster and uses 30% less memory** than our hand-written version, for the same result.
- **Memory limits the batch.** With our attention, 16 stretches already use 13.2 of the 16 GB, so 32 would not fit. The paper's batch of 64 would need roughly 31 GB with built-in attention, extrapolating the straight line in the visual.

!!! tip "Interpretation"
    Our attention code builds a 512 &times; 512 table of scores for each of the 12 heads in each of the 12 blocks, then makes a masked copy and a softmax copy of it, and keeps them all for the backward pass. The built-in function is written to avoid most of those copies. That would explain both the speed and the memory difference, but this stage did not test the explanation.

## Measurement 2: 25 minutes at full load

![Speed and GPU temperature over a 25-minute run](../assets/stage6-speed.png)

| When | Tokens per second | GPU |
|---|---|---|
| First 10 seconds | 25,360 | 80 &deg;C, 104 W |
| First minute, average | 22,574 | 80 to 83 &deg;C, about 86 W |
| Minutes 2 to 5, average | 17,037 | 88 &deg;C, about 79 W |
| Minutes 10 to 20, average | 11,051 | 88 to 89 &deg;C, about 67 W |
| Last 5 minutes, average | **10,318** | 89 &deg;C, about 66 W |

The GPU reaches its temperature limit of 88 to 89 &deg;C within two minutes. From then on it protects itself by drawing less power and running its clock slower (from about 1,400 MHz down to about 500 MHz). The speed falls to about 11,000 tokens per second by minute 10 and then drifts down slowly, to 10,318 over the last 5 minutes: 38% of the cool speed. It was still creeping down when the run ended, so a run of days could be a little slower again.

Windows was in its Balanced power mode, the laptop was plugged in and on a desk with no extra cooling. Stages 4 and 5 saw the same slowdown.

## The estimate for this laptop

| Plan | Tokens | Hot (as it runs today) | Cool (if it could be kept cool) |
|---|---|---|---|
| One pass over a BooksCorpus-size text | 1 billion | 27 hours | 10 hours |
| About 20 tokens per parameter | 2.3 billion | 2.6 days | 24 hours |
| A longer run | 10 billion | 11 days | 4.3 days |
| GPT-1's original run: 100 passes | 100 billion | 112 days (3.7 months) | 43 days |

"Hot" is measured over minutes 20 to 25. "Cool" is also measured, but only for the first seconds: holding it for days would need cooling this laptop does not have. The true figure for a real run lies between the two columns and probably near the hot one.

The paper's batch of 64 &times; 512 does not fit in 16 GB, so a real run would process 4 batches of 16 and add up their gradients before each update. That gives the same update as one batch of 64 and costs no extra time.

!!! tip "Interpretation"
    The earlier hardware page guessed 20 trillion arithmetic operations per second for this GPU. A step costs about 6 operations per weight per token, 697 million per token for this model. So the measured speeds are 18.8 trillion per second cool and 7.2 trillion hot. The guess was right for a cool GPU and 2.8 times too optimistic for a run that lasts longer than two minutes.

## Other hardware

No other machine was measured. Each row below is this laptop's cool speed (26,924 tokens per second) multiplied by a factor taken from published comparisons. The visual shows the reasoning for each row and lets you change the factor.

| Machine | Factor (range) | 100 billion tokens | 2.3 billion tokens | Basis |
|---|---|---|---|---|
| This laptop, hot | 0.38 | 3.7 months | 2.6 days | measured |
| This laptop, cool | 1 | 6.1 weeks | 24 hours | measured (first seconds only) |
| **Mac Studio, M5 Max, 128 GB** | **0.5 (0.3 to 0.9)** | **12 weeks (7 weeks to 4.7 months)** | **47 hours (26 hours to 3.3 days)** | rough estimate |
| Desktop with RTX 4090 | 2.5 (2.0 to 3.1) | 17 days (14 to 21) | 9.5 hours | estimate |
| Desktop with RTX 5090 | 3.0 (2.2 to 4.5) | 14 days (10 to 20) | 7.9 hours | estimate |
| One NVIDIA H100 | 6 (4.5 to 8) | 7 days (5 to 10) | 4 hours | estimate |
| OpenAI's 8 GPUs in 2018 | 1.4 | 1 month | 17 hours | reported by OpenAI |

### The Mac Studio in particular

!!! warning "A reasoned guess, not a measurement"
    I found no published measurement of transformer *training* speed on an M5 Max. Published M5 numbers are for running finished models (tokens generated per second), which is a different workload.

The estimate has two steps.

1. **Start from the laptop's 32-bit speed, not its 16-bit speed.** On NVIDIA GPUs, 16-bit arithmetic runs on special circuits and is where most of the speed comes from: in 32-bit this laptop manages 9,975 tokens per second, 37% of its best. A 2025 study of M2-generation Macs ([Feng et al.](https://arxiv.org/abs/2501.14925)) found that 16-bit gave Apple GPUs almost no benefit in matrix multiplication with PyTorch and 20 to 30% with Apple's MLX library.
2. **Assume the M5 Max GPU is between about equal to and 2.5 times this laptop's GPU at 32-bit work.** General GPU benchmarks put the M5 Max well ahead of a 2021 laptop GPU, but the same study found Macs training 3 to 4 times slower than NVIDIA GPUs of similar price, mostly because the low-level matrix routines are less tuned.

That gives 0.3 to 0.9 times this laptop's cool speed, with 0.5 as the middle: about 13,500 tokens per second.

Two things work in the Mac's favour that the factor alone does not show:

- **It should not slow down when hot.** The study saw no heat throttling on Macs. So against the laptop *as it runs today*, the Mac's middle estimate is about 1.3 times faster, with a range of 0.8 to 2.3 times.
- **The whole batch fits.** With 128 GB, the paper's batch of 64 &times; 512 (about 31 GB) fits in one piece.

And one thing that does not help: **128 GB does not make training faster.** Memory decides how big a model and batch fit. Speed is decided by how many multiplications per second the GPU does. GPT-1 needs about 2 GB for its weights and optimizer, which fits on almost anything. The large memory matters for *running* models far bigger than GPT-1, which is what these machines are mostly bought for.

To replace the guess with a number, run this stage's script on the Mac with `device = "mps"`. It needs no data and takes half an hour.

### The other rows

- **RTX 4090**: Lambda measured it at 1.3 to 1.8 times an RTX 3090 for 16-bit training ([Lambda benchmark](https://lambdalabs.com/blog/nvidia-rtx-4090-vs-rtx-3090-deep-learning-benchmark)). A desktop RTX 3090 is taken as 1.5 to 1.7 times this laptop GPU, which is an assumption.
- **RTX 5090**: published comparisons with the 4090 disagree, from 6% to almost 50% faster for training, so the range is wide.
- **H100**: a 2026 test at [Harvard's Kempner Institute](https://handbook.eng.kempnerinstitute.harvard.edu/technical_blog/choosing_gpu_partition.html) measured it at about 2.5 times an A100 on a small transformer training step. The A100 is taken as roughly equal to an RTX 4090, also an assumption.

Desktop and data-centre GPUs are assumed not to throttle.

## How this connects to GPT-1

!!! note "From the paper"
    GPT-1 was trained for 100 passes over BooksCorpus with batches of 64 stretches of 512 tokens. OpenAI's [blog post](https://openai.com/research/language-unsupervised) says the pre-training took 1 month on 8 GPUs.

!!! tip "Interpretation"
    If BooksCorpus is about 1 billion tokens (the paper does not state the token count; see [the dataset page](../gpt1/dataset.md)), 100 passes is about 100 billion tokens, and one month on 8 GPUs works out to about 38,000 tokens per second, or 4,800 per GPU. That is 1.4 times this laptop when cool. One laptop GPU from 2021 comes to 70% of eight workstation GPUs from 2018, helped by 16-bit arithmetic, which GPUs of that time had no special circuits for. The two numbers landing this close is also a sign that the timing method is sound.

| | GPT-1 in 2018 | This laptop |
|---|---|---|
| Hardware | 8 GPUs | 1 laptop GPU, 16 GB |
| Speed | about 38,000 tokens per second (derived) | 26,924 cool, 10,318 hot (measured) |
| 100 billion tokens | 1 month (reported) | 1.4 to 3.7 months |
| Batch of 64 &times; 512 | in one piece across the GPUs | 4 pieces of 16, gradients added up |

## What this stage shows

- **The model is about 50 lines.** Going from the 117,000-parameter model of stage 3 to GPT-1 changed four settings and no ideas.
- **GPT-1 fits on a laptop.** The weights are small. Memory is used by the batch, and a smaller batch with added-up gradients gets around that.
- **Time is the real limit.** Three to four months for the original recipe; one to three days for a modern, shorter one.
- **Heat matters as much as the choice of GPU.** This laptop loses 62% of its speed to heat. Getting all of that back would be a 2.6 times gain; the Mac Studio's middle estimate is 1.3 times.
- **Measure, then estimate.** A two-minute test would have reported 21,000 tokens per second. The 25-minute test reports 10,300.

## Run it yourself

```
.venv\Scripts\python code\stage6_gpt1_config\benchmark.py
```

Takes about 30 minutes, most of it the sustained run. Close other programs that use the GPU first. Start with a cool GPU, or the quick timings will already be slowed down.

Things to try, one at a time:

- `SUSTAINED_SECONDS = 120` for a fast check of the quick timings only.
- Windows' "Best performance" power mode, or a cooling pad: does the hot speed move?
- In the visual, pick "2.3 billion" and compare the laptop when hot with the Mac Studio's range.

## Next

This is the last stage of the [roadmap](../roadmap.md). The part of GPT-1 that the stages did not build is the second half of the paper: fine-tuning the pre-trained model on a task. Its settings are listed in the [training recipe](../gpt1/training-recipe.md). The updated numbers for this machine are on [Training on my laptop](../scaling/my-hardware.md).
