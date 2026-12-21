# Training on my laptop

## The machine

| Part | Spec |
|---|---|
| Computer | Alienware laptop, Windows |
| GPU | NVIDIA GeForce RTX 3080 Laptop GPU, 16 GB video memory |
| CPU | Intel Core i9-11980HK (8 cores) |
| RAM | 32 GB |

## Does GPT-1 fit?

| Item | Size for 117M parameters |
|---|---|
| Weights (fp32) | 0.47 GB |
| Gradients | 0.47 GB |
| Adam state (two values per weight) | 0.93 GB |
| **Weights + gradients + optimizer** | **about 1.9 GB** |
| Everything, at a batch of 16 &times; 512 (measured, bf16) | 9.3 GB with PyTorch's built-in attention, 13.2 GB with our hand-written one |

Yes. The weights are small; the batch is what fills the memory. GPT-1's batch of 64 &times; 512 tokens would need about 31 GB, so here it is done as 4 batches of 16, adding up the gradients before each update.

## How fast is it?

Measured in [stage 6](../stages/stage6-gpt1-timing.md) by running real training steps on the full-size model with random tokens (RTX 3080 Laptop GPU, bf16, batch 16 &times; 512, built-in attention, Windows in Balanced power mode, 2026-12-20).

| | Tokens per second | Arithmetic operations per second |
|---|---|---|
| Cool (first seconds) | 26,924 | 18.8 trillion |
| First minute | 22,574 | 15.7 trillion |
| **Hot (after 20 minutes at 89 &deg;C)** | **10,318** | **7.2 trillion** |

The GPU reaches its temperature limit within two minutes and then runs at 38% of its cool speed.

## How long would it take?

Time = tokens &divide; tokens per second.

| Plan | Tokens | Hot (as it runs today) | Cool (if it could be kept cool) |
|---|---|---|---|
| GPT-1 size, one pass over a BooksCorpus-size text | 1B | 27 hours | 10 hours |
| GPT-1 size, efficient (about 20 tokens per parameter) | 2.3B | 2.6 days | 24 hours |
| GPT-1 size, longer run | 10B | 11 days | 4.3 days |
| Copying GPT-1's original run (about 100B token passes) | about 100B | 3.7 months | 6 weeks |

!!! tip "Interpretation"
    Before stage 6 this page assumed 20 trillion operations per second. That matches the cool speed (18.8) and is 2.8 times too optimistic once the laptop is hot, which it is for any run longer than two minutes.

For other machines, including a Mac Studio with an M5 Max, see the [hardware estimate visual](../interactive/hardware-estimate.html). Those figures are estimates scaled from the measurements above, not measurements.

## Practical notes

- **Heat**: this is the biggest factor on this machine: it costs 62% of the speed. A cooling pad and Windows' best performance power mode are the first things to try; neither has been tested here yet.
- **Checkpoints**: save every 30 to 60 minutes so a crash or reboot costs little.
- **Mixed precision**: train in bf16 with `torch.autocast`: measured 1.8 times faster at the same batch size.
- **Built-in attention**: `F.scaled_dot_product_attention` does what our hand-written attention does, measured 1.4 times faster with 30% less memory.
- **Data on disk**: tokenize the dataset once into a binary file of token ids and stream from it, instead of tokenizing during training.
- **Start tiny**: always confirm a stage-2 or stage-3 model trains (loss drops, samples improve) before spending a day on stage 6.
