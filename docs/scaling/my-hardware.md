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
| Activations | Depends on batch size and context; use gradient accumulation to fit |

Yes, with room to spare. GPT-1's batch of 64 &times; 512 tokens can be done as, say, 8 micro-batches of 8 sequences, adding up the gradients before each update.

## How long would it take?

!!! tip "Estimates, not benchmarks"
    Compute &asymp; 6 &times; 116.5M &times; tokens. Assuming about 20 trillion operations per second achieved with mixed precision (bf16/fp16), which is a guess for this GPU:

    | Plan | Tokens | Time |
    |---|---|---|
    | Stage 4 (1.35M params) | 100M | minutes |
    | Stage 5 (13.9M params) | 300M | about 20 minutes |
    | GPT-1 size, efficient (about 20 tokens per parameter) | 2.3B | about 22 hours |
    | GPT-1 size, longer run | 10B | about 4 days |
    | Copying GPT-1's original run (about 100B token passes) | about 100B | weeks |

    Replace the 20 TFLOPS with the speed measured at stage 5 to tighten these numbers.

## Practical notes

- **Heat**: hours at full load will make the laptop throttle (slow itself down). Use a cooling pad, keep it plugged in, and set Windows to its best performance power mode.
- **Checkpoints**: save every 30 to 60 minutes so a crash or reboot costs little.
- **Mixed precision**: train in bf16/fp16 with `torch.autocast`; it roughly doubles speed on RTX 30-series tensor cores.
- **Data on disk**: tokenize the dataset once into a binary file of token ids and stream from it, instead of tokenizing during training.
- **Start tiny**: always confirm a stage-2 or stage-3 model trains (loss drops, samples improve) before spending a day on stage 6.
