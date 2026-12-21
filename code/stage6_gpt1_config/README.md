# Stage 6: GPT-1, timed not trained

GPT-1 at full size (12 blocks, 768 numbers per token, 12 heads, context 512, vocabulary 40,478: 116,534,784 parameters), built from the same block as stages 3 to 5 and timed on random tokens. Nothing is trained. The speed is used to estimate training time on this laptop and on other hardware. Explained on the wiki page [`docs/stages/stage6-gpt1-timing.md`](../../docs/stages/stage6-gpt1-timing.md).

## Run

From the repo root. Needs no data. Takes about 30 minutes; start with a cool GPU.

```
.venv\Scripts\python code\stage6_gpt1_config\benchmark.py
```

## What it writes

| File | What |
|---|---|
| `results/benchmark.json` | parameter counts, the quick timings, and the 25-minute run (speed, temperature, power and clock every 10 seconds) |
| `results/benchmark_own_attention.json` | an earlier 10-minute run that used our hand-written attention for the sustained part |
| `results/speed.png` | speed and temperature over the 25-minute run |
| `docs/interactive/hardware-estimate-data.js` | the same measurements, for the wiki visual |
| `docs/assets/stage6-speed.png` | copy of the plot for the wiki page |

There is no `loss.csv` or `samples.txt` in this stage because nothing is trained.

## Result (RTX 3080 Laptop GPU, 2026-12-20)

Full training steps (forward, loss, backward, Adam update) on random tokens. Windows in Balanced power mode, plugged in, no extra cooling.

Quick timings, 10 steps each:

| Arithmetic | Batch | Attention | Tokens/s | Peak GPU memory |
|---|---|---|---|---|
| fp32 | 4 &times; 512 | ours | 9,310 | 5,562 MB |
| fp32 | 8 &times; 512 | ours | 9,975 | 9,336 MB |
| bf16 | 4 &times; 512 | ours | 15,252 | 5,109 MB |
| bf16 | 8 &times; 512 | ours | 17,534 | 7,814 MB |
| bf16 | 16 &times; 512 | ours | 19,000 | 13,565 MB |
| bf16 | 16 &times; 512 | built-in | 26,924 | 9,548 MB |

Sustained, bf16, 16 &times; 512, built-in attention, 25 minutes:

| | Tokens/s |
|---|---|
| First minute | 22,574 |
| Whole run | 12,817 |
| Last 5 minutes (89 &deg;C, about 66 W) | 10,318 |

First loss 10.76 to 10.78 (random guessing: ln 40,478 = 10.61).

Training time for 100 billion tokens (GPT-1's 100 passes): 43 days at the cool speed, 112 days at the hot speed.

Notes:

- The quick timings started at 72 &deg;C, not from a cold GPU, and each one is only 10 steps. One run, no repeats.
- fp32 was not timed with built-in attention, and batch 16 was not timed in fp32 (it would not fit).
- The earlier 10-minute run with our attention was still slowing down when it ended (7,911 tokens/s over its last 3 minutes), which is why the sustained run was lengthened to 25 minutes.
