# Stage 5: a small GPT

The stage 4 model made ten times larger (6 blocks, 384 numbers per token, 6 heads, vocabulary 8,192: 13,890,816 parameters), trained with four recipes to show what warmup, cosine decay and dropout each do. Explained on the wiki page [`docs/stages/stage5-small-gpt.md`](../../docs/stages/stage5-small-gpt.md).

## Run

From the repo root. Stage 4's `bpe.py` must have been run once, because it downloads the data.

```
.venv\Scripts\python code\stage5_small_gpt\train.py schedule
```

| Argument | Learning rate | Dropout |
|---|---|---|
| `constant_low` | 0.0003, constant | 0 |
| `constant_high` | 0.001, constant (stops after 1,000 steps: it does not learn) | 0 |
| `schedule` | 300 steps of warmup to 0.001, then cosine decay to 0 | 0 |
| `schedule_dropout` (default) | the same schedule | 0.1 |

The first run learns the 8,192-token vocabulary (saved as `tokenizer_8192.json` in stage 4's `data/` folder) and encodes the text. Needs about 4.5 GB of GPU memory.

## What it writes

| File | What |
|---|---|
| `results/<run>/loss.csv` | training loss, validation loss and learning rate every 250 steps |
| `results/<run>/samples.txt` | a generated story |
| `results/<run>/metrics.json` | final and best losses, speed, GPU memory |
| `results/<run>/run.json` | loss history, sample, and the model's guesses on an unseen story |
| `results/loss.png` | training and validation loss of all runs |
| `docs/interactive/small-gpt-data.js` | all runs, for the wiki visual |
| `docs/assets/stage5-loss.png` | copy of the loss plot for the wiki page |

## Result (RTX 3080 Laptop GPU, 2026-12-20)

64 stretches &times; 256 tokens per step, Adam, mixed precision (bf16), one seed. Losses are per token, measured on 600 fixed stretches per split.

| Run | Steps | Train loss | Validation loss | Per character | Steps/s | Peak GPU memory |
|---|---|---|---|---|---|---|
| `constant_low` | 4,000 | 1.707 | 1.769 | 0.437 | 2.0 | 4,298 MB |
| `constant_high` | 1,000 | 5.837 | 5.853 | 1.446 | 1.9 | 4,298 MB |
| `schedule` | 4,000 | 1.507 | 1.610 | 0.398 | 2.1 | 4,298 MB |
| `schedule_dropout` | 4,000 | 1.594 | 1.660 | 0.410 | 2.0 | 4,520 MB |

Speed note: the GPU was thermally throttled for the whole of every run (87 to 89 &deg;C, 50 to 66 W). The first 200 steps on a cool GPU ran at 8.0 steps/s.
