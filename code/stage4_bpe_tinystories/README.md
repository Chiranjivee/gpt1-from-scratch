# Stage 4: word pieces and TinyStories

A byte-pair-encoding tokenizer written from scratch, and the stage 3 transformer (now 4 blocks, 128 numbers per token, context 256) trained on TinyStories. Explained on the wiki page [`docs/stages/stage4-bpe-tinystories.md`](../../docs/stages/stage4-bpe-tinystories.md).

## Run

From the repo root:

```
.venv\Scripts\python code\stage4_bpe_tinystories\bpe.py
.venv\Scripts\python code\stage4_bpe_tinystories\train.py 4096
```

`bpe.py` downloads the first 100 MB of `TinyStoriesV2-GPT4-train.txt` and the 22.5 MB validation file from Hugging Face (`roneneldan/TinyStories`) into `data/`, which is not in git, and learns 4,015 merges (under 20 seconds).

`train.py` takes the tokens to use:

| Argument | Tokens | Vocabulary | Parameters |
|---|---|---|---|
| `chars` | single characters (no merges) | 81 | 836,224 |
| `1024` | the first 943 merges | 1,024 | 956,928 |
| `4096` | all 4,015 merges | 4,096 | 1,350,144 |
| `4096 untied` | same, with a separate output table | 4,096 | 1,874,432 |

The first run with each vocabulary also encodes the text to `data/<split>_<vocabulary>.npy`, which takes a minute or two.

## What it writes

| File | What |
|---|---|
| `data/tokenizer.json` | the characters, the merges in order, and word counts |
| `results/<run>/loss.csv` | training and validation loss per token |
| `results/<run>/samples.txt` | a generated story |
| `results/<run>/metrics.json` | final losses (per token and per character), speed, GPU memory |
| `results/<run>/run.json` | loss history, sample, and the model's guesses on an unseen story |
| `results/loss.png` | validation loss per character for all runs |
| `results/4096_lr0.001_failed/loss.csv` | the first attempt at learning rate 0.001, which did not learn |
| `docs/interactive/bpe-tinystories-data.js` | merges and all runs, for the wiki visual |
| `docs/assets/stage4-loss.png` | copy of the loss plot for the wiki page |

## Result (RTX 3080 Laptop GPU, 2026-12-20)

6,000 steps of 64 stretches &times; 256 tokens, Adam at 0.0003, one seed.

| Run | Parameters | Characters per token | Train loss | Validation loss | Per character | Steps/s | Peak GPU memory |
|---|---|---|---|---|---|---|---|
| `chars` | 836,224 | 1.00 | 1.043 | 1.055 | 1.056 | 10.1 | 1,856 MB |
| `1024` | 956,928 | 3.28 | 2.145 | 2.114 | 0.645 | 7.2 | 1,290 MB |
| `4096` | 1,350,144 | 3.94 | 2.218 | 2.239 | 0.568 | 7.4 | 2,282 MB |
| `4096 untied` | 1,874,432 | 3.94 | 2.094 | 2.127 | 0.539 | 5.2 | 2,290 MB |

Losses are measured on 1,000 fixed stretches per split, not on the full data.

Speed note: the GPU was thermally throttled during these runs (89 &deg;C, 63 to 75 W). A 200-step test on a cool GPU ran the `4096` model at 22 steps/s. Treat the steps/s column as a lower bound, and don't compare its rows: the amount of throttling changed from run to run.
