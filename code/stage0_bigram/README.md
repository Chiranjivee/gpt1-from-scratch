# Stage 0: character-level bigram model

One 65 &times; 65 table trained to predict the next character of Tiny Shakespeare from the current one. Explained on the wiki page [`docs/stages/stage0-bigram.md`](../../docs/stages/stage0-bigram.md).

## Run

From the repo root (after the one-time setup in [`code/README.md`](../README.md)):

```
.venv\Scripts\python code\stage0_bigram\train.py
```

## What it writes

| File | What |
|---|---|
| `data/input.txt` | Tiny Shakespeare, downloaded on first run (not in git) |
| `results/loss.png`, `results/loss.csv` | training and validation loss |
| `results/samples.txt` | generated text before and after training |
| `results/metrics.json` | final losses, speed, GPU memory |
| `docs/interactive/bigram-data.js` | the table and loss curve for the wiki visual |
| `docs/assets/stage0-loss.png` | copy of the loss plot for the wiki page |

## Result (RTX 3080 Laptop GPU, 2026-12-19)

| | |
|---|---|
| Parameters | 4,225 |
| Loss at step 0 | 4.174 (= ln 65) |
| Train / validation loss at step 3,000 | 2.455 / 2.488 |
| Counted table, train / validation | 2.455 / 2.482 |
| Speed | about 1,100 steps/s, 4.5M characters/s |
| Peak GPU memory | 514 MB (from full-text loss measurement) |
