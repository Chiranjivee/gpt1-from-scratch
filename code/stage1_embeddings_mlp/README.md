# Stage 1: embeddings + MLP

Replaces the stage-0 table with a 32-number embedding per character and a two-layer network that reads the last few characters. Explained on the wiki page [`docs/stages/stage1-embeddings-mlp.md`](../../docs/stages/stage1-embeddings-mlp.md).

## Run

From the repo root. The number is how many previous characters the model sees (default 3). Stage 0 must have been run once, because it downloads the data.

```
.venv\Scripts\python code\stage1_embeddings_mlp\train.py 1
.venv\Scripts\python code\stage1_embeddings_mlp\train.py 3
.venv\Scripts\python code\stage1_embeddings_mlp\train.py 8
```

## What it writes

| File | What |
|---|---|
| `results/context<N>/loss.csv` | training and validation loss |
| `results/context<N>/samples.txt` | generated text before and after training |
| `results/context<N>/metrics.json` | final losses, speed, GPU memory |
| `results/context<N>/run.json` | weights and embedding snapshots for the wiki visual |
| `results/loss.png` | validation loss of every context size run so far |
| `docs/interactive/embeddings-mlp-data.js` | all runs combined, for the wiki visual |
| `docs/assets/stage1-loss.png` | copy of the loss plot for the wiki page |

## Result (RTX 3080 Laptop GPU, 2026-12-19)

20,000 steps of 4,096 examples, Adam at 0.003, embedding size 32, hidden size 64.

| Context | Parameters | Train loss | Validation loss | Steps/s | Peak GPU memory |
|---|---|---|---|---|---|
| 1 | 8,417 | 2.456 | 2.487 | 667 | 75 MB |
| 3 | 12,513 | 1.689 | 1.867 | 667 | 93 MB |
| 8 | 22,753 | 1.603 | 1.822 | 644 | 135 MB |

Stage 0 for comparison: validation loss 2.488.
