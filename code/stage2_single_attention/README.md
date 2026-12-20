# Stage 2: one attention layer

One masked self-attention layer (1 head, 64 numbers per character, context 128) with learned position embeddings and nothing after it but the output layer. Explained on the wiki page [`docs/stages/stage2-single-attention.md`](../../docs/stages/stage2-single-attention.md).

## Run

From the repo root. Stage 0 must have been run once, because it downloads the data.

```
.venv\Scripts\python code\stage2_single_attention\train.py
.venv\Scripts\python code\stage2_single_attention\train.py nopos
```

The second line trains the same model without position embeddings.

## What it writes

| File | What |
|---|---|
| `results/<variant>/loss.csv` | training and validation loss |
| `results/<variant>/samples.txt` | generated text before and after training |
| `results/<variant>/metrics.json` | final losses, speed, GPU memory |
| `results/<variant>/run.json` | weights for the wiki visual |
| `results/loss.png` | validation loss of both variants |
| `docs/interactive/single-attention-data.js` | both runs combined, for the wiki visual |
| `docs/assets/stage2-loss.png` | copy of the loss plot for the wiki page |

## Result (RTX 3080 Laptop GPU, 2026-12-19)

10,000 steps of 128 stretches &times; 128 characters, Adam at 0.003.

| Variant | Parameters | Train loss | Validation loss | Steps/s | Characters/s | Peak GPU memory |
|---|---|---|---|---|---|---|
| with positions | 29,057 | 2.241 | 2.325 | 296 | 4.9M | 188 MB |
| no positions | 20,865 | 2.429 | 2.496 | 299 | 4.9M | 188 MB |

For comparison: stage 0 validation loss 2.488, stage 1 (3 characters) 1.867. Attention alone is worse than stage 1; see the wiki page for why.
