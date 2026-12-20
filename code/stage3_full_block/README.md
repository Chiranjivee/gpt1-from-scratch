# Stage 3: the full transformer block

The stage 2 attention layer with the rest of the block built around it: residual connections, a feed-forward layer, LayerNorm, 4 heads, and a second block. The parts are added one at a time so each can be measured. Explained on the wiki page [`docs/stages/stage3-full-block.md`](../../docs/stages/stage3-full-block.md).

## Run

From the repo root. Stage 0 must have been run once, because it downloads the data.

```
.venv\Scripts\python code\stage3_full_block\train.py
.venv\Scripts\python code\stage3_full_block\train.py 3_feedforward
```

With no argument it trains the finished model, `6_two_layers` (about 3 minutes). The argument picks another version:

| Name | Blocks | Heads | Residual | Feed-forward | LayerNorm |
|---|---|---|---|---|---|
| `1_attention` | 1 | 1 | | | |
| `2_residual` | 1 | 1 | yes | | |
| `3_feedforward` | 1 | 1 | yes | yes | |
| `4_layernorm` | 1 | 1 | yes | yes | yes |
| `5_four_heads` | 1 | 4 | yes | yes | yes |
| `6_two_layers` | 2 | 4 | yes | yes | yes |
| `full_no_residual` | 2 | 4 | | yes | yes |
| `full_no_feedforward` | 2 | 4 | yes | | yes |
| `full_no_layernorm` | 2 | 4 | yes | yes | |
| `full_one_head` | 2 | 1 | yes | yes | yes |

## What it writes

| File | What |
|---|---|
| `results/<version>/loss.csv` | training and validation loss |
| `results/<version>/samples.txt` | generated text after training |
| `results/<version>/metrics.json` | final losses, speed, GPU memory |
| `results/<version>/run.json` | loss history, sample, and where each head looks on average |
| `results/<version>/weights.json` | the trained weights (not in git) |
| `results/loss.png` | validation loss of versions 1 to 6 |
| `docs/interactive/full-block-data.js` | all runs, plus the finished model's weights, for the wiki visual |
| `docs/assets/stage3-loss.png` | copy of the loss plot for the wiki page |

## Result (RTX 3080 Laptop GPU, 2026-12-19)

10,000 steps of 128 stretches &times; 128 characters, Adam at 0.003, one seed.

| Version | Parameters | Train loss | Validation loss | Steps/s | Characters/s | Peak GPU memory |
|---|---|---|---|---|---|---|
| `1_attention` | 33,217 | 2.255 | 2.330 | 326 | 5.35M | 188 MB |
| `2_residual` | 33,217 | 2.072 | 2.182 | 300 | 4.91M | 188 MB |
| `3_feedforward` | 66,305 | 1.561 | 1.768 | 214 | 3.50M | 236 MB |
| `4_layernorm` | 66,561 | 1.524 | 1.757 | 189 | 3.10M | 236 MB |
| `5_four_heads` | 66,561 | 1.459 | 1.693 | 135 | 2.22M | 380 MB |
| `6_two_layers` | 116,545 | 1.352 | 1.643 | 58 | 0.95M | 509 MB |
| `full_no_residual` | 116,545 | 1.454 | 1.691 | 51 | 0.84M | 509 MB |
| `full_no_feedforward` | 50,369 | 1.567 | 1.775 | 64 | 1.04M | 508 MB |
| `full_no_layernorm` | 116,033 | 1.369 | 1.643 | 46 | 0.75M | 509 MB |
| `full_one_head` | 116,545 | 1.409 | 1.654 | 65 | 1.07M | 269 MB |

For comparison: stage 1 (3 characters) 1.867, stage 2 2.325.

Speed note: the wiki's browser preview was open on the same GPU during the 2-block runs, so their steps/s may be a little low.
