# Research log

Dated notes: what we looked into, what we learned, what we decided. Newest first.

## 2026-12-20: Stage 6, GPT-1 timed, not trained

**Tried**

- Wrote `code/stage6_gpt1_config/benchmark.py`: GPT-1 at full size (12 blocks, 768 numbers per token, 12 heads, context 512, vocabulary 40,478), run for real training steps on random tokens. Nothing is trained.
- Timed 32-bit and 16-bit arithmetic at batches of 4, 8 and 16 stretches of 512 tokens, compared our attention with PyTorch's built-in one, then ran the fastest setting for 25 minutes while logging temperature and power.
- Searched for published training speeds on other hardware, in particular the Mac Studio with M5 Max and 128 GB.
- Built the [hardware estimate visual](interactive/hardware-estimate.html) and the [Stage 6 page](stages/stage6-gpt1-timing.md), and replaced the guessed numbers on [Training on my laptop](scaling/my-hardware.md) with measured ones.

**Result**

| | Tokens per second | 100 billion tokens (GPT-1's run) | 2.3 billion tokens |
|---|---|---|---|
| Laptop, cool (first seconds) | 26,924 | 43 days | 24 hours |
| Laptop, hot (minutes 20 to 25, 89 &deg;C) | 10,318 | 112 days | 2.6 days |
| Mac Studio M5 Max 128 GB (rough estimate) | 13,500 (8,000 to 24,000) | 12 weeks (7 weeks to 4.7 months) | 47 hours |
| Desktop RTX 4090 (estimate) | 67,000 | 17 days | 9.5 hours |
| OpenAI's 8 GPUs in 2018 (derived from "1 month") | 38,000 | 1 month | 17 hours |

The model has 116,534,784 parameters and its first loss was 10.76 (random guessing: 10.61).

**Learned**

- GPT-1 is the stage 5 code with four settings changed. It fits in 16 GB at a batch of 16 &times; 512; the paper's batch of 64 is reached by adding up the gradients of 4 batches.
- Heat costs this laptop 62% of its speed within about 10 minutes. The 20-trillion-operations guess made before any measurement was right for a cool GPU (18.8) and 2.8 times too high for a real run (7.2).
- 16-bit arithmetic gives 1.8 times at the same batch size. PyTorch's built-in attention gives another 1.4 times and uses 30% less memory.
- No published measurement of transformer training on an M5 Max exists that I could find. The Mac figure is a reasoned range: Apple GPUs gain little from 16-bit arithmetic (Feng et al., 2025, on M2 chips), so it is compared with the laptop's 32-bit speed. Middle estimate: 1.3 times this laptop as it runs today.
- 128 GB of memory lets the whole batch fit in one piece but does not make training faster.
- The derived speed of the original 8-GPU run (38,000 tokens per second) is within a factor of 1.5 of this laptop when cool, a sign the timing method is sound.

**Open questions**

- How fast is an M5 Max really? Running `benchmark.py` on one (with `device = "mps"`) would answer it in half an hour.
- How much of the lost 62% comes back with a cooling pad or Windows' best performance power mode? Neither was tried.
- The hot speed was still drifting down after 25 minutes. Where does it settle over hours?
- The quick timings are 10 steps each, one run, starting at 72 &deg;C. How much do they vary?
- Does built-in attention help as much in 32-bit? Not timed.
- The estimates for other GPUs chain two or three published ratios together. None was checked on real hardware.

**Next**

- The roadmap's stages are all done. Possible follow-ups: an actual short training run of the full model on 2.3 billion tokens (about 2.6 days here), the fine-tuning half of the paper, or re-running stages 3 to 5 with more than one seed.

## 2026-12-20: Stage 5, a small GPT

**Tried**

- Wrote `code/stage5_small_gpt/train.py`: 6 blocks, 384 numbers per token, 6 heads, vocabulary 8,192 (13,890,816 parameters), with a warmup + cosine learning-rate schedule, dropout in GPT-1's three places, and mixed precision. Stage 4's tokenizer code is reused; the first 4,015 merges are the same.
- Trained the model with four recipes, 4,000 steps of 64 &times; 256 tokens each (the failing one stopped at 1,000).
- Built the [small GPT visual](interactive/small-gpt.html) (schedules, dropout demo, stage 4 against stage 5) and the [Stage 5 page](stages/stage5-small-gpt.md).

**Result**

| Recipe | Train loss | Validation loss | Per character |
|---|---|---|---|
| Constant 0.0003 | 1.707 | 1.769 | 0.437 |
| Constant 0.001 (1,000 steps) | 5.837 | 5.853 | 1.446 |
| Warmup + cosine, peak 0.001 | 1.507 | 1.610 | 0.398 |
| Warmup + cosine + dropout 0.1 | 1.594 | 1.660 | 0.410 |

Sample (warmup + cosine): `The big bird and the little bird became friends. They played in the sky together every day.`

**Learned**

- Warmup decides whether the model trains at all. At 0.001 without warmup the loss sticks at 5.85 (frequency guessing scores 5.83); with 300 warmup steps the same rate gives the best model.
- The schedule beats the safe constant rate by 0.16.
- Dropout narrowed the train/validation gap (0.102 to 0.066) but made validation loss slightly worse (1.660 against 1.610). The runs only pass over the data 2.6 times, so there is little memorizing to prevent yet.
- Loss per character fell from 0.568 (stage 4) to 0.398, and stories went from grammatical nonsense to mostly coherent. Not a clean size comparison: vocabulary, recipe and step count changed too.
- A block's size grows with the square of the width: one stage 5 block is larger than the whole stage 4 model.

**Problems hit**

- The GPU was throttled for the whole of every run: 2.0 steps/s against 8.0 for the first 200 steps on a cool GPU. Each run took 33 minutes instead of about 8.

**Open questions**

- Does dropout win with more passes over the data? The gap without it is still growing (0.034, 0.069, 0.102 at steps 1,000, 2,000, 4,000).
- What is this laptop's sustained speed with better cooling or the performance power mode? Needed for stage 6.
- Still open: seed-to-seed spread; LayerNorm at depth; the tying gap in a larger model.

**Next**

- Stage 6: build GPT-1 at full size, time it without training it, and estimate training time on this laptop and on other hardware, including a Mac Studio (M5 Max, 128 GB).

## 2026-12-20: Stage 4, word pieces and TinyStories

**Tried**

- Downloaded the first 100 MB of TinyStories (127,987 stories) plus the validation file.
- Wrote `code/stage4_bpe_tinystories/bpe.py`: a BPE tokenizer from scratch (count words, learn merges, apply merges). 79 characters + 4,015 merges + 2 special tokens = 4,096. Learning takes under 20 seconds.
- Wrote `train.py`: the stage 3 block, 4 of them, 128 numbers per token, context 256, with a tied output table and GPT-1's 0.02 starting weights.
- Trained the same model on characters, 1,024 pieces and 4,096 pieces, and the 4,096 model with an untied output table. 6,000 steps of 64 &times; 256 tokens.
- Built the [word pieces visual](interactive/bpe-tinystories.html) (cut any text at any vocabulary size; watch the model read a story) and the [Stage 4 page](stages/stage4-bpe-tinystories.md). The in-browser tokenizer gives the same pieces as the Python one.

**Result**

| Run | Parameters | Characters per token | Validation loss per token | Per character |
|---|---|---|---|---|
| Characters | 836,224 | 1.00 | 1.055 | 1.056 |
| 1,024 pieces | 956,928 | 3.28 | 2.114 | 0.645 |
| 4,096 pieces (the stage 4 model) | 1,350,144 | 3.94 | 2.239 | 0.568 |
| 4,096 pieces, untied output | 1,874,432 | 3.94 | 2.127 | 0.539 |

Sample (4,096 pieces): `Once upon a time, there was a little girl named Ben. One ice cream crystal had a big space, bright, and it loved to play in the garden.`

**Learned**

- Loss per token can't be compared across tokenizers; loss per character can. Word pieces roughly halve it for the same number of steps, because each step and each context holds about 4 times as much text.
- The token table is now 39% of the model (4% in stage 3).
- Tying the output table saves 524K numbers and cost 0.11 loss per token here (one seed).
- **Learning rate 0.001 failed completely**: loss fell to 5.88 and stayed there for 10,000 steps. Guessing tokens by frequency alone scores 5.87, so the model had learned nothing about order. 0.0003 works. This is the practical reason for warmup.
- No overfitting with 26 million training tokens (train 2.218, validation 2.239).

**Problems hit**

- Two crashes in the character run, both from its size: evaluation positions computed in 32-bit floats stepped past the end of 103 million tokens, and the test story was longer than the 256-character context. Both fixed.
- **The GPU throttles under sustained load**: 89 &deg;C, 63 to 75 W, Windows in Balanced power mode. The 4,096 model ran at 22 steps/s for 200 steps on a cool GPU and at about 7 steps/s over a 14-minute run. Speeds from this stage are a lower bound.

**Open questions**

- How fast is this laptop when it stays cool (performance power mode, cooling pad)? Stage 6's estimate depends on the sustained speed, not the burst speed.
- Does the tying gap shrink in a larger model, where the table is a smaller share?
- How much of the gain over characters is the longer view? Test: 4,096 pieces with context 64.
- Still open: seed-to-seed spread; LayerNorm at depth.

**Next**

- Stage 5: 6 blocks, 384 numbers per token, with warmup, learning-rate decay and dropout.

## 2026-12-19: Stage 3, the full transformer block

**Tried**

- Pushed the repo to GitHub (public): <https://github.com/Chiranjivee/gpt1-from-scratch>.
- Wrote `code/stage3_full_block/train.py`: one `Block` class with switches for residual, feed-forward, LayerNorm and the number of heads, and a model that stacks 1 or 2 blocks. Same data, context (128), width (64), batch, steps and learning rate as stage 2.
- Experiment 1: added the parts one at a time (6 runs). Experiment 2: took one part out of the finished model (4 runs).
- Built the [block visual](interactive/full-block.html) (switch parts on and off; run the finished model and watch its 8 heads) and the [Stage 3 page](stages/stage3-full-block.md). Checked that the in-browser model gives the same probabilities as PyTorch to 4 decimals.

**Result**

| Version | Parameters | Train loss | Validation loss | Steps/s | Peak GPU memory |
|---|---|---|---|---|---|
| 1. Attention only | 33,217 | 2.255 | 2.330 | 326 | 188 MB |
| 2. + residual | 33,217 | 2.072 | 2.182 | 300 | 188 MB |
| 3. + feed-forward | 66,305 | 1.561 | 1.768 | 214 | 236 MB |
| 4. + LayerNorm | 66,561 | 1.524 | 1.757 | 189 | 236 MB |
| 5. + 4 heads | 66,561 | 1.459 | 1.693 | 135 | 380 MB |
| 6. + second block (the stage 3 model) | 116,545 | 1.352 | 1.643 | 58 | 509 MB |
| Finished, no feed-forward | 50,369 | 1.567 | 1.775 | 64 | 508 MB |
| Finished, no residual | 116,545 | 1.454 | 1.691 | 51 | 509 MB |
| Finished, 1 head | 116,545 | 1.409 | 1.654 | 65 | 269 MB |
| Finished, no LayerNorm | 116,033 | 1.369 | 1.643 | 46 | 509 MB |

The finished model trains in about 3 minutes at 0.95M characters/s.

Sample: `KING EDWARD IV: So sorry time then all your me be cause of digence: Be not.`

**Learned**

- Answer to the stage 2 question: the **feed-forward layer** recovers the most (&minus;0.41 when added, +0.13 when removed). Residual is second (&minus;0.15, +0.05) and also speeds up early training. Stage 1 (1.867) is beaten as soon as the feed-forward layer is in.
- LayerNorm made no measurable difference at 2 layers. 4 heads helped one block (&minus;0.06) but hardly mattered with two (+0.01).
- With 8 heads the work is divided: one head puts 100% of its weight on the previous character, another spreads evenly over the whole context.
- The finished model starts to overfit: validation loss is flat after step 5,000 while training loss keeps falling.
- The roadmap's 112K assumed a shared (tied) output layer. With a separate one it is 116,545; corrected to 117K.

**Open questions**

- One seed per run. How large is the seed-to-seed spread? Differences near 0.01 can't be ranked until that is known.
- Does LayerNorm start to matter at 4 or 6 layers? Check in stages 4 and 5.
- Still open from stage 1: `HIDDEN = 256` with context 8, and a random train/validation split.

**Next**

- Stage 4: BPE tokenizer and TinyStories, 4 layers, d = 128.
- The GitHub Pages site isn't confirmed live yet; the deploy workflow ran on push and its result needs checking.

## 2026-12-19: Stage 2, one attention layer

**Tried**

- Wrote `code/stage2_single_attention/train.py`: token + position embeddings (64 numbers), one masked attention head (query, key, value), then straight to the output layer. No hidden layer, no residual connection: attention only. Context 128, and every position in a stretch is now a training example.
- Ran it with and without position embeddings. 10,000 steps of 128 &times; 128 characters, Adam at 0.003.
- Built the [live attention visual](interactive/single-attention.html) (runs the trained weights on any text) and the [Stage 2 page](stages/stage2-single-attention.md).

**Result**

| Model | Parameters | Train loss | Validation loss | Steps/s | Peak GPU memory |
|---|---|---|---|---|---|
| Attention, with positions | 29,057 | 2.241 | 2.325 | 296 | 188 MB |
| Attention, no positions | 20,865 | 2.429 | 2.496 | 299 | 188 MB |

About 34 s of training per run, 4.9M characters/s.

Sample (with positions): `So dis, ay mint, an toy thepirs. Ras bete faspoy hendely aker spowat's to thy so hmove`

**Learned**

- Attention alone is **worse than stage 1** (2.325 against 1.867), despite seeing 128 characters instead of 3 and having twice the parameters. It only beats the bigram table by a little.
- The head learned recency by itself: on average 52% of the weight on the character itself, 20% one back, 6% two back, 4% three back.
- Without position embeddings the head can't tell near from far (about 1% on every earlier character) and the loss falls back to the bigram level (2.496).
- Likely reason for the weak result (not yet tested): a weighted average blends characters together, and with nothing after it the model can't react to their exact combination. Attention gathers; something else has to process.
- The roadmap's 62K for this stage was the full-block formula. Attention-only is 29K; corrected.

**Open questions**

- Which stage-3 part recovers the most loss: the feed-forward layer, the residual connection, or more heads? Add them one at a time.
- Still open from stage 1: `HIDDEN = 256` with context 8, and a random train/validation split.

**Next**

- Stage 3: the full transformer block (multi-head attention, feed-forward, residual, LayerNorm), 2 layers, d = 64, 4 heads.

## 2026-12-19: Stage 1, embeddings + MLP

**Tried**

- Wrote `code/stage1_embeddings_mlp/train.py`: a 65 &times; 32 embedding table, the last few characters' embeddings laid side by side, a 64-wide tanh hidden layer, then 65 scores. Same data, loss, loop and sampling as stage 0. 20,000 steps of 4,096 examples, Adam at 0.003.
- Ran it with 1, 3 and 8 characters of context, to separate "table became a network" from "the model sees more".
- Built the [embeddings visual](interactive/embeddings-mlp.html) (it runs the trained weights in the browser) and the [Stage 1 page](stages/stage1-embeddings-mlp.md).

**Result**

| Context | Parameters | Train loss | Validation loss | Steps/s | Peak GPU memory |
|---|---|---|---|---|---|
| 1 | 8,417 | 2.456 | 2.487 | 667 | 75 MB |
| 3 | 12,513 | 1.689 | 1.867 | 667 | 93 MB |
| 8 | 22,753 | 1.603 | 1.822 | 644 | 135 MB |

About 30 s of training per run, 2.7M characters/s.

Sample (context 3): `My good to Nor'd say hou and a so uncomman triunce,`
Sample (context 8): `How to tronce, knath for ten black of our onfend time might this dust with.`

**Learned**

- With 1 character of context the network matches the bigram table (2.487 against 2.488): embeddings alone add nothing, context does.
- 1 to 3 characters is a big step (2.49 to 1.87). 3 to 8 is a small one (1.87 to 1.82) at nearly double the parameters.
- Embedding neighbours make some sense: comma is closest to `; : ? ! .`, and `t` to `T`. Vowels group only weakly.
- The train/validation gap grew from 0.03 to about 0.2.

**Open questions**

- Is the small gain from 8 characters due to the 64-wide hidden layer, or to laying vectors side by side? Test: `HIDDEN = 256` with context 8.
- How much of the train/validation gap is because the validation text is a different play? Test: a random split.

**Next**

- Stage 2: one attention layer (d = 64, 1 head, context 128).

## 2026-12-19: Stage 0, the bigram model

**Tried**

- Set up the repo: git, `mkdocs.yml`, the GitHub Pages workflow, and a `.venv` with Python 3.12.10 and PyTorch 2.11.0 + CUDA 12.8.
- Wrote `code/stage0_bigram/train.py`: a 65 &times; 65 table of logits trained on Tiny Shakespeare characters. Adam, learning rate 0.03, 4,096 random (current, next) pairs per step, 3,000 steps, 90/10 train/validation split.
- Built the [bigram table visual](interactive/bigram.html) and the [Stage 0 page](stages/stage0-bigram.md).

**Result**

| | |
|---|---|
| Loss at step 0 | 4.174 (= ln 65, as expected for an all-zero table) |
| Train / validation loss at step 3,000 | 2.455 / 2.488 |
| Counted table (no training), train / validation | 2.455 / 2.482 |
| Speed | about 1,100 steps/s, 4.5M characters/s; 2.7 s of training |
| Peak GPU memory | 514 MB, nearly all from measuring the loss on the full text in one go |

Sample: `He t dlyong ho ndrkeloiomnte fe, orsthy bens: / IABANged avendesithacest g. / Wigof th I sar Tham me,`

**Learned**

- Gradient descent from an all-zero table ends at almost exactly the table you get by counting pairs (train loss 2.4549 against 2.4546). Counting is the best a bigram model can do, so this confirms the training loop is right.
- Most of the learning happens in the first 300 steps. After that the validation loss wobbles between 2.485 and 2.490 because each step sees a random batch.
- About 2.45 is the floor for one character of context. Lower loss needs more context, not more training.
- The GPU is not the limit at this size: the model is 17 KB.

**Next**

- Stage 1: embeddings + a small MLP over a few previous characters. (Done the same day: see the entry above.)

## 2026-12-19: Starting the wiki

**Questions we started from**

- What is the biggest LLM by parameter count? (Answer at the time: Kimi K3 at 2.8T total parameters among models with published sizes; closed frontier models don't publish sizes.)
- How do labs make each generation bigger? (By choosing larger depth, width and number of experts; parameters per layer are about \(12d^2\).)
- What do GPT-1's layers and matrices actually do? (See [Architecture](gpt1/architecture.md).)
- Can GPT-1 be trained on this laptop? (Yes: about 1.9 GB of training memory; about a day for a modern, efficient run. See [Training on my laptop](scaling/my-hardware.md).)

**Learned**

- GPT-1 = 12 layers, 768 wide, 12 heads of 64, FFN 3,072, context 512, 40,478-token vocabulary, 116.5M parameters (85.1M in the blocks).
- The paper explains the dataset choice (long contiguous text) but not the model shape; the shape looks like a scaled-up Transformer-base that kept head size 64 and the 4&times; FFN ratio.
- Each pre-trained layer improved fine-tuning results (layer-transfer experiment), and an LSTM did 5.6 points worse on average.

**Decided**

- Learn in seven stages (see [Roadmap](roadmap.md)), changing one thing at a time.
- Use Tiny Shakespeare, then TinyStories, then FineWeb-Edu, since BooksCorpus isn't officially available.
- Keep the wiki in `docs/`, publish with MkDocs Material on GitHub Pages, and build every visual as a standalone HTML page.

**Next**

- Write stage 0 (bigram) code in `code/stage0_bigram/`.

## Template for new entries

```
## YYYY-MM-DD: Title

**Tried**
**Result** (loss, samples, speed, memory)
**Learned**
**Next**
```
