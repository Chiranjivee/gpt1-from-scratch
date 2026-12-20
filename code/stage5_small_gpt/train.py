"""
Stage 5: a small GPT. Ten times the parameters of stage 4, plus the training
recipe that a model this deep needs.

What changed from stage 4:
  - bigger model: 6 blocks, 384 numbers per token, 6 heads, vocabulary 8,192,
  - a learning-rate SCHEDULE: warm up from zero, then decay along a cosine,
  - DROPOUT: during training, randomly switch off 10% of the numbers,
  - mixed precision: do the arithmetic in 16 bits where that is safe (speed only).
The block, the tokenizer code and the data are the same as stage 4.

Each run switches on one more piece of the recipe. From the repo root:
    .venv\\Scripts\\python code\\stage5_small_gpt\\train.py constant_low
    .venv\\Scripts\\python code\\stage5_small_gpt\\train.py constant_high
    .venv\\Scripts\\python code\\stage5_small_gpt\\train.py schedule
    .venv\\Scripts\\python code\\stage5_small_gpt\\train.py schedule_dropout     <- the stage 5 model
"""
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "stage4_bpe_tinystories"))     # reuse stage 4's tokenizer code
import bpe

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
#                      schedule?  peak learning rate  dropout
RUNS = {
    "constant_low":      (False, 0.0003, 0.0),     # stage 4's recipe on the bigger model
    "constant_high":     (False, 0.001,  0.0),     # 3x larger steps, no warmup
    "schedule":          (True,  0.001,  0.0),     # the same large steps, with warmup + cosine decay
    "schedule_dropout":  (True,  0.001,  0.1),     # ... and dropout: the full recipe
}
NAME = sys.argv[1] if len(sys.argv) > 1 else "schedule_dropout"
SCHEDULE, LEARNING_RATE, DROPOUT = RUNS[NAME]

VOCAB = 8192                        # stage 4: 4,096   (GPT-1: 40,478)
LAYERS, HEADS = 6, 6                # stage 4: 4 and 4 (GPT-1: 12 and 12)
D = 384                             # stage 4: 128     (GPT-1: 768)
CONTEXT = 256                       # unchanged        (GPT-1: 512)
SEED = 1337
BATCH_SIZE = 64
STEPS = 1000 if NAME == "constant_high" else 4000   # constant_high never starts learning, so it is cut short
WARMUP = 300                        # steps spent raising the learning rate from 0 to its peak
EVAL_EVERY = 250
EVAL_STRETCHES = 600
SAMPLE_TOKENS = 220

RESULTS = HERE / "results" / NAME
WIKI_DATA = HERE.parents[1] / "docs" / "interactive" / "small-gpt-data.js"
WIKI_PLOT = HERE.parents[1] / "docs" / "assets" / "stage5-loss.png"

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Data: the stage 4 stories, cut with a vocabulary twice as large
# ----------------------------------------------------------------------------
bpe.MAX_VOCAB = VOCAB
bpe.TOKENIZER_FILE = "tokenizer_8192.json"
if not (bpe.DATA / bpe.TOKENIZER_FILE).exists():
    bpe.download()
    bpe.train_bpe()                 # the first 4,015 merges are the same ones stage 4 learned
tok = bpe.Tokenizer(VOCAB)
V = len(tok.vocab)
train_np, _ = bpe.load_tokens(VOCAB, "train")
val_np, val_chars = bpe.load_tokens(VOCAB, "valid")
train_data = torch.from_numpy(train_np.astype("int64")).to(device)
val_data = torch.from_numpy(val_np.astype("int64")).to(device)
CHARS_PER_TOKEN = val_chars / len(val_np)
offsets = torch.arange(CONTEXT, device=device)


def stretches_at(split, starts):
    return split[starts[:, None] + offsets], split[starts[:, None] + offsets + 1]


# ----------------------------------------------------------------------------
# 2. The model: the same block, with dropout in three places
# ----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.query, self.key, self.value = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.proj = nn.Linear(D, D)
        self.ff_in, self.ff_out = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        # New: dropout. While training, each number passing through is set to 0
        # with probability DROPOUT (and the rest are scaled up to compensate).
        # The model can't lean on any single number, which fights memorizing.
        self.drop = nn.Dropout(DROPOUT)
        self.register_buffer("mask", torch.tril(torch.ones(CONTEXT, CONTEXT)).bool())

    def forward(self, h):
        B, T, _ = h.shape
        split = lambda t: t.view(B, T, HEADS, D // HEADS).transpose(1, 2)
        q, k, v = split(self.query(h)), split(self.key(h)), split(self.value(h))
        scores = q @ k.transpose(2, 3) / math.sqrt(D // HEADS)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        weights = self.drop(F.softmax(scores, dim=-1))                         # dropout 1: attention weights
        mixed = (weights @ v).transpose(1, 2).reshape(B, T, D)
        h = self.norm1(h + self.drop(self.proj(mixed)))                        # dropout 2: what attention adds
        return self.norm2(h + self.drop(self.ff_out(F.gelu(self.ff_in(h)))))   #            what feed-forward adds


class SmallGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embed = nn.Embedding(V, D)
        self.pos_embed = nn.Embedding(CONTEXT, D)
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.out = nn.Linear(D, V, bias=False)
        self.out.weight = self.tok_embed.weight          # tied, as in stage 4
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        h = self.tok_embed(x) + self.pos_embed(torch.arange(x.shape[1], device=x.device))
        h = self.drop(h)                                                       # dropout 3: the embeddings
        for block in self.blocks:
            h = block(h)
        return self.out(h)


model = SmallGPT().to(device)
n_params = sum(p.numel() for p in model.parameters())


def loss_on(x, y):
    # New: mixed precision. Inside this block PyTorch does most arithmetic in
    # 16-bit numbers instead of 32-bit. Same model, same maths, about twice as
    # fast on this GPU and less memory. The loss itself is computed in 32 bits.
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = model(x)
    return F.cross_entropy(logits.float().view(-1, V), y.view(-1))


def learning_rate_at(step):
    """New: the schedule. A straight ramp up, then a smooth slide down to zero."""
    if not SCHEDULE:
        return LEARNING_RATE
    if step < WARMUP:
        return LEARNING_RATE * (step + 1) / WARMUP                  # warmup: 0 -> peak
    progress = (step - WARMUP) / (STEPS - WARMUP)                   # 0 at the peak, 1 at the end
    return LEARNING_RATE * 0.5 * (1 + math.cos(math.pi * progress)) # cosine: peak -> 0


@torch.no_grad()
def estimate_loss(split):
    model.eval()                    # New: switch dropout OFF while measuring or sampling
    last = len(split) - CONTEXT - 2
    starts = torch.linspace(0, last, EVAL_STRETCHES, device=device).long().clamp(max=last)
    total = sum(loss_on(*stretches_at(split, s)).item() * len(s) for s in starts.split(100))
    model.train()                   # ... and back ON for training
    return total / EVAL_STRETCHES


@torch.no_grad()
def sample(n_tokens):
    model.eval()
    ids = [1]
    for _ in range(n_tokens):
        probs = F.softmax(model(torch.tensor([ids[-CONTEXT:]], device=device))[0, -1].float(), dim=0)
        ids.append(torch.multinomial(probs, num_samples=1).item())
    model.train()
    return ids[1:]


@torch.no_grad()
def read_story(text, top=5):
    """For every token of an unseen story: the probability the model gave it, and its top guesses."""
    model.eval()
    ids = ([1] + tok.encode(text))[:CONTEXT + 1]
    probs = F.softmax(model(torch.tensor([ids[:-1]], device=device))[0].float(), dim=-1)
    best_p, best_i = probs.topk(top, dim=-1)
    model.train()
    return {"tokens": [tok.vocab[i] for i in ids[1:]],
            "p": [round(probs[t, ids[t + 1]].item(), 4) for t in range(len(ids) - 1)],
            "top": [[[tok.vocab[i], round(p, 4)] for i, p in zip(best_i[t].tolist(), best_p[t].tolist())]
                    for t in range(len(ids) - 1)]}


print(f"device {device} | {NAME} | schedule {SCHEDULE} peak lr {LEARNING_RATE} dropout {DROPOUT} | vocab {V} | "
      f"{CHARS_PER_TOKEN:.2f} characters per token | train tokens {len(train_data):,} | parameters {n_params:,}")

# ----------------------------------------------------------------------------
# 3. Training loop: one new line, which sets the learning rate for this step
# ----------------------------------------------------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
history, train_seconds = [], 0.0
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()

for step in range(STEPS + 1):
    if step % EVAL_EVERY == 0:
        history.append((step, estimate_loss(train_data), estimate_loss(val_data), learning_rate_at(step)))
        print(f"step {step:5d} | train loss {history[-1][1]:.4f} | val loss {history[-1][2]:.4f} | lr {history[-1][3]:.6f}")
    if step == STEPS:
        break

    t0 = time.perf_counter()
    for group in optimizer.param_groups:
        group["lr"] = learning_rate_at(step)   # New: this step's learning rate
    starts = torch.randint(len(train_data) - CONTEXT - 1, (BATCH_SIZE,), device=device)
    x, y = stretches_at(train_data, starts)    # (a) a random batch of stretches
    loss = loss_on(x, y)                       # (b) forward pass
    optimizer.zero_grad()
    loss.backward()                            # (c) backward pass
    optimizer.step()                           # (d) update
    if device == "cuda":
        torch.cuda.synchronize()
    train_seconds += time.perf_counter() - t0

sample_ids = sample(SAMPLE_TOKENS)
print("\n--- sample after training ---\n" + tok.decode(sample_ids))

# ----------------------------------------------------------------------------
# 4. Log results
# ----------------------------------------------------------------------------
best = min(history, key=lambda h: h[2])
metrics = {
    "stage": "5 small GPT", "variant": NAME, "device": device,
    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    "schedule": SCHEDULE, "learning_rate": LEARNING_RATE, "warmup": WARMUP if SCHEDULE else 0, "dropout": DROPOUT,
    "vocab": V, "layers": LAYERS, "heads": HEADS, "d": D, "context": CONTEXT,
    "parameters": n_params, "embedding_parameters": V * D,
    "train_tokens": len(train_data), "chars_per_token": CHARS_PER_TOKEN,
    "batch_size": BATCH_SIZE, "steps": STEPS,
    "final_train_loss": history[-1][1], "final_val_loss": history[-1][2],
    "final_val_loss_per_char": history[-1][2] / CHARS_PER_TOKEN,
    "best_val_loss": best[2], "best_val_step": best[0],
    "train_seconds": train_seconds,
    "steps_per_second": STEPS / train_seconds,
    "tokens_per_second": STEPS * BATCH_SIZE * CONTEXT / train_seconds,
    "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
(RESULTS / "loss.csv").write_text(
    "step,train_loss,val_loss,learning_rate\n" + "".join(f"{s},{a:.5f},{b:.5f},{lr:.7f}\n" for s, a, b, lr in history))
(RESULTS / "samples.txt").write_text(f"=== after {STEPS} steps ===\n{tok.decode(sample_ids)}\n", encoding="utf-8")
print(f"\nval loss {history[-1][2]:.3f} per token = {metrics['final_val_loss_per_char']:.3f} per character | "
      f"{metrics['steps_per_second']:.1f} steps/s | {metrics['tokens_per_second']:,.0f} tokens/s | "
      f"peak GPU memory {metrics['peak_gpu_memory_mb'] or 0:.0f} MB")

story = "\n".join(bpe.stories("valid")[1].split("\n")[:2])      # the same unseen story as stage 4
run = {"metrics": metrics, "history": [[s, round(a, 4), round(b, 4), round(lr, 7)] for s, a, b, lr in history],
       "sample": [tok.vocab[i] for i in sample_ids], "reading": read_story(story)}
(RESULTS / "run.json").write_text(json.dumps(run, separators=(",", ":")), encoding="utf-8")

# Combine the runs done so far into one plot and one data file for the wiki.
runs = {n: json.loads((HERE / "results" / n / "run.json").read_text(encoding="utf-8"))
        for n in RUNS if (HERE / "results" / n / "run.json").exists()}
plt.figure(figsize=(7, 4.2))
for i, (name, r) in enumerate(runs.items()):
    steps_ = [h[0] for h in r["history"]]
    plt.plot(steps_, [h[2] for h in r["history"]], color=f"C{i}", label=name.replace("_", " "))
    plt.plot(steps_, [h[1] for h in r["history"]], color=f"C{i}", ls=":", lw=1)
plt.ylim(1.0, 3.0); plt.xlabel("training step"); plt.ylabel("loss per token (solid: validation, dotted: training)")
plt.title("Stage 5: one model, four training recipes"); plt.legend(); plt.tight_layout()
plt.savefig(HERE / "results" / "loss.png", dpi=150)
plt.savefig(WIKI_PLOT, dpi=150)
WIKI_DATA.write_text("window.STAGE5 = " + json.dumps({"runs": runs}, separators=(",", ":"), ensure_ascii=False) + ";\n",
                     encoding="utf-8")
