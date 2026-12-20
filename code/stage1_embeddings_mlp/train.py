"""
Stage 1: embeddings + a small network (MLP), on Tiny Shakespeare characters.

What changed from stage 0: the 65 x 65 table is gone. Instead,
  1. every character gets a learned list of 32 numbers (its "embedding"),
  2. the embeddings of the last few characters are placed side by side,
  3. a small two-layer network turns that into 65 scores for the next character.
Data, loss, training loop and sampling are the same as stage 0.

Run from the repo root (the number is how many previous characters the model sees):
    .venv\\Scripts\\python code\\stage1_embeddings_mlp\\train.py 3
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

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
CONTEXT = int(sys.argv[1]) if len(sys.argv) > 1 else 3   # previous characters the model sees
EMBED_DIM = 32          # numbers per character (GPT-1: 768 per token)
HIDDEN = 64             # size of the layer in the middle of the network
SEED = 1337
BATCH_SIZE = 4096
STEPS = 20000
LEARNING_RATE = 0.003
EVAL_EVERY = 500
SAMPLE_CHARS = 400
SNAPSHOT_STEPS = [0, 100, 300, 1000, 3000, 10000, STEPS]   # when to save the embeddings

HERE = Path(__file__).parent
DATA_FILE = HERE.parent / "stage0_bigram" / "data" / "input.txt"   # downloaded by stage 0
RESULTS = HERE / "results" / f"context{CONTEXT}"                   # one folder per context size
WIKI_DATA = HERE.parents[1] / "docs" / "interactive" / "embeddings-mlp-data.js"
WIKI_PLOT = HERE.parents[1] / "docs" / "assets" / "stage1-loss.png"

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Data: text -> integers (same as stage 0)
# ----------------------------------------------------------------------------
text = DATA_FILE.read_text(encoding="utf-8")
chars = sorted(set(text))
V = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
data = torch.tensor([stoi[ch] for ch in text], device=device)
n_train = int(0.9 * len(data))
train_data, val_data = data[:n_train], data[n_train:]

# offsets = [0, 1, ..., CONTEXT-1]. Adding it to a position gives the
# positions of CONTEXT characters in a row.
offsets = torch.arange(CONTEXT, device=device)


def examples_at(split, pos):
    """For each position: x = the CONTEXT characters starting there, y = the one after."""
    x = split[pos[:, None] + offsets]      # shape (number of examples, CONTEXT)
    y = split[pos + CONTEXT]               # shape (number of examples,)
    return x, y


# ----------------------------------------------------------------------------
# 2. The model
# ----------------------------------------------------------------------------
class EmbeddingMLP(nn.Module):
    """nn.Module is PyTorch's container for a model: it keeps track of every
    learned number inside it, so the optimizer can find them all."""

    def __init__(self):
        super().__init__()
        # A table with one row of EMBED_DIM numbers per character. Unlike the
        # stage-0 table, a row is not a list of scores: it is a description of
        # the character that the layers below learn to read.
        self.embed = nn.Embedding(V, EMBED_DIM)
        # A "linear layer" multiplies its input by a matrix and adds a bias.
        self.hidden = nn.Linear(CONTEXT * EMBED_DIM, HIDDEN)
        self.out = nn.Linear(HIDDEN, V)

    def forward(self, x):                      # x: (B, CONTEXT) character ids
        e = self.embed(x)                      # (B, CONTEXT, EMBED_DIM): look up each character's vector
        e = e.view(x.shape[0], -1)             # (B, CONTEXT * EMBED_DIM): lay them side by side
        # tanh squashes every number into the range -1..1. Without a bend like
        # this, the two linear layers would collapse into a single one.
        h = torch.tanh(self.hidden(e))         # (B, HIDDEN)
        return self.out(h)                     # (B, V): one score per possible next character


model = EmbeddingMLP().to(device)
n_params = sum(p.numel() for p in model.parameters())


@torch.no_grad()
def full_loss(split):
    """The exact loss over a whole split, worked out in chunks to save memory."""
    total = 0.0
    all_pos = torch.arange(len(split) - CONTEXT, device=device)
    for pos in all_pos.split(65536):
        x, y = examples_at(split, pos)
        total += F.cross_entropy(model(x), y, reduction="sum").item()
    return total / len(all_pos)


@torch.no_grad()
def sample(n_chars):
    """Generate text. The context is a sliding window over the last CONTEXT characters."""
    ctx = val_data[:CONTEXT].tolist()          # start from some real text
    out = []
    for _ in range(n_chars):
        logits = model(torch.tensor([ctx], device=device))[0]
        ix = torch.multinomial(F.softmax(logits, dim=0), num_samples=1).item()
        out.append(itos[ix])
        ctx = ctx[1:] + [ix]                   # drop the oldest character, add the new one
    return "".join(out)


print(f"device {device} | context {CONTEXT} | parameters {n_params:,}"
      f" (embeddings {model.embed.weight.numel():,}) | random guessing = {math.log(V):.4f}")
sample_before = sample(SAMPLE_CHARS)

# ----------------------------------------------------------------------------
# 3. Training loop (same four steps as stage 0)
# ----------------------------------------------------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
history, snapshots, train_seconds = [], [], 0.0
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()

for step in range(STEPS + 1):
    if step % EVAL_EVERY == 0 or step in SNAPSHOT_STEPS:
        history.append((step, full_loss(train_data), full_loss(val_data)))
        if step % (EVAL_EVERY * 5) == 0:
            print(f"step {step:5d} | train loss {history[-1][1]:.4f} | val loss {history[-1][2]:.4f}")
    if step in SNAPSHOT_STEPS:
        snapshots.append((step, model.embed.weight.detach().cpu().clone()))
    if step == STEPS:
        break

    t0 = time.perf_counter()
    pos = torch.randint(len(train_data) - CONTEXT, (BATCH_SIZE,), device=device)
    x, y = examples_at(train_data, pos)        # (a) a random batch
    loss = F.cross_entropy(model(x), y)        # (b) forward pass
    optimizer.zero_grad()
    loss.backward()                            # (c) backward pass
    optimizer.step()                           # (d) update
    if device == "cuda":
        torch.cuda.synchronize()
    train_seconds += time.perf_counter() - t0

sample_after = sample(SAMPLE_CHARS)
print("\n--- sample after training ---\n" + sample_after)

# ----------------------------------------------------------------------------
# 4. Log results: loss curve, sample text, speed, memory
# ----------------------------------------------------------------------------
metrics = {
    "stage": "1 embeddings + MLP", "device": device,
    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    "context": CONTEXT, "embed_dim": EMBED_DIM, "hidden": HIDDEN,
    "parameters": n_params, "vocab": V,
    "batch_size": BATCH_SIZE, "steps": STEPS, "learning_rate": LEARNING_RATE,
    "uniform_loss": math.log(V),
    "final_train_loss": history[-1][1], "final_val_loss": history[-1][2],
    "best_val_loss": min(h[2] for h in history),
    "train_seconds": train_seconds,
    "steps_per_second": STEPS / train_seconds,
    "chars_per_second": STEPS * BATCH_SIZE / train_seconds,
    "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
(RESULTS / "loss.csv").write_text(
    "step,train_loss,val_loss\n" + "".join(f"{s},{a:.5f},{b:.5f}\n" for s, a, b in history))
(RESULTS / "samples.txt").write_text(
    f"=== before training (step 0) ===\n{sample_before}\n\n=== after {STEPS} steps ===\n{sample_after}\n",
    encoding="utf-8")
print(f"\n{metrics['steps_per_second']:,.0f} steps/s | {metrics['chars_per_second']:,.0f} chars/s"
      f" | peak GPU memory {metrics['peak_gpu_memory_mb'] or 0:.0f} MB | results in {RESULTS}")

# Everything the wiki visual needs from this run: the weights (so the page can
# run the model itself), the loss history, and the embeddings over time.
# To draw 32-number vectors on a flat screen we keep the 2 directions along
# which the final embeddings differ most (PCA) and use them for every snapshot.
final = snapshots[-1][1]
mean = final.mean(dim=0)
_, _, axes = torch.pca_lowrank(final - mean, q=2, center=False)   # axes: (EMBED_DIM, 2)
r4 = lambda t: [round(v, 4) for v in t.flatten().tolist()]
run = {
    "metrics": metrics, "history": history, "sampleAfter": sample_after,
    "E": r4(model.embed.weight), "W1": r4(model.hidden.weight), "b1": r4(model.hidden.bias),
    "W2": r4(model.out.weight), "b2": r4(model.out.bias),
    "map": [{"step": s, "xy": r4((e - mean) @ axes)} for s, e in snapshots],
}
(RESULTS / "run.json").write_text(json.dumps(run, separators=(",", ":")))

# Combine every context size that has been run so far into one plot and one
# data file for the wiki.
runs = {int(p.parent.name[7:]): json.loads(p.read_text()) for p in (HERE / "results").glob("context*/run.json")}
plt.figure(figsize=(7, 4))
for c in sorted(runs):
    steps_, _, val_ = zip(*runs[c]["history"])
    plt.plot(steps_, val_, label=f"{c} previous character{'s' if c > 1 else ''}")
plt.axhline(2.4819, ls="--", c="gray", label="stage 0: counted bigram table")
plt.ylim(1.6, 2.8); plt.xlabel("training step"); plt.ylabel("validation loss (nats per character)")
plt.title("Stage 1: embeddings + MLP"); plt.legend(); plt.tight_layout()
plt.savefig(HERE / "results" / "loss.png", dpi=150)
plt.savefig(WIKI_PLOT, dpi=150)
WIKI_DATA.write_text(
    "window.STAGE1 = " + json.dumps({"chars": chars, "runs": runs}, separators=(",", ":")) + ";\n",
    encoding="utf-8")
