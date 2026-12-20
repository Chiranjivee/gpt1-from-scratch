"""
Stage 0: a character-level bigram model on Tiny Shakespeare.

The whole model is ONE table of 65 x 65 numbers. Row = the current character,
column = a possible next character. The model looks at the current character
only, reads off its row, and turns that row into 65 probabilities.

Run from the repo root:   .venv\\Scripts\\python code\\stage0_bigram\\train.py
"""
import json
import math
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # draw to a file; no window needed
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# Settings (the only numbers you need to touch to experiment)
# ----------------------------------------------------------------------------
SEED = 1337             # fixes the random numbers so every run gives the same result
BATCH_SIZE = 4096       # how many (current char, next char) pairs per update
STEPS = 3000            # how many updates to make
LEARNING_RATE = 0.03    # how big each update is
EVAL_EVERY = 100        # measure the loss on all the data this often
SAMPLE_CHARS = 400      # how much text to generate for samples.txt
# Steps at which the whole table is saved, so the wiki can replay it filling in.
SNAPSHOT_STEPS = [0, 10, 30, 100, 300, 1000, STEPS]

HERE = Path(__file__).parent
DATA_FILE = HERE / "data" / "input.txt"            # not in git (see .gitignore)
RESULTS = HERE / "results"                         # loss curve, samples, metrics
WIKI_DATA = HERE.parents[1] / "docs" / "interactive" / "bigram-data.js"
WIKI_PLOT = HERE.parents[1] / "docs" / "assets" / "stage0-loss.png"
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Data: text -> integers
# ----------------------------------------------------------------------------
if not DATA_FILE.exists():                         # download once (1.1 MB)
    DATA_FILE.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)
text = DATA_FILE.read_text(encoding="utf-8")

chars = sorted(set(text))                          # every distinct character: 65 of them
V = len(chars)                                     # V = vocabulary size
stoi = {ch: i for i, ch in enumerate(chars)}       # character -> integer id
itos = {i: ch for i, ch in enumerate(chars)}       # integer id -> character

# The whole text as one long row of integer ids, stored on the GPU.
data = torch.tensor([stoi[ch] for ch in text], device=device)

# Keep the last 10% aside. The model never trains on it, so the loss on it
# ("validation loss") tells us how well the model does on text it hasn't seen.
n_train = int(0.9 * len(data))
train_data, val_data = data[:n_train], data[n_train:]

# ----------------------------------------------------------------------------
# 2. Baseline: just count
# ----------------------------------------------------------------------------
# A bigram model can also be built with no training: count how often each
# character follows each other one. counts[a, b] = times b came right after a.
# Trick: turn each pair (a, b) into the single number a*V + b and count those.
pair_ids = train_data[:-1] * V + train_data[1:]
counts = torch.bincount(pair_ids, minlength=V * V).view(V, V)

# Counts -> probabilities: divide each row by its total. The "+ 1" pretends
# every pair was seen once more, so a pair that never occurred gets a tiny
# probability instead of exactly 0 (log(0) would make the loss infinite).
count_probs = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)

# ----------------------------------------------------------------------------
# 3. The model: one table of numbers
# ----------------------------------------------------------------------------
# table[a, b] is a score ("logit") for "b comes after a". Higher = more likely.
# It starts as all zeros, so at first every next character is equally likely.
# requires_grad=True tells PyTorch to work out, after each loss calculation,
# how the loss would change if each of the 4,225 numbers changed a little.
table = torch.zeros((V, V), device=device, requires_grad=True)


def loss_on(x, y):
    """Cross-entropy loss: how surprised the model is by the real next characters.

    x = current characters, y = the characters that actually came next.
    """
    logits = table[x]                  # pick row x[i] for every pair: shape (pairs, 65)
    # cross_entropy does three things:
    #   1. softmax: turn each row of scores into probabilities that add up to 1
    #   2. take -log(probability the model gave to the correct next character)
    #   3. average over all the pairs
    return F.cross_entropy(logits, y)


@torch.no_grad()                       # measuring only: no gradients needed
def full_loss(split):
    """The exact loss over every neighbouring pair in a split."""
    return loss_on(split[:-1], split[1:]).item()


@torch.no_grad()
def sample(n_chars, start="\n"):
    """Generate text: look up the row, roll weighted dice, repeat."""
    ix = stoi[start]
    out = []
    for _ in range(n_chars):
        probs = F.softmax(table[ix], dim=0)                   # this row as probabilities
        ix = torch.multinomial(probs, num_samples=1).item()   # pick one, weighted by probs
        out.append(itos[ix])
    return "".join(out)


# Same cross-entropy written out by hand on one small batch, to show there is
# no magic inside F.cross_entropy.
with torch.no_grad():
    x, y = train_data[:8], train_data[1:9]
    probs = torch.exp(table[x]) / torch.exp(table[x]).sum(dim=1, keepdim=True)   # softmax
    by_hand = -torch.log(probs[torch.arange(8), y]).mean()                     # -log p(correct)
    assert torch.isclose(by_hand, loss_on(x, y))

# Loss of the counting model, for comparison with the trained one.
count_train_loss = -torch.log(count_probs[train_data[:-1], train_data[1:]]).mean().item()
count_val_loss = -torch.log(count_probs[val_data[:-1], val_data[1:]]).mean().item()

print(f"device {device} | {len(text):,} characters | vocabulary {V} | parameters {table.numel():,}")
print(f"random guessing = ln({V}) = {math.log(V):.4f} | counting: train {count_train_loss:.4f}, val {count_val_loss:.4f}")
sample_before = sample(SAMPLE_CHARS)

# ----------------------------------------------------------------------------
# 4. Training loop
# ----------------------------------------------------------------------------
# Adam is the rule that turns gradients into updates (GPT-1 uses Adam too).
optimizer = torch.optim.Adam([table], lr=LEARNING_RATE)

history = []        # (step, train loss, val loss) for the plot
snapshots = []      # copies of the table at a few steps, for the wiki visual
train_seconds = 0.0

for step in range(STEPS + 1):
    # Every so often: measure the loss on ALL the data and remember it.
    if step % EVAL_EVERY == 0 or step in SNAPSHOT_STEPS:
        history.append((step, full_loss(train_data), full_loss(val_data)))
        if step % (EVAL_EVERY * 5) == 0:
            print(f"step {step:5d} | train loss {history[-1][1]:.4f} | val loss {history[-1][2]:.4f}")
    if step in SNAPSHOT_STEPS:
        snapshots.append((step, F.softmax(table.detach(), dim=1).cpu()))
    if step == STEPS:
        break

    t0 = time.perf_counter()
    # (a) Pick BATCH_SIZE random positions in the text. x = the character
    #     there, y = the character right after it (the answer).
    pos = torch.randint(len(train_data) - 1, (BATCH_SIZE,), device=device)
    x, y = train_data[pos], train_data[pos + 1]
    # (b) Forward pass: how wrong is the table on these pairs?
    loss = loss_on(x, y)
    # (c) Backward pass: for every number in the table, which direction lowers the loss?
    optimizer.zero_grad()              # clear the gradients from the last step
    loss.backward()                    # fill table.grad
    # (d) Update: nudge every number a little in that direction.
    optimizer.step()
    if device == "cuda":
        torch.cuda.synchronize()       # wait for the GPU so the timing is honest
    train_seconds += time.perf_counter() - t0

sample_after = sample(SAMPLE_CHARS)
print("\n--- sample after training ---\n" + sample_after)

# ----------------------------------------------------------------------------
# 5. Log results: loss curve, sample text, speed, memory
# ----------------------------------------------------------------------------
steps_, train_, val_ = zip(*history)
plt.figure(figsize=(7, 4))
plt.plot(steps_, train_, label="train")
plt.plot(steps_, val_, label="validation")
plt.axhline(math.log(V), ls=":", c="gray", label=f"random guessing, ln({V})")
plt.axhline(count_val_loss, ls="--", c="gray", label="counting (validation)")
plt.xlabel("training step"); plt.ylabel("loss (nats per character)")
plt.title("Stage 0: bigram model"); plt.legend(); plt.tight_layout()
plt.savefig(RESULTS / "loss.png", dpi=150)
plt.savefig(WIKI_PLOT, dpi=150)              # same plot, for the wiki page

(RESULTS / "loss.csv").write_text(
    "step,train_loss,val_loss\n" + "".join(f"{s},{a:.5f},{b:.5f}\n" for s, a, b in history))
(RESULTS / "samples.txt").write_text(
    f"=== before training (step 0) ===\n{sample_before}\n\n=== after {STEPS} steps ===\n{sample_after}\n",
    encoding="utf-8")

metrics = {
    "stage": "0 bigram", "device": device,
    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    "parameters": table.numel(), "vocab": V, "characters": len(text),
    "batch_size": BATCH_SIZE, "steps": STEPS, "learning_rate": LEARNING_RATE,
    "uniform_loss": math.log(V),
    "count_train_loss": count_train_loss, "count_val_loss": count_val_loss,
    "final_train_loss": train_[-1], "final_val_loss": val_[-1],
    "train_seconds": train_seconds,
    "steps_per_second": STEPS / train_seconds,
    "chars_per_second": STEPS * BATCH_SIZE / train_seconds,
    # Peak GPU memory, including the full-dataset loss measurements.
    "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(f"\n{metrics['steps_per_second']:,.0f} steps/s | {metrics['chars_per_second']:,.0f} chars/s"
      f" | peak GPU memory {metrics['peak_gpu_memory_mb'] or 0:.0f} MB | results in {RESULTS}")

# Data for the wiki visual (docs/interactive/bigram.html). Written as a .js
# file, not .json, so the page also works when opened by double-click.
# Probabilities are stored as whole numbers out of 100,000 to keep the file small.
wiki = {
    "chars": chars, "counts": counts.tolist(), "history": history,
    "snapshots": [{"step": s, "p": (p * 1e5).round().int().flatten().tolist()} for s, p in snapshots],
    "sampleBefore": sample_before, "sampleAfter": sample_after, "metrics": metrics,
}
WIKI_DATA.write_text("window.BIGRAM = " + json.dumps(wiki, separators=(",", ":")) + ";\n", encoding="utf-8")
