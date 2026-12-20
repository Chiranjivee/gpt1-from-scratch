"""
Stage 2: one attention layer, on Tiny Shakespeare characters.

What changed from stage 1: the model no longer lays a fixed number of
embeddings side by side. Instead, for every character it
  1. scores every earlier character for relevance (query . key),
  2. hides the characters that come later (the mask),
  3. turns the scores into weights that add up to 1 (softmax),
  4. takes the weighted average of what those characters offer (values),
and predicts the next character from that average. The hidden layer of
stage 1 is gone on purpose: this stage is attention and nothing else.

Run from the repo root:
    .venv\\Scripts\\python code\\stage2_single_attention\\train.py          (with position embeddings)
    .venv\\Scripts\\python code\\stage2_single_attention\\train.py nopos    (without)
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
USE_POSITIONS = "nopos" not in sys.argv   # tell the model where each character sits?
CONTEXT = 128           # longest stretch of text the model sees at once (GPT-1: 512)
D = 64                  # numbers per character (GPT-1: 768)
SEED = 1337
BATCH_SIZE = 128        # stretches of text per update
STEPS = 10000
LEARNING_RATE = 0.003
EVAL_EVERY = 250
SAMPLE_CHARS = 400

HERE = Path(__file__).parent
NAME = "positions" if USE_POSITIONS else "no_positions"
DATA_FILE = HERE.parent / "stage0_bigram" / "data" / "input.txt"   # downloaded by stage 0
RESULTS = HERE / "results" / NAME
WIKI_DATA = HERE.parents[1] / "docs" / "interactive" / "single-attention-data.js"
WIKI_PLOT = HERE.parents[1] / "docs" / "assets" / "stage2-loss.png"

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Data: text -> integers (same as before)
# ----------------------------------------------------------------------------
text = DATA_FILE.read_text(encoding="utf-8")
chars = sorted(set(text))
V = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
data = torch.tensor([stoi[ch] for ch in text], device=device)
n_train = int(0.9 * len(data))
train_data, val_data = data[:n_train], data[n_train:]

offsets = torch.arange(CONTEXT, device=device)


def stretches_at(split, starts):
    """x = CONTEXT characters from each start; y = the same stretch shifted by one.

    New in this stage: y has an answer for EVERY position, not just the last.
    Position 0 predicts character 1, position 1 predicts character 2, and so on.
    One stretch of 128 characters is 128 training examples at once.
    """
    x = split[starts[:, None] + offsets]        # (B, CONTEXT)
    y = split[starts[:, None] + offsets + 1]    # (B, CONTEXT)
    return x, y


# ----------------------------------------------------------------------------
# 2. The model
# ----------------------------------------------------------------------------
class OneAttentionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embed = nn.Embedding(V, D)          # what each character is
        self.pos_embed = nn.Embedding(CONTEXT, D)    # where it sits: one vector per position
        self.query = nn.Linear(D, D)                 # "what am I looking for?"
        self.key = nn.Linear(D, D)                   # "what do I contain?"
        self.value = nn.Linear(D, D)                 # "what do I hand over if chosen?"
        self.out = nn.Linear(D, V)                   # mixed vector -> 65 scores
        # mask[t, j] is True where position t is allowed to look at position j:
        # itself and everything before it. tril = lower triangle.
        self.register_buffer("mask", torch.tril(torch.ones(CONTEXT, CONTEXT)).bool())

    def forward(self, x):                            # x: (B, T) character ids
        T = x.shape[1]
        h = self.tok_embed(x)                        # (B, T, D)
        if USE_POSITIONS:
            h = h + self.pos_embed(torch.arange(T, device=x.device))   # add "where" to "what"

        q, k, v = self.query(h), self.key(h), self.value(h)            # each (B, T, D)
        # Score every pair of positions: scores[t, j] = q[t] . k[j].
        # Dividing by sqrt(D) keeps the scores from growing with the vector size.
        scores = q @ k.transpose(1, 2) / math.sqrt(D)                  # (B, T, T)
        # A character must not see the ones after it: that would be reading
        # the answer. -infinity becomes weight 0 after softmax.
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        weights = F.softmax(scores, dim=-1)          # (B, T, T): each row adds up to 1
        mixed = weights @ v                          # (B, T, D): weighted average of the values
        return self.out(mixed), weights              # scores for the next character, at every position


model = OneAttentionLayer().to(device)
if not USE_POSITIONS:
    model.pos_embed.weight.requires_grad_(False)     # unused in this variant
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)


def loss_on(x, y):
    logits, _ = model(x)                             # (B, T, V)
    # cross_entropy wants one row per prediction, so flatten (B, T) into B*T rows.
    return F.cross_entropy(logits.view(-1, V), y.view(-1))


@torch.no_grad()
def full_loss(split):
    """The exact loss over a whole split, cut into stretches that don't overlap."""
    starts = torch.arange(0, len(split) - CONTEXT - 1, CONTEXT, device=device)
    total = sum(loss_on(*stretches_at(split, s)).item() * len(s) for s in starts.split(512))
    return total / len(starts)


@torch.no_grad()
def sample(n_chars):
    """Generate text. The model reads everything written so far, up to CONTEXT characters."""
    ids = [stoi["\n"]]
    for _ in range(n_chars):
        logits, _ = model(torch.tensor([ids[-CONTEXT:]], device=device))
        probs = F.softmax(logits[0, -1], dim=0)      # only the last position's prediction is needed
        ids.append(torch.multinomial(probs, num_samples=1).item())
    return "".join(itos[i] for i in ids[1:])


print(f"device {device} | {NAME} | context {CONTEXT} | parameters {n_params:,} | random guessing = {math.log(V):.4f}")
sample_before = sample(SAMPLE_CHARS)

# ----------------------------------------------------------------------------
# 3. Training loop (same four steps as before)
# ----------------------------------------------------------------------------
optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
history, train_seconds = [], 0.0
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()

for step in range(STEPS + 1):
    if step % EVAL_EVERY == 0:
        history.append((step, full_loss(train_data), full_loss(val_data)))
        if step % (EVAL_EVERY * 8) == 0:
            print(f"step {step:5d} | train loss {history[-1][1]:.4f} | val loss {history[-1][2]:.4f}")
    if step == STEPS:
        break

    t0 = time.perf_counter()
    starts = torch.randint(len(train_data) - CONTEXT - 1, (BATCH_SIZE,), device=device)
    x, y = stretches_at(train_data, starts)    # (a) a random batch of stretches
    loss = loss_on(x, y)                       # (b) forward pass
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
    "stage": "2 one attention layer", "variant": NAME, "device": device,
    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    "context": CONTEXT, "d": D, "heads": 1, "layers": 1, "use_positions": USE_POSITIONS,
    "parameters": n_params, "vocab": V,
    "batch_size": BATCH_SIZE, "steps": STEPS, "learning_rate": LEARNING_RATE,
    "uniform_loss": math.log(V),
    "final_train_loss": history[-1][1], "final_val_loss": history[-1][2],
    "best_val_loss": min(h[2] for h in history),
    "train_seconds": train_seconds,
    "steps_per_second": STEPS / train_seconds,
    "chars_per_second": STEPS * BATCH_SIZE * CONTEXT / train_seconds,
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

# The weights, so the wiki visual can run this exact model in the browser.
r4 = lambda t: [round(v, 4) for v in t.flatten().tolist()]
run = {"metrics": metrics, "history": history, "sampleAfter": sample_after,
       "weights": {name: r4(p) for name, p in model.state_dict().items() if name != "mask"}}
(RESULTS / "run.json").write_text(json.dumps(run, separators=(",", ":")))

# Combine the variants run so far into one plot and one data file for the wiki.
runs = {p.parent.name: json.loads(p.read_text()) for p in (HERE / "results").glob("*/run.json")}
plt.figure(figsize=(7, 4))
for name in sorted(runs, reverse=True):
    steps_, _, val_ = zip(*runs[name]["history"])
    plt.plot(steps_, val_, label="attention, " + name.replace("_", " "))
plt.axhline(2.4819, ls="--", c="gray", label="stage 0: counted bigram table")
plt.axhline(1.8668, ls=":", c="gray", label="stage 1: MLP, 3 characters")
plt.ylim(1.7, 2.8); plt.xlabel("training step"); plt.ylabel("validation loss (nats per character)")
plt.title("Stage 2: one attention layer"); plt.legend(); plt.tight_layout()
plt.savefig(HERE / "results" / "loss.png", dpi=150)
plt.savefig(WIKI_PLOT, dpi=150)
WIKI_DATA.write_text(
    "window.STAGE2 = " + json.dumps({"chars": chars, "runs": runs}, separators=(",", ":")) + ";\n",
    encoding="utf-8")
