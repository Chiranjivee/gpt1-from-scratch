"""
Stage 3: the full transformer block, on Tiny Shakespeare characters.

Stage 2 had attention and nothing else, and it lost to the small MLP of
stage 1. This stage builds the rest of the block around that same attention
layer, ONE PART AT A TIME, so each part's effect can be measured:

    1_attention     the stage 2 model again (starting point)
    2_residual      + shortcut: add the layer's output to its input
    3_feedforward   + a small MLP after attention, applied to every position
    4_layernorm     + LayerNorm after each part (keeps the numbers in range)
    5_four_heads    + split attention into 4 heads that look separately
    6_two_layers    + stack two blocks                  <- the stage 3 model

and then takes one part back out of the finished model:

    full_no_residual, full_no_feedforward, full_no_layernorm, full_one_head

Run from the repo root (default is 6_two_layers):
    .venv\\Scripts\\python code\\stage3_full_block\\train.py 3_feedforward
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
#                        layers heads residual feedforward layernorm
VARIANTS = {
    "1_attention":         (1, 1, False, False, False),
    "2_residual":          (1, 1, True,  False, False),
    "3_feedforward":       (1, 1, True,  True,  False),
    "4_layernorm":         (1, 1, True,  True,  True),
    "5_four_heads":        (1, 4, True,  True,  True),
    "6_two_layers":        (2, 4, True,  True,  True),
    "full_no_residual":    (2, 4, False, True,  True),
    "full_no_feedforward": (2, 4, True,  False, True),
    "full_no_layernorm":   (2, 4, True,  True,  False),
    "full_one_head":       (2, 1, True,  True,  True),
}
NAME = sys.argv[1] if len(sys.argv) > 1 else "6_two_layers"
LAYERS, HEADS, RESIDUAL, FEEDFORWARD, LAYERNORM = VARIANTS[NAME]

CONTEXT = 128           # same as stage 2 (GPT-1: 512)
D = 64                  # numbers per character, same as stage 2 (GPT-1: 768)
SEED = 1337
BATCH_SIZE = 128        # everything below is unchanged from stage 2,
STEPS = 10000           # so the only difference between runs is the model
LEARNING_RATE = 0.003
EVAL_EVERY = 250
SAMPLE_CHARS = 400

HERE = Path(__file__).parent
DATA_FILE = HERE.parent / "stage0_bigram" / "data" / "input.txt"   # downloaded by stage 0
RESULTS = HERE / "results" / NAME
WIKI_DATA = HERE.parents[1] / "docs" / "interactive" / "full-block-data.js"
WIKI_PLOT = HERE.parents[1] / "docs" / "assets" / "stage3-loss.png"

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
    """x = CONTEXT characters from each start; y = the same stretch shifted by one."""
    return split[starts[:, None] + offsets], split[starts[:, None] + offsets + 1]


# ----------------------------------------------------------------------------
# 2. The model
# ----------------------------------------------------------------------------
class Block(nn.Module):
    """One transformer block: attention, then feed-forward.

    With every part switched on, this is the GPT-1 block:
        h = LayerNorm(h + attention(h))
        h = LayerNorm(h + feed_forward(h))
    """

    def __init__(self):
        super().__init__()
        # --- attention (stage 2), now with several heads ---
        self.query = nn.Linear(D, D)                 # "what am I looking for?"
        self.key = nn.Linear(D, D)                   # "what do I contain?"
        self.value = nn.Linear(D, D)                 # "what do I hand over if chosen?"
        self.proj = nn.Linear(D, D)                  # blends the heads' results back together
        # --- feed-forward: widen to 4*D, bend with GELU, narrow back to D ---
        if FEEDFORWARD:
            self.ff_in = nn.Linear(D, 4 * D)
            self.ff_out = nn.Linear(4 * D, D)
        # --- LayerNorm: rescale each position's vector to mean 0, spread 1 ---
        if LAYERNORM:
            self.norm1 = nn.LayerNorm(D)
            self.norm2 = nn.LayerNorm(D)
        self.register_buffer("mask", torch.tril(torch.ones(CONTEXT, CONTEXT)).bool())

    def attention(self, h):
        B, T, _ = h.shape
        # Multi-head: cut each 64-number vector into HEADS pieces of 64/HEADS
        # numbers. Each piece runs its own attention with its own weights.
        # (B, T, D) -> (B, HEADS, T, D/HEADS)
        split = lambda t: t.view(B, T, HEADS, D // HEADS).transpose(1, 2)
        q, k, v = split(self.query(h)), split(self.key(h)), split(self.value(h))
        scores = q @ k.transpose(2, 3) / math.sqrt(D // HEADS)         # (B, HEADS, T, T)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf")) # no looking ahead
        weights = F.softmax(scores, dim=-1)                            # each row adds up to 1
        mixed = weights @ v                                            # (B, HEADS, T, D/HEADS)
        mixed = mixed.transpose(1, 2).reshape(B, T, D)                 # glue the heads back side by side
        return self.proj(mixed), weights

    def forward(self, h):
        # Part 1: attention GATHERS information from earlier positions.
        update, weights = self.attention(h)
        h = h + update if RESIDUAL else update       # residual: keep what was there, add the update
        if LAYERNORM:
            h = self.norm1(h)
        # Part 2: feed-forward PROCESSES what was gathered, one position at a time.
        if FEEDFORWARD:
            update = self.ff_out(F.gelu(self.ff_in(h)))
            h = h + update if RESIDUAL else update
            if LAYERNORM:
                h = self.norm2(h)
        return h, weights


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embed = nn.Embedding(V, D)          # what each character is
        self.pos_embed = nn.Embedding(CONTEXT, D)    # where it sits
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.out = nn.Linear(D, V)                   # final vector -> 65 scores

    def forward(self, x):                            # x: (B, T) character ids
        h = self.tok_embed(x) + self.pos_embed(torch.arange(x.shape[1], device=x.device))
        all_weights = []
        for block in self.blocks:                    # each block reads and rewrites h
            h, weights = block(h)
            all_weights.append(weights)
        return self.out(h), all_weights


model = TinyTransformer().to(device)
n_params = sum(p.numel() for p in model.parameters())


def loss_on(x, y):
    logits, _ = model(x)
    return F.cross_entropy(logits.view(-1, V), y.view(-1))


@torch.no_grad()
def full_loss(split):
    """The exact loss over a whole split, cut into stretches that don't overlap."""
    starts = torch.arange(0, len(split) - CONTEXT - 1, CONTEXT, device=device)
    total = sum(loss_on(*stretches_at(split, s)).item() * len(s) for s in starts.split(512))
    return total / len(starts)


@torch.no_grad()
def sample(n_chars):
    ids = [stoi["\n"]]
    for _ in range(n_chars):
        logits, _ = model(torch.tensor([ids[-CONTEXT:]], device=device))
        probs = F.softmax(logits[0, -1], dim=0)
        ids.append(torch.multinomial(probs, num_samples=1).item())
    return "".join(itos[i] for i in ids[1:])


@torch.no_grad()
def head_profiles(max_back=12):
    """For each head: how much weight goes to the character 0, 1, 2, ... steps back.

    Averaged over validation text, using only positions that have at least
    40 characters before them. Result: [layer][head][steps back].
    """
    starts = torch.arange(0, len(val_data) - CONTEXT - 1, CONTEXT, device=device)[:256]
    _, all_weights = model(stretches_at(val_data, starts)[0])
    profiles = []
    for weights in all_weights:                      # (B, HEADS, T, T)
        w = weights[:, :, 40:, :].mean(0)            # (HEADS, T-40, T)
        rows = torch.arange(40, CONTEXT, device=device)
        profiles.append([[w[h, rows - 40, rows - back].mean().item() for back in range(max_back)]
                         for h in range(HEADS)])
    return profiles


print(f"device {device} | {NAME} | layers {LAYERS} heads {HEADS} residual {RESIDUAL} "
      f"feedforward {FEEDFORWARD} layernorm {LAYERNORM} | parameters {n_params:,}")

# ----------------------------------------------------------------------------
# 3. Training loop (unchanged)
# ----------------------------------------------------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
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
    "stage": "3 full transformer block", "variant": NAME, "device": device,
    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    "context": CONTEXT, "d": D, "layers": LAYERS, "heads": HEADS,
    "residual": RESIDUAL, "feedforward": FEEDFORWARD, "layernorm": LAYERNORM,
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
(RESULTS / "samples.txt").write_text(f"=== after {STEPS} steps ===\n{sample_after}\n", encoding="utf-8")
print(f"\n{metrics['steps_per_second']:,.0f} steps/s | {metrics['chars_per_second']:,.0f} chars/s"
      f" | peak GPU memory {metrics['peak_gpu_memory_mb'] or 0:.0f} MB | results in {RESULTS}")

r4 = lambda t: [round(v, 4) for v in t.flatten().tolist()]
run = {"metrics": metrics, "history": [[s, round(a, 4), round(b, 4)] for s, a, b in history],
       "sampleAfter": sample_after,
       "headProfiles": [[[round(p, 4) for p in head] for head in layer] for layer in head_profiles()]}
(RESULTS / "run.json").write_text(json.dumps(run, separators=(",", ":")))
# The weights of this run, kept apart so the wiki only loads the finished model's.
(RESULTS / "weights.json").write_text(json.dumps(
    {name: r4(p) for name, p in model.state_dict().items() if not name.endswith("mask")},
    separators=(",", ":")))

# Combine the runs done so far into one plot and one data file for the wiki.
runs = {p.parent.name: json.loads(p.read_text()) for p in (HERE / "results").glob("*/run.json")}
plt.figure(figsize=(7, 4.2))
for name in sorted(n for n in runs if n[0].isdigit()):
    steps_, _, val_ = zip(*runs[name]["history"])
    plt.plot(steps_, val_, label=name.replace("_", " ", 1).replace("_", " "))
plt.axhline(1.8668, ls=":", c="gray", label="stage 1: MLP, 3 characters")
plt.ylim(1.4, 2.8); plt.xlabel("training step"); plt.ylabel("validation loss (nats per character)")
plt.title("Stage 3: building the block one part at a time"); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(HERE / "results" / "loss.png", dpi=150)
plt.savefig(WIKI_PLOT, dpi=150)
full = HERE / "results" / "6_two_layers" / "weights.json"
WIKI_DATA.write_text(
    "window.STAGE3 = " + json.dumps(
        {"chars": chars, "runs": runs, "weights": json.loads(full.read_text()) if full.exists() else None},
        separators=(",", ":")) + ";\n",
    encoding="utf-8")
