"""
Stage 4, part 2: the stage 3 transformer, now reading word pieces.

What changed from stage 3:
  - the data is TinyStories (simple children's stories) instead of Shakespeare,
  - one token is a BPE word piece (see bpe.py) instead of one character,
  - the model is bigger to match: 4 blocks, 128 numbers per token, context 256.
The block itself is exactly the stage 3 block with every part switched on.

To see what the tokens alone change, the SAME model is trained on the SAME
text cut three ways. Run from the repo root (bpe.py must have run once):
    .venv\\Scripts\\python code\\stage4_bpe_tinystories\\train.py chars
    .venv\\Scripts\\python code\\stage4_bpe_tinystories\\train.py 1024
    .venv\\Scripts\\python code\\stage4_bpe_tinystories\\train.py 4096          <- the stage 4 model
    .venv\\Scripts\\python code\\stage4_bpe_tinystories\\train.py 4096 untied   (separate output table)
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

from bpe import DATA, Tokenizer, load_tokens, stories

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
VOCAB = sys.argv[1] if len(sys.argv) > 1 else "4096"    # "chars", "1024" or "4096"
TIED = "untied" not in sys.argv     # reuse the token embedding table as the output layer (GPT-1 does)
LAYERS, HEADS = 4, 4                # stage 3: 2 and 4   (GPT-1: 12 and 12)
D = 128                             # numbers per token; stage 3: 64   (GPT-1: 768)
CONTEXT = 256                       # tokens the model sees at once; stage 3: 128   (GPT-1: 512)
SEED = 1337
BATCH_SIZE = 64
STEPS = 6000
LEARNING_RATE = 0.0003              # stage 3 used 0.003. At 0.001 this deeper model does not learn at
                                    # all (loss stuck at 5.88); see the wiki page. GPT-1 used 0.00025.
EVAL_EVERY = 300
EVAL_STRETCHES = 1000               # loss is measured on this many fixed stretches per split
SAMPLE_TOKENS = 200

HERE = Path(__file__).parent
NAME = VOCAB + ("" if TIED else "_untied")
RESULTS = HERE / "results" / NAME
WIKI_DATA = HERE.parents[1] / "docs" / "interactive" / "bpe-tinystories-data.js"
WIKI_PLOT = HERE.parents[1] / "docs" / "assets" / "stage4-loss.png"

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Data: text -> token ids (the tokenizer does the work now)
# ----------------------------------------------------------------------------
tok = Tokenizer(VOCAB)
V = len(tok.vocab)
train_np, train_chars = load_tokens(VOCAB, "train")
val_np, val_chars = load_tokens(VOCAB, "valid")
train_data = torch.from_numpy(train_np.astype("int64")).to(device)
val_data = torch.from_numpy(val_np.astype("int64")).to(device)
CHARS_PER_TOKEN = val_chars / len(val_np)   # how much text one token stands for, on average
offsets = torch.arange(CONTEXT, device=device)


def stretches_at(split, starts):
    """x = CONTEXT tokens from each start; y = the same stretch shifted by one."""
    return split[starts[:, None] + offsets], split[starts[:, None] + offsets + 1]


# ----------------------------------------------------------------------------
# 2. The model: the stage 3 block, stacked 4 times
# ----------------------------------------------------------------------------
class Block(nn.Module):
    """h = LayerNorm(h + attention(h)); h = LayerNorm(h + feed_forward(h))"""

    def __init__(self):
        super().__init__()
        self.query, self.key, self.value = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.proj = nn.Linear(D, D)
        self.ff_in, self.ff_out = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.register_buffer("mask", torch.tril(torch.ones(CONTEXT, CONTEXT)).bool())

    def forward(self, h):
        B, T, _ = h.shape
        split = lambda t: t.view(B, T, HEADS, D // HEADS).transpose(1, 2)      # (B, HEADS, T, D/HEADS)
        q, k, v = split(self.query(h)), split(self.key(h)), split(self.value(h))
        scores = q @ k.transpose(2, 3) / math.sqrt(D // HEADS)
        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
        mixed = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, D)
        h = self.norm1(h + self.proj(mixed))                                   # gather
        return self.norm2(h + self.ff_out(F.gelu(self.ff_in(h))))              # process


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embed = nn.Embedding(V, D)          # now 4,096 rows instead of 65
        self.pos_embed = nn.Embedding(CONTEXT, D)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.out = nn.Linear(D, V, bias=False)
        if TIED:
            # New: weight tying. The output layer scores each token by comparing
            # the final vector with that token's embedding, so both can be ONE
            # table. With 4,096 tokens this saves 524,288 numbers.
            self.out.weight = self.tok_embed.weight
        # New: start every weight as a small random number (spread 0.02), as
        # GPT-1 does. PyTorch's default embedding spread of 1.0 would make the
        # tied output layer produce huge scores at the start.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        h = self.tok_embed(x) + self.pos_embed(torch.arange(x.shape[1], device=x.device))
        for block in self.blocks:
            h = block(h)
        return self.out(h)


model = TinyGPT().to(device)
n_params = sum(p.numel() for p in model.parameters())      # a tied table is counted once


def loss_on(x, y):
    return F.cross_entropy(model(x).view(-1, V), y.view(-1))


@torch.no_grad()
def estimate_loss(split):
    """Loss on a fixed set of stretches spread evenly over the split.

    The splits are now too big to measure in full at every check.
    """
    last = len(split) - CONTEXT - 2
    starts = torch.linspace(0, last, EVAL_STRETCHES, device=device).long().clamp(max=last)   # clamp: rounding must not step past the end
    return sum(loss_on(*stretches_at(split, s)).item() * len(s) for s in starts.split(250)) / EVAL_STRETCHES


@torch.no_grad()
def sample(n_tokens):
    """Start from the end-of-story token, so the model begins a new story."""
    ids = [1]
    for _ in range(n_tokens):
        probs = F.softmax(model(torch.tensor([ids[-CONTEXT:]], device=device))[0, -1], dim=0)
        ids.append(torch.multinomial(probs, num_samples=1).item())
    return ids[1:]


@torch.no_grad()
def read_story(text, top=5):
    """Let the model read a story it never trained on. For every token:
    how likely did the model think it was, and what were its top guesses?"""
    ids = ([1] + tok.encode(text))[:CONTEXT + 1]     # as characters the text is longer than the context
    probs = F.softmax(model(torch.tensor([ids[:-1]], device=device))[0], dim=-1)   # (T, V)
    best_p, best_i = probs.topk(top, dim=-1)
    return {"tokens": [tok.vocab[i] for i in ids[1:]],
            "p": [round(probs[t, ids[t + 1]].item(), 4) for t in range(len(ids) - 1)],
            "top": [[[tok.vocab[i], round(p, 4)] for i, p in zip(best_i[t].tolist(), best_p[t].tolist())]
                    for t in range(len(ids) - 1)]}


print(f"device {device} | vocab {V} ({NAME}) | {CHARS_PER_TOKEN:.2f} characters per token | "
      f"train tokens {len(train_data):,} | parameters {n_params:,} | random guessing = {math.log(V):.3f}")

# ----------------------------------------------------------------------------
# 3. Training loop (unchanged)
# ----------------------------------------------------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
history, train_seconds = [], 0.0
if device == "cuda":
    torch.cuda.reset_peak_memory_stats()

for step in range(STEPS + 1):
    if step % EVAL_EVERY == 0:
        history.append((step, estimate_loss(train_data), estimate_loss(val_data)))
        if step % (EVAL_EVERY * 5) == 0:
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

sample_ids = sample(SAMPLE_TOKENS)
print("\n--- sample after training ---\n" + tok.decode(sample_ids))

# ----------------------------------------------------------------------------
# 4. Log results: loss curve, sample text, speed, memory
# ----------------------------------------------------------------------------
val_loss = history[-1][2]
metrics = {
    "stage": "4 BPE + TinyStories", "variant": NAME, "device": device,
    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    "vocab": V, "tied": TIED, "layers": LAYERS, "heads": HEADS, "d": D, "context": CONTEXT,
    "parameters": n_params, "embedding_parameters": V * D,
    "train_tokens": len(train_data), "chars_per_token": CHARS_PER_TOKEN,
    "context_chars": CONTEXT * CHARS_PER_TOKEN,
    "batch_size": BATCH_SIZE, "steps": STEPS, "learning_rate": LEARNING_RATE,
    "uniform_loss": math.log(V),
    "final_train_loss": history[-1][1], "final_val_loss": val_loss,
    # Losses of different tokenizers can only be compared per CHARACTER of text:
    # a token that stands for 4 characters is allowed 4 times the loss.
    "final_val_loss_per_char": val_loss / CHARS_PER_TOKEN,
    "train_seconds": train_seconds,
    "steps_per_second": STEPS / train_seconds,
    "tokens_per_second": STEPS * BATCH_SIZE * CONTEXT / train_seconds,
    "chars_per_second": STEPS * BATCH_SIZE * CONTEXT * CHARS_PER_TOKEN / train_seconds,
    "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
}
(RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
(RESULTS / "loss.csv").write_text(
    "step,train_loss,val_loss\n" + "".join(f"{s},{a:.5f},{b:.5f}\n" for s, a, b in history))
(RESULTS / "samples.txt").write_text(f"=== after {STEPS} steps ===\n{tok.decode(sample_ids)}\n", encoding="utf-8")
print(f"\nval loss {val_loss:.3f} per token = {metrics['final_val_loss_per_char']:.3f} per character | "
      f"{metrics['steps_per_second']:,.0f} steps/s | {metrics['tokens_per_second']:,.0f} tokens/s | "
      f"peak GPU memory {metrics['peak_gpu_memory_mb'] or 0:.0f} MB")

# The same unseen text for every tokenizer: the first two paragraphs of a
# validation story (story 0 in the file starts in the middle of a sentence).
story = "\n".join(stories("valid")[1].split("\n")[:2])
run = {"metrics": metrics, "history": [[s, round(a, 4), round(b, 4)] for s, a, b in history],
       "sample": [tok.vocab[i] for i in sample_ids], "reading": read_story(story)}
(RESULTS / "run.json").write_text(json.dumps(run, separators=(",", ":")), encoding="utf-8")

# Combine the runs done so far into one plot and one data file for the wiki.
runs = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in (HERE / "results").glob("*/run.json")}
plt.figure(figsize=(7, 4.2))
for name in sorted(runs, key=lambda n: (len(n), n)):
    cpt = runs[name]["metrics"]["chars_per_token"]
    plt.plot([h[0] for h in runs[name]["history"]], [h[2] / cpt for h in runs[name]["history"]],
             label={"chars": "characters"}.get(name, name.replace("_", ", ") + " word pieces"))
plt.ylim(0.2, 1.2); plt.xlabel("training step"); plt.ylabel("validation loss (nats per CHARACTER of text)")
plt.title("Stage 4: the same model, three ways of cutting the text"); plt.legend(); plt.tight_layout()
plt.savefig(HERE / "results" / "loss.png", dpi=150)
plt.savefig(WIKI_PLOT, dpi=150)
saved = json.loads((DATA / "tokenizer.json").read_text(encoding="utf-8"))
WIKI_DATA.write_text("window.STAGE4 = " + json.dumps(
    {"chars": saved["chars"], "merges": saved["merges"], "topWords": saved["top_words"][:1500],
     "uniqueWords": saved["unique_words"], "totalWords": saved["total_words"], "runs": runs},
    separators=(",", ":"), ensure_ascii=False) + ";\n", encoding="utf-8")
