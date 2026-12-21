"""
Stage 6: GPT-1 at full size, timed but not trained.

This builds the real GPT-1 shape (12 blocks, 768 numbers per token, 12 heads,
context 512, vocabulary 40,478: 116.5 million numbers) out of the same block
as stages 3 to 5, and measures how fast this machine can push text through it.
Training GPT-1 here would take weeks, so nothing is trained: the tokens are
random numbers and the weights are thrown away. Only the clock matters.

Three measurements:
  1. quick sweep: a few steps at several batch sizes, in 32-bit and 16-bit,
  2. one comparison with PyTorch's built-in attention function,
  3. sustained: the fastest setting for 25 minutes, because this laptop slows
     down when it gets hot, and a real training run lasts days.

Run from the repo root (takes about 30 minutes):
    .venv\\Scripts\\python code\\stage6_gpt1_config\\benchmark.py
"""
import json
import math
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# Settings: GPT-1 exactly as in the paper
# ----------------------------------------------------------------------------
VOCAB = 40478                       # 40,000 merges + 478 characters, plus special tokens
LAYERS, HEADS = 12, 12
D = 768
CONTEXT = 512
DROPOUT = 0.1
LEARNING_RATE = 0.00025
GPT1_BATCH = 64                     # the paper's batch: 64 stretches of 512 tokens

QUICK_STEPS = 10                    # timed steps per setting in the quick sweep (after 3 untimed ones)
SUSTAINED_SECONDS = 1500            # 25 minutes: after 10 the laptop is still slowing down
MEMORY_LIMIT_MB = 14500             # stop growing the batch before the 16 GB card is full

HERE = Path(__file__).parent
RESULTS = HERE / "results"
WIKI_DATA = HERE.parents[1] / "docs" / "interactive" / "hardware-estimate-data.js"
WIKI_PLOT = HERE.parents[1] / "docs" / "assets" / "stage6-speed.png"
RESULTS.mkdir(exist_ok=True)
device = "cuda"
FUSED = False                       # switched on for one comparison below


# ----------------------------------------------------------------------------
# 1. The model: the stage 5 code with GPT-1's numbers
# ----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.query, self.key, self.value = nn.Linear(D, D), nn.Linear(D, D), nn.Linear(D, D)
        self.proj = nn.Linear(D, D)
        self.ff_in, self.ff_out = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.drop = nn.Dropout(DROPOUT)
        self.register_buffer("mask", torch.tril(torch.ones(CONTEXT, CONTEXT)).bool())

    def forward(self, h):
        B, T, _ = h.shape
        split = lambda t: t.view(B, T, HEADS, D // HEADS).transpose(1, 2)
        q, k, v = split(self.query(h)), split(self.key(h)), split(self.value(h))
        if FUSED:
            # PyTorch's built-in version of the same four steps (score, mask,
            # softmax, mix). Same result, written to use less time and memory.
            mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                   dropout_p=DROPOUT if self.training else 0.0)
        else:
            scores = q @ k.transpose(2, 3) / math.sqrt(D // HEADS)
            scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
            mixed = self.drop(F.softmax(scores, dim=-1)) @ v
        mixed = mixed.transpose(1, 2).reshape(B, T, D)
        h = self.norm1(h + self.drop(self.proj(mixed)))
        return self.norm2(h + self.drop(self.ff_out(F.gelu(self.ff_in(h)))))


class GPT1(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embed = nn.Embedding(VOCAB, D)
        self.pos_embed = nn.Embedding(CONTEXT, D)
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.out = nn.Linear(D, VOCAB, bias=False)
        self.out.weight = self.tok_embed.weight          # tied
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        h = self.drop(self.tok_embed(x) + self.pos_embed(torch.arange(x.shape[1], device=x.device)))
        for block in self.blocks:
            h = block(h)
        return self.out(h)


def count_parameters(model):
    block = sum(p.numel() for p in model.blocks[0].parameters())
    return {"token_embedding": VOCAB * D, "position_embedding": CONTEXT * D,
            "one_block": block, "blocks": block * LAYERS,
            "total": sum(p.numel() for p in model.parameters())}


# ----------------------------------------------------------------------------
# 2. Timing
# ----------------------------------------------------------------------------
def gpu_status():
    """Temperature (C), power draw (W) and clock speed (MHz), as reported by the driver."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.gr",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    try:
        return [float(v) for v in out.strip().split(",")]
    except ValueError:
        return [None, None, None]


def new_model():
    torch.manual_seed(1337)
    model = GPT1().to(device)
    return model, torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


def one_step(model, optimizer, batch, bf16):
    """One complete training step on random tokens: forward, loss, backward, update."""
    x = torch.randint(VOCAB, (batch, CONTEXT), device=device)
    y = torch.randint(VOCAB, (batch, CONTEXT), device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
    loss = F.cross_entropy(logits.float().view(-1, VOCAB), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()        # wait until the GPU has really finished
    return loss.item()


def quick(batch, bf16):
    """Tokens per second and peak memory for one setting, from a handful of steps."""
    model, optimizer = new_model()
    torch.cuda.reset_peak_memory_stats()
    try:
        first_loss = one_step(model, optimizer, batch, bf16)
        for _ in range(2):
            one_step(model, optimizer, batch, bf16)
        t0 = time.perf_counter()
        for _ in range(QUICK_STEPS):
            one_step(model, optimizer, batch, bf16)
        seconds = time.perf_counter() - t0
    except torch.OutOfMemoryError:
        return None
    finally:
        del model, optimizer
    result = {"batch": batch, "precision": "bf16" if bf16 else "fp32", "fused": FUSED,
              "tokens_per_second": QUICK_STEPS * batch * CONTEXT / seconds,
              "seconds_per_step": seconds / QUICK_STEPS,
              "peak_memory_mb": torch.cuda.max_memory_allocated() / 2**20,
              "first_loss": first_loss, "temperature": gpu_status()[0]}
    torch.cuda.empty_cache()
    return result


model, _ = new_model()
params = count_parameters(model)
del model
# What a full step costs in arithmetic: about 6 operations per weight per token
# (2 forward, 4 backward) for every weight that takes part in a multiplication.
# The token table counts once, as the output layer; looking a row up is free.
FLOPS_PER_TOKEN = 6 * (params["blocks"] + params["token_embedding"])
print(f"GPT-1: {params['total']:,} parameters | random guessing = ln({VOCAB:,}) = {math.log(VOCAB):.3f}")

# --- quick sweep -------------------------------------------------------------
sweep = []
for bf16 in (False, True):
    previous = None
    for batch in (4, 8, 16, 32, 64):
        # Memory grows in a straight line with the batch. Skip a size that
        # would not fit: on Windows the driver would not stop with an error,
        # it would spill into ordinary RAM and become many times slower.
        if previous and previous["peak_memory_mb"] * 2 > MEMORY_LIMIT_MB * 1.15:
            break
        r = quick(batch, bf16)
        if r is None:
            break
        sweep.append(r); previous = r
        print(f"{r['precision']} batch {batch:2d}: {r['tokens_per_second']:8,.0f} tokens/s | "
              f"{r['peak_memory_mb']:6,.0f} MB | first loss {r['first_loss']:.3f} | {r['temperature']:.0f} C")
        if r["peak_memory_mb"] > MEMORY_LIMIT_MB:
            break

fits = [r for r in sweep if r["peak_memory_mb"] <= MEMORY_LIMIT_MB]
best = max(fits, key=lambda r: r["tokens_per_second"])

# --- the same setting with PyTorch's built-in attention ----------------------
FUSED = True
fused = quick(best["batch"], best["precision"] == "bf16")
FUSED = False
print(f"built-in attention, {best['precision']} batch {best['batch']}: {fused['tokens_per_second']:,.0f} tokens/s | "
      f"{fused['peak_memory_mb']:,.0f} MB   (ours: {best['tokens_per_second']:,.0f})")

# --- sustained: 25 minutes at the fastest setting ----------------------------
FUSED = fused["tokens_per_second"] > best["tokens_per_second"]     # a real run would use whichever is faster
print(f"\nsustained run: {best['precision']} batch {best['batch']}, {'built-in' if FUSED else 'our'} attention, for {SUSTAINED_SECONDS} s")
model, optimizer = new_model()
timeline, start, window_start, window_steps, total_steps = [], time.perf_counter(), time.perf_counter(), 0, 0
while time.perf_counter() - start < SUSTAINED_SECONDS:
    one_step(model, optimizer, best["batch"], best["precision"] == "bf16")
    window_steps += 1; total_steps += 1
    now = time.perf_counter()
    if now - window_start >= 10:                         # one line every 10 seconds
        temp, power, clock = gpu_status()
        timeline.append({"t": round(now - start), "tokens_per_second": window_steps * best["batch"] * CONTEXT / (now - window_start),
                         "temperature": temp, "power": power, "clock": clock})
        print(f"  {timeline[-1]['t']:4d} s | {timeline[-1]['tokens_per_second']:7,.0f} tokens/s | {temp:.0f} C | {power:.0f} W | {clock:.0f} MHz")
        window_start, window_steps = now, 0
elapsed = time.perf_counter() - start
del model, optimizer

first_minute = [p["tokens_per_second"] for p in timeline if p["t"] <= 60]
last_minutes = [p["tokens_per_second"] for p in timeline if p["t"] > SUSTAINED_SECONDS - 300]
result = {
    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
    "model": {"vocab": VOCAB, "layers": LAYERS, "heads": HEADS, "d": D, "context": CONTEXT, "parameters": params},
    "flops_per_token": FLOPS_PER_TOKEN,
    "sweep": sweep, "best": best, "fused": fused,
    "sustained": {"batch": best["batch"], "precision": best["precision"], "fused": FUSED, "seconds": elapsed,
                  "average_tokens_per_second": total_steps * best["batch"] * CONTEXT / elapsed,
                  "first_minute_tokens_per_second": sum(first_minute) / len(first_minute),
                  "last_5_minutes_tokens_per_second": sum(last_minutes) / len(last_minutes),
                  "timeline": timeline},
}
(RESULTS / "benchmark.json").write_text(json.dumps(result, indent=1))
WIKI_DATA.write_text("window.STAGE6 = " + json.dumps(result, separators=(",", ":")) + ";\n", encoding="utf-8")
# ----------------------------------------------------------------------------
# 3. Plot: speed and temperature over the sustained run
# ----------------------------------------------------------------------------
minutes = [p["t"] / 60 for p in timeline]
fig, left = plt.subplots(figsize=(7, 4.2))
left.plot(minutes, [p["tokens_per_second"] for p in timeline], color="C0")
left.set_xlabel("minutes at full load"); left.set_ylabel("tokens per second", color="C0"); left.set_ylim(0)
right = left.twinx()
right.plot(minutes, [p["temperature"] for p in timeline], color="C3", lw=1)
right.set_ylabel("GPU temperature (C)", color="C3"); right.set_ylim(0, 100)
plt.title("Stage 6: GPT-1 training speed on the laptop as it heats up"); fig.tight_layout()
fig.savefig(RESULTS / "speed.png", dpi=150)
fig.savefig(WIKI_PLOT, dpi=150)

s = result["sustained"]
print(f"\nfirst minute {s['first_minute_tokens_per_second']:,.0f} tokens/s | last 5 minutes {s['last_5_minutes_tokens_per_second']:,.0f} tokens/s"
      f" | that is {s['last_5_minutes_tokens_per_second'] * FLOPS_PER_TOKEN / 1e12:.1f} trillion operations per second")
