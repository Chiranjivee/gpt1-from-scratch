# Code

Code for each stage of the [learning roadmap](../docs/roadmap.md), one folder per stage, so each step can be run and compared on its own. Each stage changes one thing and logs its loss curve, sample text, speed and memory use to its `results/` folder.

```
code/
  stage0_bigram/             done: see its README
  stage1_embeddings_mlp/     done: see its README
  stage2_single_attention/   done: see its README
  stage3_full_block/         done: see its README
  stage4_bpe_tinystories/    done: see its README
  stage5_small_gpt/          done: see its README
  stage6_gpt1_config/        done: see its README
```

## One-time setup (Windows, PowerShell, from the repo root)

Needs Python 3.12 and an NVIDIA GPU driver.

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r code\requirements.txt -r requirements.txt
```

The second line installs PyTorch built for CUDA 12.8 (the plain `pip install torch` on Windows gives a CPU-only build). `requirements.txt` in the repo root is only for building the wiki.

Check the GPU is visible:

```
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

Stack: Python 3.12, PyTorch with CUDA (for the RTX 3080 Laptop GPU). Later stages add `tiktoken` for the tokenizer and Hugging Face `datasets` for data.
