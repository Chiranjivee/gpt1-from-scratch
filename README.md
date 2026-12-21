# GPT-1 from scratch

A visual research wiki for understanding **every step** between a tiny toy language model and OpenAI's GPT-1 (2018, 117M parameters): the design decisions, the dataset decisions, how the layers are built, what the weights are, and how the model scales.

> Status: stages 0 (bigram), 1 (embeddings + MLP), 2 (one attention layer), 3 (the full transformer block), 4 (word pieces and TinyStories) and 5 (a small GPT) are built and run, and stage 6 times the full GPT-1 without training it. Code for each stage is in [`code/`](code/README.md).

## How to read it

| Where | What works | How |
|---|---|---|
| GitHub (this repo) | All pages as Markdown. Interactive figures open as links. | Start at [`docs/index.md`](docs/index.md) |
| GitHub Pages | Full site with search, maths and **embedded interactive figures** | Push to `main`, then see "Publishing" below |
| Locally | Same as GitHub Pages | `pip install -r requirements.txt` then `mkdocs serve`, open http://127.0.0.1:8000 |
| Just the visuals | Every figure is a standalone page | Open any file in [`docs/interactive/`](docs/interactive/) in a browser |

## Map of the wiki

```
docs/
  index.md                 start here
  roadmap.md               the 7-stage path from a bigram model to GPT-1
  stages/                  one page per stage we have built and run
  concepts/                language modeling, tokens, embeddings, attention, blocks
  gpt1/                    architecture, design decisions, dataset, weights, training recipe
  scaling/                 tiny -> GPT-1, and what fits on my laptop
  interactive/             self-contained HTML visuals (no install, no internet needed)
  reference/               glossary and sources
  research-log.md          dated notes of what we learned and decided
code/                      one folder per stage (all 7 stages are done)
```

## Publishing to GitHub Pages

1. Create a GitHub repo named `gpt1-from-scratch` and push this folder to its `main` branch.
2. In the repo: **Settings > Pages > Build and deployment > Source: GitHub Actions**.
3. The workflow in `.github/workflows/deploy-docs.yml` builds the site on every push.
4. Optional: set `site_url` in `mkdocs.yml` to `https://<username>.github.io/gpt1-from-scratch/`.

GitHub's separate "Wiki" tab is not used: keeping pages in `docs/` means they live in the same repo as the code, render on GitHub, and publish to Pages.
