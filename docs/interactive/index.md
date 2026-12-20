# Interactive lab

Each visual is a standalone HTML page in this folder. They need no install and no internet: open them from the published site, from `mkdocs serve`, or by double-clicking the file.

| Visual | What you can do | Used on |
|---|---|---|
| [Forward pass, step by step](forward-pass.html) | Follow the matrices from text to next-token probabilities, tiny model vs GPT-1 | [Architecture](../gpt1/architecture.md) |
| [BPE merge stepper](bpe.html) | Build a tokenizer one merge at a time and watch sequence length shrink | [Tokenization](../concepts/02-tokenization.md) |
| [Attention explorer](attention.html) | Pick a query word, switch heads, toggle the mask | [Attention](../concepts/04-attention.md) |
| [Model designer](scaler.html) | Change layers, width, heads, context and vocabulary; see parameters, memory and training time | [Roadmap](../roadmap.md), [Scaling](../scaling/tiny-to-gpt1.md) |
| [Training visual](training.html) | Gradient descent with different learning rates; GPT-1's warmup + cosine schedule | [Training recipe](../gpt1/training-recipe.md) |

## Forward pass

<iframe class="viz-frame" src="forward-pass.html" height="720" loading="lazy" title="Forward pass"></iframe>

## Ideas for future visuals

- A live attention map from our own trained stage-3 model, exported as JSON.
- An embedding-space scatter plot (tokens projected to 2D) before and after training.
- A loss-curve dashboard comparing all stages, read from training logs.
