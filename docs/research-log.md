# Research log

Dated notes: what we looked into, what we learned, what we decided. Newest first.

## 2026-12-19: Starting the wiki

**Questions we started from**

- What is the biggest LLM by parameter count? (Answer at the time: Kimi K3 at 2.8T total parameters among models with published sizes; closed frontier models don't publish sizes.)
- How do labs make each generation bigger? (By choosing larger depth, width and number of experts; parameters per layer are about \(12d^2\).)
- What do GPT-1's layers and matrices actually do? (See [Architecture](gpt1/architecture.md).)
- Can GPT-1 be trained on this laptop? (Yes: about 1.9 GB of training memory; about a day for a modern, efficient run. See [Training on my laptop](scaling/my-hardware.md).)

**Learned**

- GPT-1 = 12 layers, 768 wide, 12 heads of 64, FFN 3,072, context 512, 40,478-token vocabulary, 116.5M parameters (85.1M in the blocks).
- The paper explains the dataset choice (long contiguous text) but not the model shape; the shape looks like a scaled-up Transformer-base that kept head size 64 and the 4&times; FFN ratio.
- Each pre-trained layer improved fine-tuning results (layer-transfer experiment), and an LSTM did 5.6 points worse on average.

**Decided**

- Learn in seven stages (see [Roadmap](roadmap.md)), changing one thing at a time.
- Use Tiny Shakespeare, then TinyStories, then FineWeb-Edu, since BooksCorpus isn't officially available.
- Keep the wiki in `docs/`, publish with MkDocs Material on GitHub Pages, and build every visual as a standalone HTML page.

**Next**

- Write stage 0 (bigram) code in `code/stage0_bigram/`.

## Template for new entries

```
## YYYY-MM-DD: Title

**Tried**
**Result** (loss, samples, speed, memory)
**Learned**
**Next**
```
