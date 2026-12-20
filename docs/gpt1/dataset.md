# The dataset: why books, and why that many

## BooksCorpus

!!! note "From the paper"
    GPT-1 was pre-trained on **BooksCorpus**: over 7,000 unique unpublished books from genres including Adventure, Fantasy and Romance. It was chosen because it contains **long stretches of contiguous text**, which lets the model learn to condition on long-range information.

The paper contrasts it with the **1B Word Benchmark**, used by ELMo, which is about the same size but is **shuffled at the sentence level**. Shuffling destroys anything that spans more than one sentence. A model trained on it can never learn that a character introduced on page 1 is "she" on page 2.

On BooksCorpus, GPT-1 reached a token-level **perplexity of 18.4**.

## How big is it?

| Measure | Approximate value |
|---|---|
| Books | about 7,000 |
| Words | roughly 800 million to 1 billion (sources vary) |
| Size on disk | a few GB of plain text |
| Passes over it | 100 epochs |

## "Why that many books?"

!!! tip "Interpretation"
    7,000 wasn't a tuned number. It was simply the size of BooksCorpus, an existing dataset (Zhu et al., 2015) of free books by unpublished authors. In 2018 it was one of the few public sources that was large, clean, written by people, and made of long documents. The real choice was **long, contiguous text over shuffled sentences**, and the size was "as large as was available in that form".

    Because the corpus was small by today's standards, GPT-1 went over it **100 times**. Modern models rarely repeat data more than a few times, because they have far more text than they can use.

## How much data a model "wants"

A 2022 result (often called the Chinchilla rule) found that for the best model per unit of compute, train on about **20 tokens per parameter**. For a 117M model, that's about 2.3 billion tokens, once each. GPT-1 instead saw roughly 1 billion tokens 100 times. Repeating data is less useful than fresh data, so a modern GPT-1-sized model trained on 2 to 3 billion fresh tokens can match it with less compute. See [Training on my laptop](../scaling/my-hardware.md).

## What we'll use instead

BooksCorpus is no longer officially distributed, because of questions about the books' licensing. Open alternatives, by stage:

| Stage | Dataset | Why |
|---|---|---|
| 0 to 3 | Tiny Shakespeare (about 1MB) | Tiny, trains in minutes, easy to judge by eye |
| 4 to 5 | TinyStories | Simple vocabulary, so small models produce coherent stories |
| 6 | FineWeb-Edu (a 2 to 3 billion token sample) | High-quality, filtered web text with long documents |
| Optional | Project Gutenberg books | Closest in spirit to BooksCorpus: long, public-domain books |

The lesson from GPT-1 still applies: keep documents whole and in order, never shuffle sentences.
