"""
Stage 4, part 1: a byte-pair-encoding (BPE) tokenizer, written from scratch.

Until now one token was one character. BPE builds bigger pieces:
  1. start with single characters,
  2. count every pair of neighbouring symbols in the training text,
  3. glue the most common pair into one new symbol,
  4. repeat until the vocabulary is as big as you want.
Common words end up as one token; rare words stay split into a few pieces.

Running this file downloads TinyStories (once), learns the merges and saves
them to data/tokenizer.json:
    .venv\\Scripts\\python code\\stage4_bpe_tinystories\\bpe.py
"""
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"                       # not in git
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-"
TRAIN_BYTES = 100 * 2**20                  # only the first 100 MB of the 2.2 GB training file
MAX_VOCAB = 4096                           # learn enough merges for the biggest vocabulary we use
TOKENIZER_FILE = "tokenizer.json"          # where the merges are saved (stage 5 learns a bigger set)
MIN_CHAR_COUNT = 20                        # characters seen fewer times than this become <unk>
UNK, EOT = "<unk>", "<|endoftext|>"        # two special tokens: "unknown character" and "story ends"

# Before any merging, text is cut into words. A word keeps the space in front
# of it (" cat"), punctuation is separate, and a line break is its own piece.
# Merges never cross these cuts, so a token never spans two words.
PIECES = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s")


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def download():
    DATA.mkdir(exist_ok=True)
    for name, limit in (("train", TRAIN_BYTES), ("valid", None)):
        path = DATA / f"{name}.txt"
        if path.exists():
            continue
        print(f"downloading TinyStories {name} ...")
        request = urllib.request.Request(URL + name + ".txt")
        if limit:
            request.add_header("Range", f"bytes=0-{limit - 1}")      # ask for the first 100 MB only
        raw = urllib.request.urlopen(request).read()
        if limit:
            raw = raw[:raw.rfind(EOT.encode())]                      # drop the story that got cut in half
        path.write_bytes(raw)


def stories(split):
    """The stories of one split ("train" or "valid") as a list of strings."""
    text = (DATA / f"{split}.txt").read_text(encoding="utf-8")
    return [s.strip() for s in text.split(EOT) if s.strip()]


# ----------------------------------------------------------------------------
# 2. Learning the merges
# ----------------------------------------------------------------------------
def train_bpe():
    # How often does each word occur? Merging works on this word list, not on
    # the raw text: "the" is handled once and counted 1.6 million times.
    word_counts = Counter()
    for story in stories("train"):
        word_counts.update(PIECES.findall(story))

    char_counts = Counter()
    for word, n in word_counts.items():
        for ch in word:
            char_counts[ch] += n
    chars = sorted(ch for ch, n in char_counts.items() if n >= MIN_CHAR_COUNT)
    known = set(chars)

    # Every word starts as a list of single characters: [" ", "c", "a", "t"].
    words = [(list(w), n) for w, n in word_counts.items() if set(w) <= known]
    pair_counts = Counter()                 # (left, right) -> how often the pair occurs
    where = defaultdict(set)                # (left, right) -> which words contain it
    for i, (symbols, n) in enumerate(words):
        for pair in zip(symbols, symbols[1:]):
            pair_counts[pair] += n
            where[pair].add(i)

    merges = []
    while 2 + len(chars) + len(merges) < MAX_VOCAB:
        # The most common pair (ties broken by alphabet, so runs are repeatable).
        best = max(pair_counts, key=lambda p: (pair_counts[p], p))
        if pair_counts[best] <= 0:
            break
        merges.append((best[0], best[1], pair_counts[best]))
        # Rewrite only the words that contain the pair, and keep the counts up to date.
        for i in list(where[best]):
            symbols, n = words[i]
            for pair in zip(symbols, symbols[1:]):                   # forget this word's old pairs
                pair_counts[pair] -= n
            merged, j = [], 0
            while j < len(symbols):
                if j + 1 < len(symbols) and (symbols[j], symbols[j + 1]) == best:
                    merged.append(symbols[j] + symbols[j + 1]); j += 2   # glue
                else:
                    merged.append(symbols[j]); j += 1
            words[i] = (merged, n)
            for pair in zip(merged, merged[1:]):                     # count its new pairs
                pair_counts[pair] += n
                where[pair].add(i)
        del pair_counts[best]

    (DATA / TOKENIZER_FILE).write_text(json.dumps({
        "chars": chars, "merges": merges,
        "unique_words": len(word_counts), "total_words": sum(word_counts.values()),
        "top_words": word_counts.most_common(4000),                  # for the wiki visual
    }), encoding="utf-8")
    return chars, merges


# ----------------------------------------------------------------------------
# 3. Using the merges: text -> token ids -> text
# ----------------------------------------------------------------------------
class Tokenizer:
    """vocab_size picks how many of the learned merges to use.

    The merges are learned in order, so a 1,024-token vocabulary is simply
    the first merges of the 4,096-token one. "chars" uses no merges at all.
    """

    def __init__(self, vocab_size):
        saved = json.loads((DATA / TOKENIZER_FILE).read_text(encoding="utf-8"))
        chars, merges = saved["chars"], saved["merges"]
        n_merges = 0 if vocab_size == "chars" else int(vocab_size) - 2 - len(chars)
        self.vocab = [UNK, EOT] + chars + [a + b for a, b, _ in merges[:n_merges]]   # id -> text
        self.ids = {tok: i for i, tok in enumerate(self.vocab)}                     # text -> id
        self.rank = {(a, b): i for i, (a, b, _) in enumerate(merges[:n_merges])}    # earlier merge = lower rank
        self.cache = {}

    def encode_word(self, word):
        if word not in self.cache:
            symbols = list(word)
            while len(symbols) > 1:
                # Apply the merges in the order they were learned: of all pairs
                # in this word, glue the one that was learned first.
                pair = min(zip(symbols, symbols[1:]), key=lambda p: self.rank.get(p, 1e9))
                if pair not in self.rank:
                    break
                merged, j = [], 0
                while j < len(symbols):
                    if j + 1 < len(symbols) and (symbols[j], symbols[j + 1]) == pair:
                        merged.append(symbols[j] + symbols[j + 1]); j += 2
                    else:
                        merged.append(symbols[j]); j += 1
                symbols = merged
            self.cache[word] = [self.ids.get(s, 0) for s in symbols]   # 0 = <unk>
        return self.cache[word]

    def encode(self, text):
        return [i for word in PIECES.findall(text) for i in self.encode_word(word)]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


def load_tokens(vocab_size, split):
    """A whole split as one long array of token ids. Encoded once, then read from disk.

    Every story starts with the <|endoftext|> token, so the model also learns
    how stories begin, and sampling can start from that token.
    Returns (tokens, number of characters they stand for).
    """
    path = DATA / f"{split}_{vocab_size}.npy"
    all_stories = stories(split)
    if not path.exists():
        tok, out = Tokenizer(vocab_size), []
        for story in all_stories:
            out.append(1)
            out.extend(tok.encode(story))
        np.save(path, np.array(out, dtype=np.uint16))
    return np.load(path), sum(len(s) for s in all_stories)


if __name__ == "__main__":
    download()
    chars, merges = train_bpe()
    print(f"{len(chars)} characters + {len(merges)} merges + 2 special tokens = {2 + len(chars) + len(merges)}")
    print("first merges:", " | ".join(f"{a!r}+{b!r}" for a, b, _ in merges[:12]))
    print("last merges: ", " | ".join(f"{a!r}+{b!r}" for a, b, _ in merges[-6:]))
    text = "Once upon a time, a little girl named Lily found an unbelievable umbrella."
    for size in ("chars", 1024, 4096):
        tok = Tokenizer(size)
        ids = tok.encode(text)
        assert tok.decode(ids) == text                               # encoding loses nothing
        print(f"{size}: {len(ids)} tokens:", "|".join(tok.vocab[i] for i in ids))
