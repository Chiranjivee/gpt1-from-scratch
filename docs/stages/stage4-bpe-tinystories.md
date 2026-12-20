# Stage 4: word pieces and TinyStories

Until now one token was one character. Stage 4 changes what the model reads: **word pieces** made by byte-pair encoding (BPE), the same kind of tokens GPT-1 uses. The text changes too, from 1 MB of Shakespeare to 100 MB of TinyStories, simple stories written in the vocabulary of a small child.

The transformer block is exactly the stage 3 block. The model is larger (4 blocks, 128 numbers per token, context 256) so it has room for a 4,096-token vocabulary.

To see what the tokens change by themselves, the same model was trained on the same stories cut three ways: characters, 1,024 word pieces and 4,096 word pieces.

| | |
|---|---|
| Code | `code/stage4_bpe_tinystories/bpe.py` (tokenizer) and `train.py` (model) |
| Data | TinyStories, first 100 MB: 127,987 stories, 102.8 million characters |
| Model | 4 blocks, 4 heads, 128 numbers per token, context 256, vocabulary 4,096: 1,350,144 numbers |
| Result | validation loss 2.239 per token, which is 0.568 per character. The same model on characters: 1.06 per character |

<iframe class="viz-frame" src="../interactive/bpe-tinystories.html" height="2860" loading="lazy" title="Word pieces"></iframe>
<p class="viz-link"><a href="../interactive/bpe-tinystories.html">Open the word pieces visual in its own tab</a>. The earlier <a href="../interactive/bpe.html">BPE stepper</a> shows the merging on a toy text; this one uses the merges learned from the real data.</p>

## The idea in one picture

```
training text        "Once upon a time, there was a little girl ..."      (100 MB)
      │
cut into words       "Once" " upon" " a" " time" "," " there" ...         a word keeps the space before it
      │
start as characters  [" ", "t", "h", "e"]   [" ", "t", "i", "m", "e"]  ...
      │
repeat 4,015 times:  count all neighbouring pairs  ──►  glue the most common one
                       merge 1:  " " + "t"   ──►  " t"       (2,986,962 times in the text)
                       merge 2:  "h" + "e"   ──►  "he"
                       merge 3:  " " + "a"   ──►  " a"       the first whole word
                       merge 7:  " t" + "he" ──►  " the"
                       ...
                       merge 4,015:  " spo" + "ke"  ──►  " spoke"   (501 times)
      │
vocabulary           2 special tokens + 79 characters + 4,015 merges  =  4,096 tokens

"Once upon a time, a little girl found an unbelievable umbrella."
  characters:   63 tokens
  4,096 pieces: Once| upon| a| time|,| a| little| girl| found| an| un|b|el|ie|v|able| umbrella|.
```

Common words become one token. A rare word like "unbelievable" stays in pieces, and a word the tokenizer never saw ("tokenizer" becomes `to|ken|iz|er`) can still be written. Nothing is ever "unknown" except a character that was not in the training text.

## What is new in the code

1. **The tokenizer** (`bpe.py`, about 100 lines of logic). Three parts: count words, learn merges, apply merges. Learning the 4,015 merges takes under 20 seconds because merging works on the list of 21,788 different words with their counts, not on the 100 MB of raw text.
2. **Vocabulary sizes are nested.** Merges are learned in order, so the 1,024-token vocabulary is the first 943 merges of the 4,096 one. "Characters" is the same tokenizer with no merges. One tokenizer file serves all three runs.
3. **Special tokens.** `<|endoftext|>` marks where one story ends and the next begins. The model learns to produce it, and sampling starts from it. `<unk>` stands for a character seen fewer than 20 times (it occurs 195 times in 26 million training tokens).
4. **Weight tying.** The output layer and the token embedding are the same 4,096 &times; 128 table. See the experiment below.
5. **Small starting weights.** Every weight starts as a random number with spread 0.02, as in GPT-1. With a tied table, PyTorch's default embedding spread of 1.0 gives enormous output scores at the start.
6. **Loss is measured on a sample.** The data is too large to evaluate in full every time, so the loss is measured on 1,000 fixed stretches (256,000 tokens) from each split.
7. **A smaller learning rate**, 0.0003 instead of 0.003. This was forced; see "A failed first run" below.

The block, the training loop and sampling are unchanged.

## Where the 1,350,144 numbers are

| Part | Shape | Parameters | Share |
|---|---|---|---|
| Token embedding (also the output layer) | 4,096 &times; 128 | 524,288 | 39% |
| Position embedding | 256 &times; 128 | 32,768 | 2% |
| 4 blocks | 4 &times; 198,272 | 793,088 | 59% |
| **Total** | | **1,350,144** | |

In stage 3 the token table was 4% of the model. Now it is 39%. This is the cost of a bigger vocabulary, and it is why the vocabulary size is a design decision. In GPT-1 the table is 31 million of 117 million numbers (27%).

## Experiment 1: the same model, three ways of cutting the text

Every run: 6,000 steps of 64 stretches &times; 256 tokens, Adam at 0.0003, the same seed.

| Tokens | Vocabulary | Parameters | Characters per token | Context covers | Loss per token | **Loss per character** |
|---|---|---|---|---|---|---|
| Characters | 81 | 836,224 | 1.00 | 256 characters | 1.055 | **1.056** |
| 1,024 word pieces | 1,024 | 956,928 | 3.28 | 840 characters | 2.114 | **0.645** |
| **4,096 word pieces** | 4,096 | 1,350,144 | 3.94 | 1,009 characters | 2.239 | **0.568** |

![Validation loss per character for stage 4](../assets/stage4-loss.png)

**Loss per token can't be compared between rows.** A word-piece token carries about 4 characters of text, so it is allowed about 4 times the loss. Dividing by the characters per token gives the loss per character of text, which is comparable. By that measure the 4,096-piece model is almost twice as good as the character model.

Three things differ between the rows besides the tokens themselves, and all three favour word pieces:

- **More text per step.** A step is 16,384 tokens in every run. As characters that is 16 thousand characters of story; as 4,096-vocabulary pieces it is 65 thousand. In 6,000 steps the character model read the training text 0.95 times and the word-piece model 3.8 times.
- **A longer view.** 256 tokens cover 1,009 characters instead of 256, about a whole story instead of a few sentences.
- **More parameters**, all of them in the token table (the blocks are identical).

So this is not a pure test of "tokens versus characters". It is a test of what you get for the same number of training steps, which is the practical question.

Samples after 6,000 steps:

```
Characters:
One day, a cat there was alwers old like the room and his to clean. They wolf
stayed they sweet dry. The bird said, "Is was so livewring and squilt."

4,096 word pieces:
Once upon a time, there was a little girl named Ben. One ice cream crystal had
a big space, bright, and it loved to play in the garden.
One sunny day, Ben and his friends decided to play outside. They played and ran,
looking for turns wearing the new yellow colors.
```

The character model still invents words ("alwers", "livewring", "squilt"). The word-piece model can't misspell a common word, because the word is a single token. Its sentences are grammatical; the story doesn't make sense yet.

When the 4,096-piece model reads the opening of a story it never saw, it gives the real next token 54% probability on average (87 tokens). The visual shows this token by token.

## Experiment 2: sharing the output table (weight tying)

| 4,096 word pieces | Parameters | Loss per token | Loss per character |
|---|---|---|---|
| **Tied: one table for input and output** | 1,350,144 | 2.239 | 0.568 |
| Untied: two separate tables | 1,874,432 | 2.127 | 0.539 |

Tying saves 524,288 numbers (28% of the untied model) and costs 0.11 in loss per token here. One seed each, so the size of the gap is uncertain, but it is ten times larger than the small differences in stage 3.

## A failed first run

The first attempt used a learning rate of 0.001, a third of what stage 3 used. The loss fell from 8.34 to 5.88 within 500 steps and then **did not move for 10,000 steps**.

5.88 is a meaningful number. A model that ignores the context and always predicts tokens by how common they are scores 5.87 on this data (I computed it from the token counts). So the model had learned which tokens are frequent and nothing about order. Its sample was a shuffle of common words: `They.! One love The big know little. wet. said they Lily day He lived it`.

Short test runs showed that 0.0003 learns normally (loss 3.48 after 800 steps) and 0.0001 learns more slowly (4.28 after 800 steps). The failed loss curve is kept in `results/4096_lr0.001_failed/loss.csv`.

!!! tip "Interpretation"
    Stage 3's 2-block model trained at 0.003 without trouble; this 4-block model breaks at 0.001. The steps taken at the very start, when the weights are still random, are too large, and the model lands in a state where attention carries nothing useful and doesn't recover. I haven't looked inside the failed model to confirm that mechanism. The standard remedy is **warmup**: start with a tiny learning rate and raise it over the first few thousand steps. GPT-1 does exactly that. Warmup is part of stage 5, and this failure is a concrete reason for it.

## What this stage shows

- **Word pieces roughly halve the loss per character** for the same number of training steps (1.06 to 0.57), because each step and each context holds about 4 times as much text.
- **A bigger vocabulary helped again**: 1,024 pieces give 0.645, 4,096 give 0.568. With 4,096 tokens, 97.7% of all word occurrences in the stories are a single token (85.3% with 1,024).
- **The vocabulary is paid for in the token table**: 39% of the model.
- **Tying the output table** saves 28% of the parameters at some cost in loss.
- **Deeper models are more sensitive to the learning rate.**
- Training and validation loss are equal (2.218 and 2.239): with 26 million training tokens this model does not overfit. Stage 3 did.

!!! warning "Speed figures are unreliable this time"
    | Run | Steps/s | Tokens/s | Peak GPU memory | Training time |
    |---|---|---|---|---|
    | Characters | 10.1 | 166,000 | 1,856 MB | 10 min |
    | 1,024 pieces | 7.2 | 117,000 | 1,290 MB | 14 min |
    | 4,096 pieces | 7.4 | 121,000 | 2,282 MB | 14 min |
    | 4,096 pieces, untied | 5.2 | 85,000 | 2,290 MB | 19 min |

    The laptop GPU was thermally throttled during these runs: 89 &deg;C, 63 to 75 W, with Windows in Balanced power mode. How hard it throttled varied from run to run, so the rows can't be compared with each other either (the character run happened to get a cooler GPU). A 200-step test on a cool GPU ran the 4,096 model at 22 steps per second, three times faster. The memory figures are sound; the speeds are a lower bound. Sustained speed under heat is what matters for the hardware estimate in stage 6, so this needs a proper measurement there.

The losses here can't be compared with stages 0 to 3. The text is different, and TinyStories is much easier to predict than Shakespeare.

## How this connects to GPT-1

!!! note "From the paper"
    GPT-1 uses a byte-pair-encoding vocabulary with 40,000 merges. The raw text is cleaned with the `ftfy` library and tokenized with `spaCy` before BPE. The output distribution is computed as softmax(h W<sub>e</sub><sup>T</sup>), where W<sub>e</sub> is the token embedding matrix: the output layer reuses the input embeddings. Weights are initialized from N(0, 0.02). Training uses Adam with a maximum learning rate of 2.5e-4, increased linearly from zero over the first 2,000 updates and then annealed to 0 with a cosine schedule.

!!! tip "Interpretation"
    Everything new in this stage is in that paragraph: BPE, tied tables, the 0.02 start, and a learning rate close to the one we were forced down to (0.0003 against 0.00025). The failed run shows why the paper bothers to mention warmup.

    The differences are of size and detail. GPT-1 learns 40,000 merges from 800 million words of books, where 4,015 merges were enough for children's stories with 21,788 different words. GPT-1 marks the *end* of each word (`the</w>`); this tokenizer keeps the space *in front* (` the`), which is what GPT-2 does and lets the text be rebuilt exactly.

| | Stage 4 | GPT-1 |
|---|---|---|
| Tokens | BPE, 4,015 merges | BPE, 40,000 merges |
| Vocabulary | 4,096 | 40,478 |
| Token table share of the model | 39% | 27% |
| Output layer | shared with the token table | shared with the token table |
| Blocks &times; heads | 4 &times; 4 | 12 &times; 12 |
| Numbers per token | 128 | 768 |
| Context | 256 tokens | 512 tokens |
| Learning rate | 0.0003, constant | 0.00025 peak, warmup then cosine |
| Training text | 26 million tokens | about 1 billion tokens (BooksCorpus) |
| Parameters | 1.35 million | about 117 million |

## Run it yourself

```
.venv\Scripts\python code\stage4_bpe_tinystories\bpe.py
.venv\Scripts\python code\stage4_bpe_tinystories\train.py 4096
```

The first line downloads 123 MB of TinyStories into `code/stage4_bpe_tinystories/data/` (not in git) and learns the merges. The second trains the stage 4 model; replace `4096` with `chars`, `1024` or `4096 untied` for the other runs. Each run takes 5 to 15 minutes depending on how hot the GPU is.

Things to try, one at a time:

- In the visual, drag the vocabulary slider slowly from the left. At which size does "little" become one token?
- `LEARNING_RATE = 0.001` to watch the failure, then stop it after 1,000 steps.
- `CONTEXT = 64` with 4,096 pieces: about the same amount of text as the character model sees. How much of the gain was the longer view?

## Next

[Stage 5](stage5-small-gpt.md) scales this model up (6 blocks, 384 numbers per token) and adds the training recipe that deeper models need: learning-rate warmup and decay, and dropout.
