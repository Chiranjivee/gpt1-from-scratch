# Glossary

**Activation function**: A bend applied after a matrix multiply (GELU in GPT-1). Without it, any stack of layers collapses into one matrix multiply.

**Adam / AdamW**: An optimizer that gives each weight its own adaptive step size. AdamW applies weight decay separately from the gradient step.

**Attention head**: One independent attention computation over a slice of the vector (64 numbers in GPT-1).

**Backpropagation**: The algorithm that computes the gradient of the loss for every weight, working backwards from the output.

**Batch**: The group of sequences processed together for one update. GPT-1: 64 sequences of 512 tokens.

**Bigram model**: A model that predicts the next token from the current token only. See [Stage 0](../stages/stage0-bigram.md).

**BPE (byte-pair encoding)**: A tokenizer built by repeatedly merging the most frequent pair of neighbouring symbols.

**Causal mask**: Hides later positions so each token can only attend to itself and earlier tokens.

**Context length**: The maximum number of tokens the model sees at once (512 in GPT-1).

**Cross-entropy loss**: \(-\log p\) of the correct next token, averaged. The quantity training minimises.

**Decoder-only**: A transformer with only masked self-attention blocks and no separate encoder. The GPT family.

**Dropout**: Randomly zeroing a fraction of values during training to prevent over-reliance on any one path.

**Embedding**: A learned vector representing a token (or a position).

**Epoch**: One full pass over the training data. GPT-1 did 100.

**Feed-forward network (FFN)**: The per-token two-layer network in each block (768 &rarr; 3,072 &rarr; 768 in GPT-1).

**Fine-tuning**: Further training of a pre-trained model on a small labeled dataset for a specific task.

**FLOPs**: Floating-point operations, a measure of compute. Training costs about 6 &times; parameters &times; tokens.

**Gradient**: The slope of the loss with respect to a weight: which way, and how strongly, to change it.

**Hidden layer**: A layer between the input and the output of a network. Its numbers are not inputs or predictions; they are intermediate results the network learns to compute.

**LayerNorm**: Rescales each token's vector to a standard range, with a learned scale and shift.

**Learning rate**: How big each update step is.

**Logits**: The raw scores for each vocabulary token before softmax.

**MLP (multi-layer perceptron)**: A network made of matrix multiplies with an activation function between them. GPT-1's feed-forward network is a two-layer MLP. See [Stage 1](../stages/stage1-embeddings-mlp.md).

**Parameter / weight**: A learned number in the model. GPT-1 has about 117 million.

**Perplexity**: \(e^{\text{loss}}\). GPT-1 reached 18.4 on BooksCorpus.

**Pre-training**: Training on large unlabeled text with the next-token objective.

**Residual connection**: Adding a sub-layer's input to its output, so it learns a correction.

**Sampling**: Generating text by picking each next token at random, in proportion to the model's probabilities.

**Softmax**: Turns a list of scores into probabilities that sum to 1.

**Token**: One piece of text after tokenization: a word, part of a word, or a character.

**Warmup**: Ramping the learning rate up from zero at the start of training.

**Weight tying**: Using the same matrix for the input embedding and the output layer.

**Width (d, hidden size)**: The length of each token's vector inside the model. 768 in GPT-1.
