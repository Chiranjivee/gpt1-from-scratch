# Sources

## Primary

- Radford, Narasimhan, Salimans, Sutskever (2018). [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). The GPT-1 paper: architecture, training settings, dataset choice, ablations.
- OpenAI (June 11, 2018). [Improving language understanding with unsupervised learning](https://openai.com/index/language-unsupervised/). Blog post announcing GPT-1.
- [openai-community/openai-gpt model card](https://huggingface.co/openai-community/openai-gpt) on Hugging Face. The released GPT-1 weights and tokenizer.
- [alexghergh/gpt1](https://huggingface.co/alexghergh/gpt1/blob/main/README.md): a re-creation that notes the original was trained for 1 month on 8 GPUs (P600s).

## Background papers (to read next)

- Bengio, Ducharme, Vincent, Jauvin (2003). *A Neural Probabilistic Language Model*. The embedding + small network design used in [Stage 1](../stages/stage1-embeddings-mlp.md).
- Vaswani et al. (2017). *Attention Is All You Need*. The original Transformer (6 layers, 512 wide, 8 heads, learned vs sine positions).
- Zhu et al. (2015). *Aligning Books and Movies*. Introduced BooksCorpus.
- Sennrich et al. (2016). *Neural Machine Translation of Rare Words with Subword Units*. BPE for language.
- Hendrycks and Gimpel (2016). *Gaussian Error Linear Units (GELUs)*.
- Devlin et al. (2018). *BERT*. BERT-base copies GPT-1's 12 / 768 / 12 shape.
- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners*. GPT-2: pre-LN, 1,024 context, byte-level BPE.
- Kaplan et al. (2020). *Scaling Laws for Neural Language Models*.
- Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models* ("Chinchilla"): about 20 tokens per parameter.
- Geva et al. (2021). *Transformer Feed-Forward Layers Are Key-Value Memories*.

## Hardware speed (used for the stage 6 estimates)

- Feng, Xu, Wang and Lin (2025). [*Profiling Apple Silicon Performance for ML Training*](https://arxiv.org/abs/2501.14925). M2-generation Macs against NVIDIA GPUs. Source of the Mac reasoning in [stage 6](../stages/stage6-gpt1-timing.md). Read as text only: the numbers in its tables were not checked.
- Lambda (2022). [*RTX 4090 vs RTX 3090 Deep Learning Benchmark*](https://lambdalabs.com/blog/nvidia-rtx-4090-vs-rtx-3090-deep-learning-benchmark).
- Harvard Kempner Institute handbook (2026). [*Which Kempner Partition Should Your Job Run On?*](https://handbook.eng.kempnerinstitute.harvard.edu/technical_blog/choosing_gpu_partition.html) A100 against H100 on a small transformer training step.
- OpenAI (2018). [*Improving Language Understanding with Unsupervised Learning*](https://openai.com/research/language-unsupervised). The blog post that gives "1 month on 8 GPUs".
- Mac Studio with M5 Max and M5 Ultra, announced 2026-08-25: [9to5Mac](https://9to5mac.com/2026/08/25/apple-unveils-next-generation-mac-studio-with-m5-max-and-m5-ultra/), and early M5 Max GPU benchmark scores from [MacRumors](https://www.macrumors.com/2026/03/05/m5-max-geekbench-benchmarks/).

## Datasets for our stages

- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) (about 1MB of Shakespeare plays, character-level), from Andrej Karpathy's char-rnn repo. Used in [Stage 0](../stages/stage0-bigram.md).
- TinyStories (Eldan and Li, 2023): short stories with a small vocabulary.
- FineWeb-Edu (Hugging Face): filtered educational web text.
- Project Gutenberg: public-domain books.
