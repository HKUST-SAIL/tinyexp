---
html_title: Train a Tiny Character-Level GPT on CPU with PyTorch
description: >-
  Train on Alice’s Adventures in Wonderland. Compare two checkpoints in your browser
  and trace how the model spells Rabbit one character at a time.
---

# Pretrain a character GPT on CPU

[Single-file experiment](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py)

**What comes after `Alic`?** Train a small GPT on the first eleven chapters of *Alice's Adventures in Wonderland* and watch it learn to spell. It learns to continue text. It has never been trained to answer questions.

**[Watch Tiny GPT write the next word](https://hkust-sail.github.io/tinyexp/play/tiny-gpt/).** Try three excerpts from chapter one, part of the training text. After `…when suddenly a White `, the model writes `was` at step 750 and `Rabbit` at step 1,500. How does it spell a word if it only predicts one character at a time?

**Follow one prediction in the code.** [Causal attention](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py#L58-L65) lets each character read itself and earlier positions. The [last position](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py#L78-L85) predicts the next character. The browser takes the most likely one, appends it and repeats: `R` → `Ra` → `Rab` → `Rabbit`. The [CPU experiment](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py#L169-L179) samples from the probabilities instead and continues for 120 characters.

## Run offline

The book is bundled. Run in a writable directory to train, generate text and evaluate offline after installation. Our default run took about 35 seconds on two CPU threads.

Already set up the CPU lab? Skip the first line. [CPU-only setup for Linux or Windows](../../getting-started.md#cpu-only-pytorch) · [Installation guide](../../getting-started.md#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.language_models.tiny_gpt_exp
```

Watch the three continuations in the terminal. The prompt, seed and temperature (0.8) stay fixed while the model learns.

| Update | Beginning of the sample (seed 42) |
| ---: | --- |
| 0 | `Alice was ur—X;JiCU-pTv-sYut ù_v-e _*E“B“;Ym` |
| 750 | `Alice was tridy. “I plassion you eyep door, you know?”` |
| 1,500 | `Alice was the could be what is tail. And when there are throught it a grow` |

The model learned spaces, common words and some punctuation. It still invents words and loses track of the sentence.

Training creates two files in `output/tiny_gpt_exp/`. `log.txt` records settings, samples and scores across runs. `last.ckpt` stores the model and training state.

## Guess one letter, then score a whole chapter

For two blanks in chapter XII, `guess` is the most likely letter and `P('e')` is the probability of `e`. The table shows the probability of the **correct letter** in each passage.

| Text up to the blank | Answer | Last 8 characters | Last 64 characters |
| --- | --- | ---: | ---: |
| `…looking hard at Alic_` | `e` in *Alice* | 98.26% | 96.38% |
| `…forgetting in the fl_` | `u` in *flurry* | 1.08% | 1.37% |

Both windows favored `e` after `Alic`. Both guessed `a` after `fl`. More context can help on average even when it hurts on a particular letter.

**Bits per character (BPC)** measures how surprising the correct character was. Giving it a 50% chance costs 1 bit, and 25% costs 2 bits. We average this cost over 11,446 predictions. Lower is better. The bigram baseline uses just the previous character and counts adjacent pairs in the training text, adding one to each count before normalization.

| Training seed | Bigram | GPT, 8 chars | GPT, 64 chars |
| ---: | ---: | ---: | ---: |
| 42 | 3.4416 | 2.3360 | 2.2794 |
| 43 | 3.4416 | 2.2740 | 2.2348 |
| 44 | 3.4416 | 2.2890 | 2.2270 |

Each model trains once. Evaluation starts at character 65 of the held-out text and scores every remaining character once. For short context, the last eight inputs retain positions 56–63. Removing the earlier characters raised BPC by 0.053 on average. This measures sensitivity to truncation on one chapter. It cannot establish whether the model understands the story.

## Try two characters without retraining

Run `mode=eval` in the same directory to reload the saved model and compare scores and continuations with 2 versus 64 characters of context.

```bash
python -m tinyexp.examples.language_models.tiny_gpt_exp mode=eval short_context=2
```

With only `ic` in view, the probability of `e` dropped to **36.84%**. The two-character score was 3.8523 BPC, worse than the bigram baseline. Can `short_context=4` beat it?

To change the opening, use English letters and spaces. The alphabet comes from the book and excludes digits. The quotes below preserve the trailing space.

```bash
python -m tinyexp.examples.language_models.tiny_gpt_exp mode=eval short_context=2 'prompt="The Queen "'
```

In our run, both two-character continuations began with `trid`. Once the model wrote `tr`, it could only see those two letters. With the same random seed, the rest of the samples matched too. The longer window produced `Alice was the could be` and `The Queen trials up`. Scoring uses the original book at every step, so the scores stay the same when you change the prompt.

## Training details

- The public-domain text is Lewis Carroll's [Alice's Adventures in Wonderland](https://www.gutenberg.org/ebooks/11), transcribed by Arthur DiBianca and David Widger, June 2025 edition. The bundled file contains the chapters only. The loader splits before chapter XII, collapses whitespace and builds a 72-character alphabet from the 131,069 training characters.
- Each update samples 32 windows of 65 characters. The targets are shifted one character ahead. For example, `Alic` predicts `lice`. Causal attention hides future characters. The two-layer, four-head GPT has width 64 and 113,480 parameters.
- The default 1,500 updates took **35.06 s** with **901 MiB peak process RSS** on an Intel Xeon Silver 4314, two CPU threads, FP32, Python 3.12.10, PyTorch 2.11.0+cu128. This seed-42 run includes startup, training, sampling, checkpoint saving and evaluation. Set `seed=43 exp_name=seed43` or `seed=44 exp_name=seed44` to repeat the other runs.

## Run on one GPU (optional)

As in MNIST, `accelerator_cfg.accelerator` selects the backend. The default is `cpu`. With CUDA-enabled PyTorch, choose `ddp` for one GPU. Tiny GPT runs in a single process. Use `exp_name=gpt_gpu` to keep the CPU checkpoint separate.

```bash
python -m tinyexp.examples.language_models.tiny_gpt_exp accelerator_cfg.accelerator=ddp exp_name=gpt_gpu
python -m tinyexp.examples.language_models.tiny_gpt_exp accelerator_cfg.accelerator=ddp exp_name=gpt_gpu mode=eval
```

On one RTX 4080, the full 1,500-step run took **21.75 s** with **53.4 MiB** of peak PyTorch tensor memory on the GPU. This figure excludes the CUDA context and cached free memory. With seed 42, chapter XII scored 2.3295 BPC with 8 characters and 2.2570 with 64. The examples above come from the CPU runs. Samples and scores can differ across devices even with the same seed.

## Continue training

Start from the CPU checkpoint at step 1,500. `train_cfg.steps` sets the new total, so this runs another 1,500 updates.

```bash
python -m tinyexp.examples.language_models.tiny_gpt_exp resume_from=output/tiny_gpt_exp/last.ckpt train_cfg.steps=3000 exp_name=gpt_long
```

With seed 42, the 64-character score fell from 2.2794 to 2.2648 BPC. Resume with the same backend and precision. The saved learning rate carries over unless you set `train_cfg.lr`.

## Try your own idea

[Install the editable source](../../getting-started.md#from-source) before changing the code.

**Does a longer context still help without learned positions?** In `tiny_gpt_exp.py`, replace the first line of `TinyGPT.forward` with `x = self.token(tokens)`. Leave `self.position` in the constructor so the other weights start identically. Repeat the original CPU training command with `exp_name=gpt_no_pos`, starting from scratch.

At seed 42 after 1,500 updates, the model with 64 characters of context was **more** confident about the `e` in `Alice` (96.38% → 98.46%) but scored **worse** across the chapter (2.2794 → 2.9755 BPC). Without position embeddings, eight characters actually scored better than 64: **2.6149 BPC**. Would you pick the same window based on `Alice` alone?

Tiny GPT predicts one character at a time. Next, [train a small base language model called MiniMind](minimind_pretrain.md) to predict pieces of words, then [teach it to answer questions using example conversations](minimind.md).
