---
play: tiny-gpt
image: assets/tiny-gpt-lab.png
hide: [toc]
title: Can Tiny GPT write the next word?
description: Tiny GPT trained on the first 11 chapters of Alice in Wonderland. Give it half a line from chapter one and watch it write, letter by letter.
---

## Train your own Tiny GPT on CPU

One default run took [35 seconds](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md#cpu-experiments) on two Intel Xeon Silver 4314 threads after installation. The browser picks the most likely next character to spell one word. During training, the model samples 120 characters after `Alice was` at three stages. Which sample reads most like English?

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.language_models.tiny_gpt_exp
```

[CPU tutorial](../experiments/language-models/tiny_gpt.md) · [PyTorch source](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py) · [Model weights](https://huggingface.co/zengarden/tinyexp-tinygpt)
