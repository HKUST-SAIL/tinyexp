---
play: tiny-vlm
image: assets/tiny-vlm-lab.png
hide: [toc]
title: Will TinyVLM change its mind?
description: One picture, three questions. Cover one more column of pixels. Which answer changes?
---

## Train your own TinyVLM on CPU

One default run took [25 seconds](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md#cpu-experiments) on two Intel Xeon Silver 4314 threads after installation. TinyVLM draws its own training images. Open `output/tiny_vlm_exp/predictions.png` to see which answers change when you swap the picture.

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

[CPU tutorial](../experiments/vision-language/tiny_vlm.md) · [PyTorch source](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py) · [Train in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb) · [Model weights](https://huggingface.co/zengarden/tinyexp-tinyvlm)
