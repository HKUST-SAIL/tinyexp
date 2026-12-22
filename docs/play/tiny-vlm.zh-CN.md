---
play: tiny-vlm
hide: [toc]
title: 只差一列像素，TinyVLM 会改口吗？
description: 同一张图，三个问题。再遮住一列，哪个回答会变？
---

## 在 CPU 上训练自己的 TinyVLM

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

[训练教程](../experiments/vision-language/tiny_vlm.zh-CN.md) · [PyTorch 源码](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/vision_language/tiny_vlm_exp.py) · [在 Colab 训练](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb) · [模型权重](https://huggingface.co/zengarden/tinyexp-tinyvlm)
