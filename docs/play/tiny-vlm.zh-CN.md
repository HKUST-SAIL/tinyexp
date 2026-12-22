---
play: tiny-vlm
image: assets/tiny-vlm-lab.png
hide: [toc]
title: 只差一列像素，TinyVLM 会改口吗？
description: 同一张图，三个问题。再遮住一列，哪个回答会变？
---

## 在 CPU 上训练自己的 TinyVLM

安装后，默认配置在 Intel Xeon Silver 4314 双线程上[实测约 25 秒](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md#cpu-experiments)。程序会自动生成训练图片。打开 `output/tiny_vlm_exp/predictions.png`，看看换一张图后，哪些回答变了？

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

[训练教程](../experiments/vision-language/tiny_vlm.zh-CN.md) · [PyTorch 源码](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py) · [在 Colab 训练](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb) · [模型权重](https://huggingface.co/zengarden/tinyexp-tinyvlm)
