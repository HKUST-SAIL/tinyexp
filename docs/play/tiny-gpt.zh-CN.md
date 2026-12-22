---
play: tiny-gpt
image: assets/tiny-gpt-lab.png
hide: [toc]
title: 读过《爱丽丝》之后，它能写出下一个词吗？
description: Tiny GPT 读过《爱丽丝梦游仙境》的前 11 章。给它第一章的半句话，看它逐字拼出下一个词。
---

## 在 CPU 上训练自己的 Tiny GPT

安装后，默认配置在 Intel Xeon Silver 4314 双线程上[实测约 35 秒](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md#cpu-experiments)。网页每次选概率最高的字符，拼出一个词。训练时，模型会在三个阶段从 `Alice was` 开始，按概率采样续写 120 个字符。看看哪一段最像英文？

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.language_models.tiny_gpt_exp
```

[训练教程](../experiments/language-models/tiny_gpt.zh-CN.md) · [PyTorch 源码](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py) · [模型权重](https://huggingface.co/zengarden/tinyexp-tinygpt)
