---
play: tiny-gpt
hide: [toc]
title: 读过《爱丽丝》之后，它能写出下一个词吗？
description: Tiny GPT 读过《爱丽丝梦游仙境》的前 11 章。给它第一章的半句话，看它逐字拼出下一个词。
---

## 在 CPU 上训练自己的 Tiny GPT

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.language_models.tiny_gpt_exp
```

[训练教程](../experiments/language-models/tiny_gpt.zh-CN.md) · [PyTorch 源码](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py) · [模型权重](https://huggingface.co/zengarden/tinyexp-tinygpt)
