---
html_title: 用 PyTorch 在 CPU 上从零训练字符级 GPT
description: 用《爱丽丝梦游仙境》英文原著训练 Tiny GPT。在浏览器里比较第 750 步和第 1,500 步的续写，看模型如何逐个字母拼出 Rabbit。
---

# 用 CPU 从零训练 Tiny GPT

[查看单文件实验](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py)

**读到 `Alic`，你会猜下一个字母是 `e` 吗？** 用《爱丽丝梦游仙境》英文原著的前 11 章训练一个小模型，再用第 12 章考它。它学的是逐字续写，还没学过怎样回答问题。

**[看 Tiny GPT 写出下一个词](https://hkust-sail.github.io/tinyexp/play/tiny-gpt.zh-CN/)。** 试试训练时读过的第一章里的三个片段。读到 `…when suddenly a White `，模型在第 750 步写出 `was`，第 1,500 步写出 `Rabbit`。它一次只能预测一个字符，怎么拼出整个词？

**跟着代码看一次预测。** [因果注意力](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py#L58-L65)让每个字符只能读取自己和前文。模型用[最后一个位置](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py#L78-L85)预测下一个字符。网页版每次选概率最高的字符，接到末尾再预测：`R` → `Ra` → `Rab` → `Rabbit`。[CPU 实验](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py#L169-L179)则按概率随机抽取，连续生成 120 个字符。

## 第一次运行

小说已随包提供。安装后可在可写目录里离线完成训练、续写和评估，双线程 CPU 实测约 35 秒。

已装好 CPU 入门实验的环境就跳过第一行。[Linux 或 Windows 仅装 CPU 版](../../getting-started.zh-CN.md#cpu-only-pytorch) · [安装指南](../../getting-started.zh-CN.md#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.language_models.tiny_gpt_exp
```

观察终端里的三次续写。开头、随机种子和采样温度（0.8）都相同，只有模型权重在变。

| 训练步数 | 默认种子 42 的续写片段 |
| ---: | --- |
| 0 | `Alice was ur—X;JiCU-pTv-sYut ù_v-e _*E“B“;Ym` |
| 750 | `Alice was tridy. “I plassion you eyep door, you know?”` |
| 1,500 | `Alice was the could be what is tail. And when there are throught it a grow` |

模型逐渐学会了用空格分隔单词，还会给对话加引号。它仍会写出 `throught` 这样的错词，整句话也读不通。

`output/tiny_gpt_exp/` 里有两个文件。`log.txt` 记录配置、续写和历次评分，`last.ckpt` 保存模型和续训状态。

## 先猜一个字母，再看整章分数

程序从第 12 章挑了两处让模型填空。`guess` 是模型认为最可能的字母，`P('e')` 是它分给 `e` 的概率。下表比较的是**正确字母**的概率。

| 原文片段 | 正确字母 | 看前 8 个字符 | 看前 64 个字符 |
| --- | --- | ---: | ---: |
| `…looking hard at Alic_` | `Alice` 的 `e` | 98.26% | 96.38% |
| `…forgetting in the fl_` | `flurry` 的 `u` | 1.08% | 1.37% |

第一处，两组都猜 `e`，只看 8 个字符反而更有把握。第二处，两组都猜 `a`，都错了。多看前文到底有没有帮助？再看整章的平均表现。

**每字符比特数（BPC）越低越好。** 给正确字符 50% 的概率，代价是 1 比特。只给 25%，代价就升到 2 比特。表里的分数是 11,446 次预测的平均代价。

作为对照，Bigram 只看前一个字符。比如看到 `c`，它就统计训练文本里 `c` 后面各个字符出现了多少次。每个计数加一，避免概率为零。

| 训练种子 | Bigram | GPT 看 8 个字符 | GPT 看 64 个字符 |
| ---: | ---: | ---: | ---: |
| 42 | 3.4416 | 2.3360 | 2.2794 |
| 43 | 3.4416 | 2.2740 | 2.2348 |
| 44 | 3.4416 | 2.2890 | 2.2270 |

每个种子只训练一次。两组都从第 65 个字符开始，逐个预测到章末。截短前文时，最后 8 个字符保留原来的位置编号 56–63。三个种子下，保留 64 个字符平均降低了 0.053 BPC。这个结果说明截短前文会影响该模型在这一章的预测，还不能说明它读懂了故事。

## 改一个参数，无需重训

在同一目录运行 `mode=eval`，用刚保存的模型对比 2 个字符和 64 个字符的窗口。

```bash
python -m tinyexp.examples.language_models.tiny_gpt_exp mode=eval short_context=2
```

只看到 `ic` 时，模型给 `e` 的概率降到了 **36.84%**。整章分数变成 3.8523 BPC，比只看一个字符的 Bigram 还差。把 `short_context` 改成 `4`，能超过 Bigram 吗？

还可以换个开头。建议先用英文字母和空格。训练词表里没有数字和中文。下面的引号能保留 `Queen` 后的空格。

```bash
python -m tinyexp.examples.language_models.tiny_gpt_exp mode=eval short_context=2 'prompt="The Queen "'
```

实测两次短窗口续写都以 `trid` 开头。写出 `tr` 后，模型就只能看到这两个字母了。随机种子也相同，所以后面的续写完全一样。长窗口则分别写出了 `Alice was the could be` 和 `The Queen trials up`。评分时，模型每次读到的都是原文，所以换开头不会改变分数。

## 代码里发生了什么

- 数据来自 Lewis Carroll 的[公版英文原著](https://www.gutenberg.org/ebooks/11)，由 Arthur DiBianca 和 David Widger 转录，采用 2025 年 6 月版。程序先按章节切分，再合并连续空白，从 131,069 个训练字符中得到 72 种不同的字符。
- 每步随机抽取 32 段长度为 65 的文本。以更短的 `Alice` 为例，输入是 `Alic`，目标是 `lice`。每个位置都要猜下一个字符，因果注意力让它看不到后面的答案。
- 模型有 2 层，每层 4 个注意力头，宽度为 64，共 113,480 个参数。默认 1,500 步，使用 FP32。在 Intel Xeon Silver 4314 上用两个 CPU 线程，实测 35.06 秒，峰值进程内存 901 MiB。计时包括启动、训练、采样、保存和评估。环境为 Python 3.12.10 和 PyTorch 2.11.0+cu128。
- 在训练命令后追加 `seed=43 exp_name=seed43` 或 `seed=44 exp_name=seed44`，可以分别复现另外两组结果。

## 用单张 GPU 运行（可选）

和 MNIST 一样，用 `accelerator_cfg.accelerator` 选择训练后端。默认是 `cpu`。安装支持 CUDA 的 PyTorch 后，用 `ddp` 就能在单卡上运行。Tiny GPT 只用一个进程，`exp_name=gpt_gpu` 将结果与 CPU 实验分开保存。

```bash
python -m tinyexp.examples.language_models.tiny_gpt_exp accelerator_cfg.accelerator=ddp exp_name=gpt_gpu
python -m tinyexp.examples.language_models.tiny_gpt_exp accelerator_cfg.accelerator=ddp exp_name=gpt_gpu mode=eval
```

单张 RTX 4080 跑完 1,500 步及评估实测 **21.75 秒**。PyTorch 张量峰值显存为 **53.4 MiB**，不含 CUDA 上下文和空闲缓存。种子为 42 时，8 字符和 64 字符的测试分数分别为 2.3295 和 2.2570 BPC。上文的示例来自 CPU 实测。即使种子相同，换设备后续写和分数也可能不同。

## 继续训练

从 CPU 训练的第 1,500 步继续。`train_cfg.steps` 是新的总步数，下面这条命令会再训练 1,500 步。

```bash
python -m tinyexp.examples.language_models.tiny_gpt_exp resume_from=output/tiny_gpt_exp/last.ckpt train_cfg.steps=3000 exp_name=gpt_long
```

种子 42 下，64 字符的分数从 2.2794 降到 2.2648 BPC。续训请沿用原来的后端和精度。学习率默认沿用检查点里的值，可用 `train_cfg.lr` 修改。

<a id="try-your-own-idea"></a>

## 试试自己的想法

修改代码前，先[以可编辑方式安装源码](../../getting-started.zh-CN.md#from-source)。

**去掉位置嵌入，更长的前文还有用吗？** 在 `tiny_gpt_exp.py` 里，把 `TinyGPT.forward` 的第一行改成 `x = self.token(tokens)`。保留构造函数中的 `self.position`，让其他权重的初始值保持一致。在最初的 CPU 训练命令后加上 `exp_name=gpt_no_pos`，从零训练。

固定种子 42，训练 1,500 步。给出 64 个字符时，模型对 `Alice` 的 `e` **更有把握**了（96.38% → 98.46%），整章预测却**变差**了（2.2794 → 2.9755 BPC）。去掉位置嵌入后，8 个字符的窗口反而比 64 个字符更好，整章得分为 **2.6149 BPC**。要是只看 `Alice` 这一个词，你会选哪个窗口？

Tiny GPT 每次预测一个字符。下一步可以[从零训练一个小型语言基础模型 MiniMind](minimind_pretrain.zh-CN.md)，让它预测下一个文字片段，再[用示范对话教它回答问题](minimind.zh-CN.md)。
