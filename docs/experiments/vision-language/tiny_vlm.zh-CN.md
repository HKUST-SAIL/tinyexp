---
html_title: 用 CPU 训练视觉语言模型：TinyVLM 看图问答实验
description: 再遮住一列像素，模型还能答对颜色和形状，为什么却把菱形描述成了圆形？先在浏览器里试，再用 PyTorch 从零训练自己的模型。
---

# TinyVLM 回答问题时看图了吗？

[在浏览器里玩](https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/) · [在 Colab 训练](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb) · [实验源码](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py) · [English](tiny_vlm.md)

[CLIP](clip.zh-CN.md) 从 30 句候选描述中找出最匹配的一句。TinyVLM 看到同一张蓝色三角形时，要自己生成 `blue`、`triangle`，然后停下来。训练时，两个模型都没见过这个组合。

## 试试一列像素挑战

打开[橙色菱形](https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/)，点击**再遮住一列**。遮住 12 列时，模型能正确描述图片。遮住 13 列时，单问颜色和形状还是对的，完整描述却变成了 `orange circle`（橙色圆形）。遮得更多会怎样？点击**再遮住三列**。[遮住 16 列](https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/?cover=16)时，描述又变回了 `orange diamond`（橙色菱形）。

[![单独问时，模型回答橙色和菱形，整句描述却是橙色圆形。](../../assets/tiny-vlm-lab.png)](https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/?cover=13)

[浏览器里的模型](https://huggingface.co/zengarden/tinyexp-tinyvlm)在本机读取 32×32 像素。斜线区域在输入中是纯白色，回答按遮挡前的原图评分。展开**自己换图试试**可以更换颜色和形状，勾选**只给问题，不给图**会完全移除视觉词元。网页版使用居中图形，下文使用另一次训练的模型，在随机生成的图片上评估。

**哪个词变了？** 三次描述的第一个词都是 `orange`。下面是模型预测下一个词时给出的概率：

| 遮住的列数 | `diamond`（菱形） | `circle`（圆形） |
| ---: | ---: | ---: |
| 12 | **60.84%** | 39.05% |
| 13 | 17.22% | **82.69%** |
| 16 | **67.43%** | 32.44% |

[三个问题共用四个视觉词元](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py#L76-L85)，但[各自生成答案](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py#L95-L104)。预测第二个词时，除了图片，模型只读到描述指令和自己刚生成的 `orange`。你能找到另一张单问都对、整句却错的图吗？

## 先看换图后答案怎么变

在 Colab 选择「运行时 → 全部运行」，然后在最后一个单元格更换颜色或形状。

模型在 CPU 上从零训练，本地画图，无需下载数据或权重。

已装好 CPU 入门实验的环境就跳过第一行。[Linux 或 Windows 仅装 CPU 版](../../getting-started.zh-CN.md#cpu-only-pytorch) · [安装指南](../../getting-started.zh-CN.md#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

打开 `output/tiny_vlm_exp/predictions.png`。每行左边是一张留出组合的新图，右边是打乱配对后换进来的图。中间三列分别用同一张原图独立提问，绿色表示答对，红色表示答错。

![蓝色三角形换成绿色三角形后，描述随之改变；绿色方块的形状答错，但完整描述正确。](../../assets/tiny-vlm.png)

| 问题 | 第一行原图的回答 |
| --- | --- |
| `What color is it?` | `blue` |
| `What shape is it?` | `triangle` |
| `Describe the whole image.` | `blue triangle` |

第一行换图后，描述变成了 `green triangle`。再看第二行：单问形状时模型答 `cross`，要求描述整张图时却答对了 `green square`。**描述是根据第三个问题逐词生成的**，并非把前两个答案拼起来。

## 换掉图片，保留原答案评分

测试固定种子 2026，用 [CLIP 的绘图规则](clip.zh-CN.md)生成 32 组图。每组包含 6 种颜色和 5 种形状的全部组合，共 768 张已见组合新图、192 张留出组合新图。图中展示第一组的全部六个留出组合。`log.txt` 记录所有图片的准确率，答案的词序和结束标记都要正确。

| 训练 1,000 步，种子 42 | 颜色 | 形状 | 完整描述 |
| --- | ---: | ---: | ---: |
| 已见组合，原图 | 100.0% | 100.0% | 100.0% |
| 留出组合，原图 | 95.8% | 90.6% | 86.5% |
| 留出组合，打乱配图 | 20.3% | 24.0% | 4.2% |
| 留出组合，纯白图片 | 16.7% | 16.7% | 0.0% |
| 留出组合，只给问题 | 16.7% | 16.7% | 0.0% |

打乱配图时，问题和评分目标保持不变。例如第一行的 `green triangle` 正确描述了新图，但相对于原图的 `blue triangle` 要算错。所有图片的问题相同，解码也没有随机性，所以程序直接对 960 张图的回答做一次随机排列。白图仍经过视觉编码器，纯文本则移除视觉前缀，保持文字的位置编号不变。两组分数相同不代表生成的词相同。

结果表明图片确实影响回答。这个实验只测试同一套绘图规则和三个固定问题下的组合泛化。

## 图片如何进入语言模型？

1. **画图**。每步为 24 个训练组合各画一张 32 × 32 的 RGB 图，随机改变位置、大小和亮度。每张图配三个问题，共 72 条序列。
2. **加入视觉前缀**。三层卷积把图片编码成 2 × 2 的特征网格。线性层把每个位置投影成一个 64 维向量。把四个向量放在问题词向量之前，送进两层 [Tiny GPT](../language-models/tiny_gpt.zh-CN.md) 的因果注意力模块。
3. **只给答案打分**。训练时，问题最后一个词预测答案第一个词。后续位置读入前面的正确答案词，预测下一个词，直到 `<eos>`。图像、问题和填充符不作为预测目标。评估时改为读入模型自己生成的词，每次选概率最高的词，最多生成三个词元（含结束标记）。

## 缩短训练或重载模型

```bash
python -m tinyexp.examples.vision_language.tiny_vlm_exp train_cfg.steps=100 exp_name=vlm_short
python -m tinyexp.examples.vision_language.tiny_vlm_exp mode=eval
```

第一条命令将短训练单独保存在 `output/vlm_short/`。100 步时，留出组合的颜色准确率为 66.7%，完整描述只有 23.4%。第二条读取默认实验的 `last.ckpt`，使用保存的模型配置重新评估。可以用 `resume_from` 指定其他评估权重。

训练种子也有影响。保持测试图不变，分别加上 `seed=43 exp_name=vlm43` 和 `seed=44 exp_name=vlm44` 训练 1,000 步，留出组合的完整描述准确率分别为 99.5% 和 75.5%。种子 44 的颜色和形状准确率分别为 99.5% 和 99.0%，单独答对两个属性并不保证能生成正确描述。

单卡训练可用 `accelerator_cfg.accelerator=ddp exp_name=vlm_gpu`，保持单进程。模型有 131,430 个参数，默认使用 FP32 和 AdamW，学习率为 0.003。Intel Xeon Silver 4314 双线程实测 25.11 秒，峰值进程内存 898 MiB，包含启动、1,000 步训练、保存、评估和绘图。环境为 Python 3.12.10、PyTorch 2.11.0+cu128。

## 试试自己的想法

**四个视觉词元需要各自的图像特征吗？** [以可编辑方式安装源码](../../getting-started.zh-CN.md#from-source)，打开 `tinyexp/examples/vision_language/tiny_vlm_exp.py`。在 `TinyVLM.forward` 里，把 `self.projector(patches)` 换成 `self.projector(patches.mean(dim=1)[:, None, :])`。四个位置现在共用一个平均特征向量，仍各自保留位置嵌入。在默认 CPU 训练命令后加上 `exp_name=vlm_mean`，重新训练。

固定种子 42，训练 1,000 步，对比 `held out | matched`。颜色准确率从 **95.8% 升到 99.0%**，形状准确率从 **90.6% 降到 84.4%**，完整描述准确率从 **86.5% 降到 83.9%**。如果只看完整描述，你会错过哪项变化？
