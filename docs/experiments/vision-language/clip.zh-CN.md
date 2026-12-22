# 用 CLIP 做图文检索

[单文件实验](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/clip_exp.py) · [CLIP 论文](https://arxiv.org/abs/2103.00020)

**见过蓝色圆形和红色三角形，模型能找到蓝色三角形吗？** 我们从训练集中拿走 `blue triangle` 等 6 个组合，看看模型能否把学过的颜色和形状重新组合起来。

**跟着代码看一次搜索。** [文本编码器对两个词向量取平均](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/clip_exp.py#L92-L96)，所以只要分别学过 `blue` 和 `triangle`，就能拼出这个新组合的向量。能拼出来不代表能找对图片：[排名时仍有全部 30 个候选](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/clip_exp.py#L105-L109)。先猜猜第 50 步时，蓝色圆形和其他颜色的三角形谁会排在前面？查看前五名，再对比第 400 步。

## 先找蓝色三角形

程序在本地画图，无需下载数据或预训练权重。

已装好 CPU 入门实验的环境就跳过第一行。[Linux 或 Windows 仅装 CPU 版](../../getting-started.zh-CN.md#cpu-only-pytorch) · [安装指南](../../getting-started.zh-CN.md#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_language.clip_exp
```

双线程 CPU 实测约 8 秒。打开 `output/clip_exp/retrieval.png`，左侧每行是按文字检索出的前五张图，绿框标出正确答案。数字是余弦相似度，越大越相似。

![400 步后，蓝色三角形排名第一，右侧矩阵的对角线明显加深](../../assets/clip-400.png)

第一行，蓝色三角形以 **0.82** 排在第一，绿色三角形排第二。第二行也找对了绿色方块。反过来，给模型看这个方块，让它挑一句描述，结果怎样？

```text
green square -> green cross 0.67, green square 0.63, green circle 0.60, ...
```

它把绿色十字排在了第一。右图的每一行代表一张图片，每一列代表一句文字。**文搜图沿列找最大值，图搜文沿行找最大值**，同一个分数可以是列里最高、行里第二。终端和 `log.txt` 会列出这组图片各自最匹配的五句描述。

## 只训练 50 步会怎样？

保持种子 42 和测试图片不变，把训练从 400 步缩到 50 步。用另一个实验名分开保存结果。

```bash
python -m tinyexp.examples.vision_language.clip_exp train_cfg.steps=50 exp_name=clip_short
```

![50 步时前五张图都是蓝色，正确的三角形只排第四，矩阵中同色的方块很明显](../../assets/clip-50.png)

这次前五张图都是蓝色，三角形只排第四。矩阵按颜色分组，每组依次为三角形、圆形、正方形、菱形和十字。50 步时同色的 5 × 5 方块很明显，到 400 步时，颜色和形状都匹配的对角线更突出。

## 怎么判断模型学会了多少？

评估固定种子 2026，生成 32 组新图。每组都在全部 30 个候选中检索，图中只展示第一组。每个方向有 768 次已见组合查询和 192 次留出组合查询。**R@1** 统计正确答案排第一的比例，**R@5** 统计排进前五的比例。

| CPU 训练步数 | 查询组合 | 图搜文 R@1 | 图搜文 R@5 | 文搜图 R@1 | 文搜图 R@5 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 50 | 已见 | 47.8% | 99.5% | 54.6% | 100% |
| 50 | 留出 | 14.1% | 83.3% | 53.6% | 98.4% |
| 400 | 已见 | 99.9% | 100% | 100% | 100% |
| 400 | 留出 | 87.5% | 100% | 97.9% | 100% |

400 步后，蓝色三角形在两个方向都答对了 32 次，绿色方块图搜文只答对 12 次。换训练种子也有影响。追加 `seed=43 exp_name=clip43` 或 `seed=44 exp_name=clip44` 后，留出组合的图搜文 R@1 分别为 100% 和 88.5%。这项实验只检验同一套绘图规则下的组合泛化。

## 两个编码器怎样学习配对？

1. **画图**。6 种颜色和 5 种形状共 30 个组合。留出蓝色三角形、红色圆形、绿色方块、橙色菱形、紫色十字和黄色三角形。每步为其余 24 个组合各画一张 32 × 32 的图，随机改变位置、大小和亮度。每批描述只出现一次，避免把同样正确的图片当成负例。
2. **编码**。三层卷积网络把图片变成 32 维向量。文本按空格拆成两个词，从 11 个词的词表里取出两个可学习的向量，求平均。两个编码器共 26,016 个参数。
3. **对齐**。向量归一化后做点积，得到 24 × 24 的相似度矩阵。第 `i` 张图对应第 `i` 句描述。分数除以温度 0.07，分别按行和按列计算交叉熵，再取平均。这样两个方向都在学习把正确配对排到第一。

## 试试自己的想法

修改代码前，先[以可编辑方式安装源码](../../getting-started.zh-CN.md#from-source)。

**只训练一个检索方向，两个方向都能学会吗？** 在 `clip_exp.py` 里，把 `contrastive_loss` 的最后一行改为 `return F.cross_entropy(logits, matches)`，只按行计算损失。在默认 CPU 训练命令后加上 `exp_name=clip_rows`，重新训练。

固定种子 42，训练 400 步后，留出组合的以图搜文 R@1 从 **87.5% 升到 92.7%**，反向的以文搜图也从 **97.9% 升到 100%**。换种子 43 再对比一次：这个种子下，原来的双向损失在以图搜文上已经拿到了 100%。

## 重载和单卡运行

第一条命令读取 `output/clip_exp/last.ckpt` 重新评估。后两条使用支持 CUDA 的 PyTorch 在单卡上训练和评估，`ddp` 后端只启动一个进程。

```bash
python -m tinyexp.examples.vision_language.clip_exp mode=eval
python -m tinyexp.examples.vision_language.clip_exp accelerator_cfg.accelerator=ddp exp_name=clip_gpu
python -m tinyexp.examples.vision_language.clip_exp accelerator_cfg.accelerator=ddp exp_name=clip_gpu mode=eval
```

实测环境为 Python 3.12.10、PyTorch 2.11.0+cu128，默认 FP32，AdamW 学习率 0.003。计时包含启动、400 步训练、保存、评估和绘图。Intel Xeon Silver 4314 双线程耗时 8.47 秒，峰值进程内存 868 MiB。RTX 4080 耗时 6.99 秒，PyTorch 张量峰值显存 24.0 MiB，不含 CUDA 上下文和空闲缓存。单卡种子 42 的留出组合图搜文、文搜图 R@1 分别为 82.8% 和 97.4%。
