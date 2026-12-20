# 用 Improved MeanFlow 一步生成图片

[原项目](https://github.com/haidog-yaqub/MeanFlow/tree/787c2400784942d7bd00b6d7736bd8d9252d05fa)

**从一片噪声到一张飞机图片，模型只算一次够吗？** [流匹配](flow_matching.zh-CN.md)学习每个时刻的变化速度。Improved MeanFlow（iMF）还学习一段时间内的平均速度，所以可以一次走完整段，也可以分成五步逐渐补足细节。模型直接接收类别引导强度，每一步只需计算一次。

<a id="cifar-10-results"></a>

## 对比一步、五步和 32 步的结果

| iMF 一步 | iMF 五步 | 流匹配 32 步 |
| --- | --- | --- |
| ![一步生成的图片](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/meanflow-cifar10-1step-cfg425.png)<br>计算 1 次，0.29 秒 | ![五步生成的图片](../../assets/meanflow-cifar10-5step-cfg425.png)<br>计算 5 次，0.25 秒 | ![流匹配 32 步生成的图片](../../assets/flow-matching-cifar10-32step-cfg425.png)<br>计算 64 次，0.45 秒 |

三组都使用最终的指数移动平均权重（EMA）、种子 42 和引导强度 4.25，按数据集顺序每类展示四张图。比较前两列的飞机和卡车。初始噪声相同，五步生成的轮廓更清楚，杂色也更少。

每组都在 RTX 4080 上启动新进程，计时只包含生成一批 40 张图的过程，不含读取检查点和编码 PNG。再次运行一步生成耗时 0.24 秒，输出的 PNG 逐字节相同。想看预热后不同步数的速度，可以阅读[采样速度对比](sampling.zh-CN.md)。

<a id="training-and-held-out-error"></a>

### 训练成本与测试集误差

单张 RTX 4080 用 50,000 张训练图训练一个有 1,314,400 个参数的扩散 Transformer（DiT）。训练 200 轮共更新 78,200 次，用时 72 分 37 秒，峰值分配显存为 1,008.5 MiB。作为对照的流匹配模型也更新了相同次数。

在没有做数据增强的 10,000 张测试图上，把图片和高斯噪声各取一半，比较两个模型从这个中间状态还原原图的能力。使用种子 2026、批量 128、引导强度 1，在 `[-1, 1]` 的像素尺度上计算均方误差，越低表示越接近原图。

| 还原方法 | 均方误差 |
| --- | ---: |
| iMF 预测当前时刻的速度 | 0.032624 |
| 流匹配预测当前时刻的速度 | 0.030997 |
| iMF 预测当前速度，类别标签依次错开一位 | 0.033705 |
| iMF 预测从 `t=0.5` 到 `r=0` 的平均速度，一步还原 | 0.033907 |

<a id="reproduce-the-full-run"></a>

## 复现完整训练和采样

[从源码安装 TinyExp](../../getting-started.zh-CN.md#from-source)，使用新的输出目录，把 `DATA_ROOT` 指向已有的 CIFAR-10 数据。训练会把 `last.ckpt` 写入 `$IMF_ROOT/meanflow_exp/`。中断后在训练命令末尾加上 `resume_from="$IMF_ROOT/meanflow_exp/last.ckpt"`，保持总轮数不变。

```bash
export IMF_ROOT=/tmp/tinyexp-imf-cifar10
export DATA_ROOT=/tmp/tinyexp-ddpm-cifar10/cifar10
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp device=cuda output_root="$IMF_ROOT" dataloader_cfg.data_root="$DATA_ROOT" train_cfg.epochs=200
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda output_root="$IMF_ROOT" sample_cfg.steps=1 sample_cfg.cfg_scale=4.25 sample_cfg.filename=one.png
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda output_root="$IMF_ROOT" sample_cfg.steps=5 sample_cfg.cfg_scale=4.25 sample_cfg.filename=five.png
```

### 本实验与原项目的设置

| 设置 | TinyExp | 原项目的 CIFAR-10 实验 |
| --- | --- | --- |
| DiT 宽度、深度、注意力头数、图块边长 | 128、4、4、4 | 512、12、8、2 |
| 训练量 | 每批 128 张，200 轮，共 78,200 次更新 | 每批 64 张，共 200,000 次更新 |
| 优化 | FP32 AdamW，固定学习率 `1e-4`，权重衰减为零，梯度范数上限为 5 | BF16，先预热再按余弦曲线衰减 |
| 采样 | EMA，引导强度 4.25，种子 42，每类四张 | README 示例使用一步和引导强度 2.0。对应配置的引导中点为 4.25，默认采样五步。 |

两边都从 logit-normal 分布中抽取两个时间并排序，学习 1 到 7.5 范围内的引导强度，随机丢弃 10% 的类别标签。网络有两个输出头，分别预测瞬时速度和平均速度。训练时用雅可比向量积（JVP）计算平均速度头在 `(z, t, r)` 空间沿 `(v_cond, 1, 0)` 方向的变化率。构造平均速度损失时将这个值从梯度计算图中分离。两个输出头都采用原项目逐图自适应的 L2 权重。详见[训练目标与采样器](https://github.com/haidog-yaqub/MeanFlow/blob/787c2400784942d7bd00b6d7736bd8d9252d05fa/meanflow.py)和[原始配置](https://github.com/haidog-yaqub/MeanFlow/blob/787c2400784942d7bd00b6d7736bd8d9252d05fa/configs/cifar10.py)。

### 使用原项目的检查点生成图片

`sample_cfg.upstream_weights` 读取原项目训练器保存的 CIFAR-10 `state_dict`，从张量推断宽度、深度、图块大小和注意力头数，严格加载两个速度头，按 CIFAR-10 类别顺序生成。对照原项目 README 时，请显式指定引导强度。

```bash
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample sample_cfg.upstream_weights=/tmp/tinyexp-imf-reference/step_0200000.pt sample_cfg.steps=1 sample_cfg.cfg_scale=2 output_root=/tmp/tinyexp-imf-reference
```

在 TinyExp 内训练兼容的 DiT 时，设置 `model_cfg.reference=true`。原网络的尺寸为 `model_cfg.width=512 model_cfg.depth=12 model_cfg.heads=8 model_cfg.patch=2`。优化器、调度和训练量仍沿用上表 TinyExp 一列。默认的小型 DiT 也可以继续读取原有的检查点。

## 核对两种实现的数值

从相同的非零权重开始，分别用原项目的 `MFDiT` 和 TinyExp 的兼容模型做 3 次 FP32 AdamW 更新。两边用相同的种子独立抽取时间、引导强度、噪声和要丢弃的标签。损失差为零，裁剪后梯度的最大绝对差为 `9.31e-10`，参数的最大绝对差为 `2.98e-8`。读入原模型的权重后，一步和五步生成的浮点图片都与参考结果完全一致。

在 CIFAR-10 的前 512 张训练图上，两边使用宽度 32、深度 2 的兼容模型，以种子 42 分别初始化，初始参数相同。按数据集顺序每批 8 张，不做增强，CPU 更新 64 次。每步为 NumPy 和 Torch 设置种子 `2026 + step`。损失、裁剪后梯度和权重的最大绝对差分别为 `0`、`3.73e-9` 和 `5.96e-8`。

另一次命令行检查使用完整的 59,105,816 参数原版结构和非零测试权重，选择飞机和汽车两类，种子 42、引导强度 2。一步和五步的 PNG 都与原采样器逐字节相同。页首的 CIFAR-10 图片来自训练过的小型模型，[原项目训练 20 万步后的一步生成效果](https://github.com/haidog-yaqub/MeanFlow/tree/787c2400784942d7bd00b6d7736bd8d9252d05fa#examples)尚未复现。

小型模型还用固定输入和共享权重单独核对了训练目标。FP32 损失完全一致，参数梯度最大误差为 `5.59e-9`。离线测试覆盖解析 JVP、断点恢复、EMA、优化器状态和新进程输出的 PNG。与原项目独立对照还需要 `timm`（包含在 `tinyexp[vit]` 中）和 `einops`。

```bash
git clone https://github.com/haidog-yaqub/MeanFlow /tmp/tinyexp-imf-reference
git -C /tmp/tinyexp-imf-reference checkout 787c2400784942d7bd00b6d7736bd8d9252d05fa
uv pip install --target /tmp/tinyexp-imf-reference/deps einops==0.8.2
PYTHONPATH=/tmp/tinyexp-imf-reference:/tmp/tinyexp-imf-reference/deps CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m pytest -q -s tests/examples/test_meanflow_exp.py
```

## 用 CPU 试试内置的几何图形

下面的命令会打印实验说明，其中有在 5 张内置图片上训练、恢复检查点和生成图片的 CPU 命令。

```bash
python -c 'from tinyexp.examples.image_generation.meanflow import meanflow_exp; print(meanflow_exp.__doc__)'
```

这个实验使用宽度 32、深度 2 的模型，学习率 `0.001`，每次用全部 5 张图更新，共 4,000 次。固定 20 份噪声、种子 2026、`t=0.5`、`r=0.25` 和引导强度 1，瞬时速度的均方误差从初始的 `1.64494` 降到最终 EMA 的 `0.46794`。把类别错开后，误差升到 `0.75625`。

| 计算一次，0.01 秒 | 计算五次，0.05 秒 |
| --- | --- |
| ![一步生成的几何图形](../../assets/meanflow-shapes-1.png) | ![五步生成的几何图形](../../assets/meanflow-shapes-5.png) |

两组图使用相同的 EMA 权重、种子 42 和引导强度 4.25。每行展示同一类的四张图，按数据集类别顺序排列。计时使用单线程 CPU，一批生成 20 张图片。
