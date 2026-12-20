# 快速入门

先用安装包自带的照片重建一只小鸭。已经跑过了？可以[改变训练步数](experiments/3d-vision/gaussian_splat.zh-CN.md#compare-120-and-720-steps)，或[用手写数字实验看看学习率的作用](#single-process)。

<a id="install-and-run-mnist"></a>

<a id="from-pypi"></a>

## 从 PyPI 安装

激活 Python 环境（实测使用 3.12），在可写目录中打开终端。可以沿用已有的 PyTorch 和 TorchVision（CPU 或 GPU 版）。Linux 或 Windows 全新环境可[先装 CPU 版](#cpu-only-pytorch)，避免下载 GPU 依赖。

使用 Python 3.15 或安装 Ray 失败？请[换用这条安装命令](#without-ray)。只装了 `torch`？请[先补装匹配的 TorchVision](#pytorch-versions)。

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

打开 `output/gaussian_splat_exp/comparison.png`，看第二列的鸭嘴。对照上排的目标图，中排的训练照片和下排的重建图，[哪一个位置更准](experiments/3d-vision/gaussian_splat.zh-CN.md#run-offline-on-cpu)？

这套环境能跑 MNIST 和五个[离线实验](index.zh-CN.md#one-minute-cpu-lab)。要跑包括 DQN 在内的全部六个实验，把安装命令中的 `pytorch` 换成 `rl`。

[安装问题](#installation-options) · [升级 TinyExp](#upgrade-tinyexp) · [修改源码](#from-source) · [选择依赖](#all-extras)

<a id="single-process"></a>

## 学习率为零，模型还能学会认数字吗？

用[这份 Python 文件](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/mnist_exp.py)训练手写数字分类器。第一次运行会下载 MNIST，然后把训练集完整学三遍。`launcher=mp` 让训练在一个 CPU 进程中运行。两次训练合计需要几分钟。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
```

打开 `output/mnist_exp/predictions.png`。**Pred** 是模型猜的数字，猜对显示绿色，猜错显示红色。**True** 是数据集给出的正确答案。

![模型训练三轮后对十张测试图片的预测和正确答案](assets/mnist-predictions.png)

用相同的随机种子重新开始，把学习率设为零。换一个 `exp_name`，就能保留第一次的结果。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

<a id="read-the-results"></a>

## 看懂预测图和训练日志

打开 `output/mnist_frozen/predictions.png`。这次模型的权重没有更新，同样十张图，大多数都被猜成了 0。

![学习率为零时，模型对同样十张图片的预测](assets/mnist-frozen.png)

对比 `output/mnist_exp/log.txt` 和 `output/mnist_frozen/log.txt` 中最后三条 `eval_metric`，它们是模型在全部 10,000 张测试图上的准确率。日志里的第一条准确率出现在**第一轮结束后**，下表的「训练前」是单独测的。

| 学习率 | 训练前 | 第 1 轮（0） | 第 2 轮（1） | 第 3 轮（2） | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认值 | 8.42% | 98.11% | 98.72% | 98.83% | 3 分 58 秒 |
| 零 | 8.42% | 8.42% | 8.42% | 8.42% | 3 分 37 秒 |

两次都用种子 42，每批 32 张图，使用 Intel Xeon Silver 4314 的两个核心、Python 3.12.10 和 PyTorch 2.11.0，计时扣除了 14.5 秒的数据准备时间。学习率为零时，模型一开始也能猜对一些数字，但看了三遍训练集，准确率仍停在 8.42%。

<a id="run-and-inspect-an-experiment"></a>

## 查看配置、修改批量和加载模型

想在训练前确认配置是否生效？加上 `mode=help`，程序会打印最终配置并退出。对比下面两条命令输出的每批图片数量。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=help
python -m tinyexp.examples.mnist_exp launcher=mp mode=help dataloader_cfg.train_batch_size_per_device=16
```

![终端中对比修改每批图片数量前后的 MNIST 配置](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tinyexp-demo-short.webp)

想每批用 16 张图片训练，去掉 `mode=help` 并换一个实验名。复用实验名时，日志会追加，图片和保存训练状态的文件（检查点）会被替换。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp dataloader_cfg.train_batch_size_per_device=16 exp_name=mnist_batch16
```

日志里的 `epoch` 表示轮次，`loss` 是当前这批图片的训练损失，`lr` 是学习率。`last.ckpt` 保存最近一次的训练状态。要重新评估**第一次训练**中表现最好的模型，加载它的 `best.ckpt`：

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=eval resume_from=./output/mnist_exp/best.ckpt
```

[读训练循环](#how-it-works) · [换一个 CPU 实验](index.zh-CN.md#one-minute-cpu-lab) · [用两个进程训练](#two-ray-workers)

<a id="installation-options"></a>

## 其他安装方式与常见问题

<a id="cpu-only-pytorch"></a>

### 可选：安装 CPU 版 PyTorch

**仅适用于全新的 Linux 或 Windows 环境**，在安装 TinyExp **之前**执行一次。使用 macOS 或已有 PyTorch（包括 GPU 版）时，请跳过这一步。

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

装好后回到[小鸭实验](#from-pypi)或原来的教程，继续执行安装和训练命令。使用 Python 3.15 时，改用下面的[替代安装命令](#without-ray)。

<a id="without-ray"></a>

### Python 3.15 或找不到 Ray 安装包

TinyExp 0.3.0 依赖 Ray，但 PyPI 上的 Ray 2.61.0 没有 CPython 3.15 对应的安装包，因此可能提示 `No matching distribution found for ray`。只跑 CPU 实验时，用下面的固定提交**替代** 0.3.0，无需安装 Ray。已在配好 PyTorch 和 TorchVision 的 Linux x86-64、Python 3.15.2 环境中验证。要跑 DQN，把 `pytorch` 换成 `rl`。

```bash
python -m pip install "tinyexp[pytorch] @ https://codeload.github.com/HKUST-SAIL/tinyexp/zip/8a865d00af23bcb09c4b671643b4f1dd80673f16"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

继续其他 CPU 教程时，跳过从 PyPI 安装的那一行，直接运行实验命令。这个固定提交仍会安装 Accelerate。MNIST 请用[单进程模式](#single-process)。需要 Ray 时，建议另建兼容的环境，例如 Python 3.12。

<a id="upgrade-tinyexp"></a>

### 升级 TinyExp

在全新环境中，pip 会选择最新的兼容正式版。已有 TinyExp 时，pip 通常会保留已安装的版本。要升级从 PyPI 安装的 TinyExp，请运行：

```bash
python -m pip install -U "tinyexp[pytorch]"
```

要跑 DQN，把 `pytorch` 换成 `rl`。如果旧版运行小鸭时提示 `No module named 'tinyexp.examples.vision_3d'`，升级后重试即可。从 0.2.3 升级时，其他实验的路径变化见[模块迁移表](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.0/CHANGELOG.md#breaking-changes)。

<a id="pytorch-versions"></a>

### 匹配 PyTorch 和 TorchVision

如果只装了 `torch`，先按 PyTorch 版本和计算后端[选择配套的 TorchVision](https://pytorch.org/get-started/previous-versions/)，再安装 TinyExp。需要特定版本的 CUDA、ROCm 或厂商提供的 PyTorch 时，请看[环境要求](running-modes.zh-CN.md#common-requirements)。

**在 CPU 上遇到 `cannot import name 'DTensor'`？** 安装 [`dev` 源码](#from-source)，CPU 实验会跳过张量并行后端。我们在 Python 3.12、PyTorch 2.3.1 CPU、TorchVision 0.18.1 CPU 和 NumPy 1.26.4 的环境里跑通了全部六个实验。

<a id="from-source"></a>

### 从源码安装

想修改算法时，选择与已安装版本对应的 Git 标签（例如 `v0.3.0`）。参与开发或[当前 Python 没有匹配的 Ray 安装包](#without-ray)时，改用 `dev`。已有源码时，在仓库根目录运行最后一条即可。要运行 DQN，请使用 `.[rl]`。

```bash
git clone --depth 1 --branch v0.3.0 https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python -m pip install -e ".[pytorch]"
```

可编辑安装会直接使用仓库里的 Python 文件。先按默认配置跑一次，再[改一行代码重建小鸭](experiments/3d-vision/gaussian_splat.zh-CN.md#try-your-own-idea)，在训练命令后加上新的 `exp_name`，就能分开保存两次结果。继续教程里的其他实验前，先恢复这一行。

<a id="all-extras"></a>

### 按需选择：核心框架、PyTorch 入门或完整安装

在 `dev` 中用 `.[pytorch]` 可跑五个 CPU 实验，用 `.[rl]` 可跑全部六个，都无需安装 Accelerate、Ray、Redis、W&B 和 Trackio。[没有匹配的 Ray 安装包](#without-ray)时，选这两种之一。PyPI 0.3.0 和 `dev` 的 `all` 都依赖 Ray。

| 用途 | PyPI | `dev` 仓库根目录 |
| --- | --- | --- |
| 核心框架，不含 PyTorch | `pip install tinyexp` | `pip install -e .` |
| 推荐入门 | `pip install "tinyexp[pytorch]"` | `pip install -e ".[pytorch]"` |
| 全部运行时依赖组 | 0.3.0 适用：`pip install "tinyexp[pytorch,rl,vit,video,swanlab]"` | `pip install -e ".[all]"` |

**等支持 `all` 的版本发布后**，才能直接用 `pip install "tinyexp[all]"`。使用 0.3.0 时，pip 可能只提示缺少 `all` 就结束安装，并未装全可选依赖。[免 Ray 安装方式](#without-ray)使用的固定提交也不提供 `all`。

`all` 包含视频模型依赖，不含开发和文档工具。Trackio 需要 Python 3.10 及以上，Python 3.9 会跳过它。只需要某项功能时，可[按需选择组件](running-modes.zh-CN.md#common-requirements)。

特殊要求请看实验文件开头的运行说明。例如，网格拟合需要另装匹配的 PyTorch3D；如果 MiniMind 指定的 Transformers 版本与当前环境不同，建议单独建环境。GPU 驱动、Redis 服务端也需要另行安装。

## 进阶实验

<a id="two-ray-workers"></a>

### 用两个 Ray 进程训练 MNIST

使用 `dev` 时，请先在仓库根目录运行 `python -m pip install -e ".[pytorch,ray]"`。单进程 MNIST 和 `torchrun` 都不需要 Ray。

如果机器有 8 个逻辑 CPU，可以去掉 `launcher=mp`，让默认的 Ray 启动两个工作进程。想保留前面的单进程结果，请换一个工作目录再运行。

```bash
python -m tinyexp.examples.mnist_exp
python -m tinyexp.examples.mnist_exp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

预览图取自第 0 个进程，从测试集第 0 张开始，每隔一张取一张。准确率统计两个进程的全部结果。第一条命令实测三轮准确率分别为 98.44%、98.86% 和 98.86%。重新加载最终检查点后仍为 98.86%。

在[同一台机器](#read-the-results)上使用 Ray 2.58.0，每个进程分配 4 个逻辑 CPU，每批 32 张图。实测 1 分 57 秒，包含启动、首次下载、训练、评估、导出和关闭。总批量和初始学习率也变了，不能单凭耗时判断增加进程能加速多少。[配置本机工作进程](running-modes.zh-CN.md#local-ray-workers)。

<a id="fine-tune-minimind-on-one-gpu"></a>

### 用一张显卡教语言模型回答问题

[MiniMind](https://github.com/jingyaogong/minimind) 是 Jingyao Gong 和其他贡献者开发的小型语言模型。这个实验从学过续写的基础模型出发，用四段示范对话教它回答问题。这种学习方式叫**监督微调（SFT）**。也可以[自己从零训练基础模型](experiments/language-models/minimind_pretrain.zh-CN.md)。

准备一张支持 BF16 的 CUDA 显卡和 CUDA 版 PyTorch，按 [MiniMind 教程](experiments/language-models/minimind.zh-CN.md#compare-replies-on-cpu)创建独立的 Python 3.12 环境。本地实验使用 Transformers 4.57.6，请与 Wan 和 Colab 的环境分开。只有 CPU 时可以先试试[加法实验](experiments/language-models/minimind_arithmetic.zh-CN.md)。

```bash
python -m pip install "datasets==3.6.0"
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_sft_exp launcher=mp
```

首次运行会从 Hugging Face 下载 MiniMind-3 Dense 的预训练权重（约 6,400 万个参数）。分词器和四段对话已随包提供。每步的损失记录在 `./output/minimind_sft_exp/log.txt`，同目录的 `last.ckpt` 保存微调后的模型。

想用自己的对话，可以参照 `tinyexp/examples/assets/minimind/sft_smoke.jsonl` 准备每行一条记录的 JSONL 文件，把 `dataloader_cfg.data_path` 设为文件路径。接下来可以[比较给回答打分的几种方法](experiments/language-models/minimind.zh-CN.md#choose-a-training-signal)，也可以[让 MiniMind 调用乘法工具](experiments/language-models/minimind.zh-CN.md#train-with-a-tool)。

<a id="try-resnet-50-without-imagenet"></a>

### 用内置图形训练图像分类模型 ResNet-50

在[源码仓库](#from-source)根目录运行下面的命令。CPU 会用 5 张几何图形训练一轮，另外 5 张用于验证。整个过程无需下载 ImageNet 数据集或启动 Redis 服务。

```bash
OMP_NUM_THREADS=1 python -m tinyexp.examples.image_understanding.resnet_exp launcher=mp \
  accelerator_cfg.accelerator=cpu redis_cfg.redis_cache_enabled=false \
  dataloader_cfg.demo_data=true max_train_epochs=1 \
  dataloader_cfg.train_batch_size_per_device=5 dataloader_cfg.val_batch_size_per_device=5 \
  dataloader_cfg.train_data_worker_per_gpu=0 dataloader_cfg.val_data_worker_per_gpu=0
```

打开 `./output/resnet_exp/log.txt` 查看验证分数。同一目录中还有 `last.ckpt` 和 `best.ckpt`。

<a id="how-it-works"></a>

## 一个实验是怎样写成的？

打开 [MNIST 实验文件](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/mnist_exp.py)，可以按下面的顺序阅读。

1. 找到继承 `TinyExp` 的实验类。
2. 查看类里面的数据类，了解模型、数据、优化器和学习率调度器各有哪些设置。
3. 从 `run()` 开始，跟着训练和评估函数看一批图片如何变成损失和准确率。
4. 用 `python -m` 运行这个模块，在命令末尾改一个设置，比较结果。

CPU、分布式数据并行（DDP）和 Hugging Face Accelerate 都提供 `AcceleratorProtocol` 接口。训练代码可以用同一套方法准备模型、汇总结果、同步进程和释放资源。具体方法见[模块与接口](modules.zh-CN.md)，训练循环为什么留在实验文件里，可以看[设计理念](philosophy.zh-CN.md)。
