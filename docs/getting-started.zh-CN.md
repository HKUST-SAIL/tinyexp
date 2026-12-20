# 快速入门

想先离线跑一次？试试[用 CPU 重建三维小鸭](experiments/3d-vision/gaussian_splat.zh-CN.md#run-offline-on-cpu)。本教程用[同一个 Python 文件](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/mnist_exp.py)训练两次手写数字分类器，比较正常训练和学习率为零时的预测。首次运行会下载 MNIST，两次训练合计需要几分钟。

<a id="install-and-run-mnist"></a>

## 安装 TinyExp，准备识别手写数字

MNIST 是一套手写数字图片，每张图都标出了正确答案，范围是 0 到 9。准备一个独立的 Python 环境（实测使用 3.12），在有写入权限的目录中打开终端。下面两种安装方式**选一种**即可。已经安装过 TinyExp 的读者可以[直接开始训练](#single-process)。

<a id="from-pypi"></a>

### 从 PyPI 安装

TinyExp 0.3.0 包含 MNIST 和[六个离线 CPU 实验](index.zh-CN.md#cpu)。在 Linux 或 Windows 上，第一条命令安装 CPU 版 PyTorch。使用 macOS 或已安装兼容的 PyTorch 和 TorchVision 时，跳过第一条命令。要运行 DQN，把第二条命令中的 `pytorch` 换成 `rl`。

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install "tinyexp[pytorch]==0.3.0"
```

<a id="from-source"></a>

### 从源码安装

想修改算法时，用 Git 下载与教程对应的正式版源码。参与开发时可将 `v0.3.0` 换成 `dev`。已有源码时，在仓库根目录运行最后一条即可。要运行 DQN，请使用 `.[rl]`。

```bash
git clone --depth 1 --branch v0.3.0 https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python -m pip install -e ".[pytorch]"
```

`--depth 1` 只下载指定版本的快照。需要完整克隆时可省略它，也可以稍后运行 `git fetch --unshallow` 补全历史。

**使用 `dev` 时**，Linux 或 Windows 用户可以先按[上文](#from-pypi)安装 CPU 版 PyTorch，再运行 `python -m pip install -e ".[rl]"`。六个 CPU 实验都能跑，且无需安装 Ray、Redis、W&B 和 Trackio。不跑 DQN 时用 `.[pytorch]` 即可。0.3.0 仍默认安装这些组件（Trackio 需要 Python 3.10 及以上）。

**想验证自己的想法？** 可编辑安装会直接使用仓库里的 Python 文件。先按默认配置跑一次，再改一行代码，在训练命令后加上新的 `exp_name`，就能分开保存两次结果。继续教程里的其他实验前，先恢复这一行。

你可以[按兴趣选一个](index.zh-CN.md#browse-by-topic)，也可以继续下面的手写数字实验。需要特定版本的 CUDA、ROCm 或厂商提供的 PyTorch 时，请看[环境要求](running-modes.zh-CN.md#common-requirements)。

<a id="single-process"></a>

## 先用一个 CPU 进程训练

第一条命令会在首次运行时下载 MNIST，然后把训练集完整学三遍。`launcher=mp` 让实验直接在当前 Python 进程里运行。

第二条命令用相同的随机种子和启动方式重新开始，把学习率设为 `0.0`。`exp_name=mnist_frozen` 让这次结果保存在另一个目录，方便[比较两次训练](#read-the-results)。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

<a id="two-ray-workers"></a>

## 可选，用两个进程一起训练

使用 `dev` 时，请先在仓库根目录运行 `python -m pip install -e ".[pytorch,ray]"`。单进程 MNIST 和 `torchrun` 都不需要 Ray。

如果机器有 8 个逻辑 CPU，可以去掉 `launcher=mp`，让默认的 Ray 启动两个工作进程。想保留前面的单进程结果，请换一个工作目录再运行。

```bash
python -m tinyexp.examples.mnist_exp
python -m tinyexp.examples.mnist_exp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

<a id="read-the-results"></a>

## 看懂预测图和训练日志

![模型训练三轮后对十张测试图片的预测和正确答案](assets/mnist-predictions.png)

打开 `output/mnist_exp/predictions.png`。**Pred** 是模型猜的数字，猜对显示绿色，猜错显示红色。**True** 是数据集给出的正确答案。

预览图最多展示编号为 0 的进程拿到的第一批测试图片中的 10 张。两个进程会分摊测试集，所以默认运行的预览从第 0 张开始，每隔一张取一张。最终准确率统计了两个进程的全部结果。

在终端或 `output/mnist_exp/log.txt` 中找这四个字段。

| 字段 | 怎么读 |
| --- | --- |
| `epoch` | 完整看一遍训练集算一轮。三轮依次记为 0、1、2。 |
| `loss` | 当前这一批图片的训练损失。越低越好，不同批次之间会有波动。 |
| `lr` | 学习率，控制每次调整模型参数的幅度。 |
| `eval_metric` | 模型在全部 10,000 张测试图片上答对的比例。越高越好。 |

比较 `output/mnist_exp/log.txt` 和 `output/mnist_frozen/log.txt` 中最后三条 `eval_metric` 记录。复用实验名时，日志会追加，图片和保存训练状态的文件（检查点）会被替换。`last.ckpt` 保存最近一次的状态，`best.ckpt` 保存评估成绩最好时的状态。换一个 `exp_name` 就能保留原来的文件。

日志里第一个准确率出现在**第一轮结束后**。下表的「训练前」是单独测的。模型即使还没学过，也能碰巧猜对一些数字。

| 运行方式 | 训练前 | 第 1 轮（0） | 第 2 轮（1） | 第 3 轮（2） | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认，两个 Ray 进程 | 8.42% | 98.44% | 98.86% | 98.86% | 1 分 57 秒 |
| 单进程 | 8.42% | 98.11% | 98.72% | 98.83% | 3 分 58 秒 |
| 单进程，学习率为零 | 8.42% | 8.42% | 8.42% | 8.42% | 3 分 37 秒 |

![学习率为零时，同样十张图片中的大多数都被猜成了 0](assets/mnist-frozen.png)

对照最后两行就能看到学习率的影响。模型看了三遍图片，学习率为零的那次准确率仍是 8.42%。两次单进程实验各用两个 CPU 核心，计时都扣除了 14.5 秒的数据准备时间。

实测使用 Intel Xeon Silver 4314、Python 3.12.10、PyTorch 2.11.0，随机种子为 42，每个进程每批 32 张图。默认运行使用 Ray 2.58.0，每个进程分配 4 个逻辑 CPU。计时从启动 Ray 到关闭，包含首次下载、训练、评估和导出，不含安装。重新加载最终检查点后，10,000 张测试图上的准确率仍为 98.86%。默认运行的总批量和初始学习率也变了，不能单凭耗时判断增加进程能加速多少。

<a id="run-and-inspect-an-experiment"></a>

## 查看配置、修改批量和加载模型

![终端中对比修改每批图片数量前后的 MNIST 配置](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tinyexp-demo-short.webp)

TinyExp 用 Hydra 的 `key=value` 写法修改配置。比如想让模型每次读 16 张图片，训练时选下面第二条命令。两条都用一个 CPU 进程。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp dataloader_cfg.train_batch_size_per_device=16
```

想先确认设置是否生效？加上 `mode=help`，程序会打印最终配置并退出，无需启动工作进程。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=help
python -m tinyexp.examples.mnist_exp launcher=mp mode=help dataloader_cfg.train_batch_size_per_device=16
```

训练结束后，用 `mode=eval` 重新评估保存的最佳模型。`resume_from` 指定要读取的文件。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=eval resume_from=./output/mnist_exp/best.ckpt
```

各实验支持的模式不同。MNIST 和 ResNet 支持训练 `train` 和评估 `eval`，用随机采样估算圆周率的实验使用 `run`，DeiT-S 还提供性能测试 `bench`。想自己分配 CPU 数量，可以查看[本机 Ray 工作进程](running-modes.zh-CN.md#local-ray-workers)。

<a id="fine-tune-minimind-on-one-gpu"></a>

## 用一张显卡教语言模型回答问题

[MiniMind](https://github.com/jingyaogong/minimind) 是 Jingyao Gong 和其他贡献者开发的小型语言模型。这个实验从学过续写的基础模型出发，用四段示范对话教它回答问题。这种学习方式叫**监督微调（SFT）**。也可以[自己从零训练基础模型](experiments/language-models/minimind_pretrain.zh-CN.md)。

准备一张支持 BF16 的 CUDA 显卡和 CUDA 版 PyTorch，按 [MiniMind 教程](experiments/language-models/minimind.zh-CN.md#compare-replies-on-cpu)创建独立的 Python 3.12 环境。本地实验使用 Transformers 4.57.6，请与 Wan 和 Colab 的环境分开。只有 CPU 时可以先试试[加法实验](experiments/language-models/minimind_arithmetic.zh-CN.md)。

```bash
python -m pip install "datasets==3.6.0"
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_sft_exp launcher=mp
```

首次运行会从 Hugging Face 下载 MiniMind-3 Dense 的预训练权重（约 6,400 万个参数）。分词器和四段对话已随包提供。每步的损失记录在 `./output/minimind_sft_exp/log.txt`，同目录的 `last.ckpt` 保存微调后的模型。

想用自己的对话，可以参照 `tinyexp/examples/assets/minimind/sft_smoke.jsonl` 准备每行一条记录的 JSONL 文件，把 `dataloader_cfg.data_path` 设为文件路径。接下来可以[比较给回答打分的几种方法](experiments/language-models/minimind.zh-CN.md#choose-a-training-signal)，也可以[让 MiniMind 调用乘法工具](experiments/language-models/minimind.zh-CN.md#train-with-a-tool)。

<a id="try-resnet-50-without-imagenet"></a>

## 用内置图形训练图像分类模型 ResNet-50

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
