<a name="tinyexp"></a>

# TinyExp：单文件 PyTorch 实验

[English](README.md) · 简体中文

> **长期目标：成为现代深度学习领域的、可运行的单文件实验百科。**

每个实验的运行命令、配置和训练循环都在同一个 Python 文件里。先跑通，再从命令行查看配置、改一个参数，对比结果。像 MNIST 这样的实验，还能从 CPU 切换到多卡训练，无需改写训练循环。

**快速体验：在 CPU 上用 96 个三维高斯重建小鸭**

![左侧是 24 张训练图中的 4 张。右侧是模型从四个没见过的角度逐渐还原小鸭的过程。](docs/assets/gaussian-splat-training.gif)

**从没见过的角度，模型能画出这只小鸭吗？** 左侧是 24 张训练图中的 4 张。右侧展示训练过程中，模型如何逐渐还原四个新视角。

[在 Colab 旋转相机](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/gaussian_splat.ipynb) · [本地离线运行，安装后约 10 秒](#reconstruct-a-3d-duck-on-your-cpu) · [读中文教程](docs/gaussian_splat.zh-CN.md)

<p align="center">
  <a href="#cpu-quickstart"><img src="docs/assets/preview-mnist.png" width="140" alt="用 CPU 识别手写数字：数字 7 示意图"></a>
  <a href="docs/sampling.zh-CN.md"><img src="docs/assets/preview-diffusion.png" width="140" alt="对比 DDPM、Flow Matching 和 Improved MeanFlow 在 CIFAR-10 上的生成图"></a>
  <a href="docs/tiny_gpt.zh-CN.md"><img src="docs/assets/preview-tiny-gpt.svg" width="140" alt="用 CPU 训练 Tiny GPT，猜出 Alice 的最后一个字母"></a>
  <a href="docs/minimind.zh-CN.md"><img src="docs/assets/preview-minimind.png" width="140" alt="对比 MiniMind 回答，了解如何从示范对话中学习"></a>
  <a href="docs/wan21.md"><img src="docs/assets/preview-wan.png" width="140" alt="用 LoRA 微调 Wan 2.1：训练视频中的三帧"></a>
</p>

[全部实验](#recipes-by-task) · [训练代码](tinyexp/examples/mnist_exp.py) · [硬件与耗时](tinyexp/examples/README.md) · [多卡训练](#从-cpu-到多卡训练)

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="cpu-quickstart"></a><a name="cpu-快速开始"></a><a name="try-mnist-on-cpu"></a><a name="在-cpu-上试跑-mnist"></a><a name="用-mnist-识别手写数字"></a>

## 第一个实验：识别手写数字

**换个人写一个 7，模型还能认出来吗？** 用标好答案的手写数字训练模型，再拿 10,000 张没见过的图片考它。无需 GPU 或克隆仓库。默认需要 8 个逻辑 CPU，[不足 8 个时用单进程运行](docs/getting-started.md#single-process)。

建议使用全新的 Python 环境（已在 Python 3.12 上测试），在可写目录中运行：

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.mnist_exp
```

首次运行会下载 MNIST。模型每看完一遍训练集，终端和 `output/mnist_exp/log.txt` 就会显示一次 `eval_metric`，表示测试图片中认对的百分比。

[默认双进程 CPU 实测](docs/getting-started.md#read-the-results)用时 **1 分 57 秒**，含首次下载。准确率从**训练前的 8.42%** 提升到**训练三轮后的 98.86%**。训练前的准确率是单独测得的，日志中的第一条准确率来自第一轮训练（epoch 0）结束后。下面是它对同一组图片的预测：

<p align="center">
  <a href="docs/getting-started.md#read-the-results"><img src="docs/assets/mnist-before-after.png" width="440" alt="训练前，模型把五个数字都猜成了 0。训练后，它认出了 7、2、1、0、4。"></a>
</p>

## 改一个参数

先查看完整配置，这条命令不会启动训练：

```bash
python -m tinyexp.examples.mnist_exp mode=help
```

**只看图片，不根据错误调整自己，模型还能进步吗？** 把学习率设为零，模型就不会更新权重。换个 `exp_name`，两次结果会保存在不同目录。

```bash
python -m tinyexp.examples.mnist_exp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

对比 `output/mnist_frozen/log.txt` 和 `output/mnist_exp/log.txt` 中最后三条 `eval_metric`。学习率为零时，准确率应该停留在训练前的水平。[对比单进程下正常学习率和零学习率的实测结果](docs/getting-started.md#read-the-results)。

准确率是怎么算的？[MNIST 的 `_evaluate` 方法](tinyexp/examples/mnist_exp.py)选取得分最高的数字，再统计它和正确答案相同的次数：

```python
predictions = preds.argmax(dim=-1)
accurate += (predictions == labels).sum()
```

<a name="option-b-run-the-bundled-example-from-source-for-development"></a>[从源码安装](docs/getting-started.md#from-source) · [读训练循环 `_train`](tinyexp/examples/mnist_exp.py) · [用两张 GPU 训练](#从-cpu-到多卡训练)

<a name="three-experiments-to-explore"></a>

## 三个值得动手试的实验

<a name="reconstruct-a-3d-duck-on-your-cpu"></a><a name="在-cpu-上重建一只-3d-小鸭"></a><a name="重建一只-3d-小鸭"></a>

**三维重建：多训练 600 步，能还原多少细节？** 安装后可用内置图片离线运行。已安装 `tinyexp[pytorch]>=0.2.3` 可跳过第一行。

```bash
python -m pip install "tinyexp[pytorch]>=0.2.3"
python -m tinyexp.examples.gaussian_splat_exp
```

打开 `output/gaussian_splat_exp/comparison.png`。和最接近的训练图（中排）相比，重建图（下排）是不是更像目标图（上排）？[对比 120 步和 720 步](docs/gaussian_splat.zh-CN.md#多训练-600-步有什么变化) · [Notebook](notebooks/gaussian_splat.ipynb) · [读代码](tinyexp/examples/gaussian_splat_exp.py)

**图像生成：采样 1,000 步和 32 步，效果有什么不同？** DDPM 和 Flow Matching 是两种不同的方法。两个模型使用相同网络和训练预算，在一张 RTX 4080 上各训练了约 41 分钟。

<p align="center">
  <img src="docs/assets/cifar10-cars.png" width="520" alt="上排为 DDPM 采样 1,000 步的汽车，下排为 Flow Matching 采样 32 步的汽车。">
</p>

[在 Colab 直接生成 CIFAR-10 图片](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb) · [预训练权重](https://huggingface.co/zengarden/tinyexp-cifar10) · [三种方法对比](docs/sampling.zh-CN.md) · [用几何图练习训练](notebooks/flow_matching.ipynb)

**语言模型：学会只回答一个数字，就学会加法了吗？** 看过 512 道示范题后，MiniMind 在 128 道测试题上都只输出整数，却只算对了 20 道。可以在 Colab 用 CPU 改奖励，也可以直接看下面的 GPU 对照结果。

<p align="center">
  <a href="docs/minimind_arithmetic.zh-CN.md#arithmetic-benchmark"><img src="docs/assets/minimind-arithmetic.png" width="520" alt="算术 SFT 后接 PPO 或 GRPO 均答对 33 道，主要集中在不进位题。左列为不进位，右列为进位。"></a>
</p>

[在 Colab 改奖励做实验](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/minimind_arithmetic.ipynb) · [用 CPU 对比回答](docs/minimind.zh-CN.md) · [对比四种方法](docs/minimind_arithmetic.zh-CN.md#arithmetic-benchmark) · [运行 SFT](docs/getting-started.md#fine-tune-minimind-on-one-gpu)

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="运行示例"></a><a name="recipes-by-task"></a><a name="which-recipe-should-i-try"></a><a name="从哪个示例开始"></a>

## 按任务查找示例

**下一步学什么？** 跑完 MNIST，可在 CPU 上[用 ResNet 分类几何图形](docs/getting-started.md#try-resnet-50-without-imagenet)。想学图像生成，依次看 [DDPM](docs/ddpm.md) → [Flow Matching](docs/flow_matching.md) → [MeanFlow](docs/meanflow.md)。想学语言模型，先[教 Tiny GPT 续写句子](docs/tiny_gpt.zh-CN.md)，再看 [MiniMind 怎样学习遵循指令和人类偏好](docs/minimind.zh-CN.md)。

[查看完整实验图集](docs/assets/task-gallery.svg)

| 任务 | 怎么选 | 硬件 |
| :--- | :--- | :--- |
| <a name="image-classification"></a>图像分类 | 从 [MNIST 手写数字](#try-mnist-on-cpu)或[用 ResNet-50 分类几何图形](docs/getting-started.md#try-resnet-50-without-imagenet)开始。完整 ImageNet 实验中，[DeiT-S 的 Top-1 准确率为 79.84%](docs/vit_tp.md#cross-check-record)，用 8 张 H200 以 DDP 从零训练了 17 小时 56 分钟。 | 数字和几何图形用 CPU；ImageNet 用 GPU |
| <a name="self-supervised-learning"></a>自监督学习 | 用无标签图像[预训练 DINOv1](docs/dinov1.md)，再用有标签样本评估冻结后的特征。 | 几何图形用 CPU；ImageNet 用 CUDA GPU |
| 图文检索 | [从零训练小型 CLIP](docs/clip.zh-CN.md)。见过蓝色圆形和红色三角形，模型能找到蓝色三角形吗？ | CPU 或单张 CUDA GPU，离线运行 |
| 语义分割 | [对比有无跳跃连接的 U-Net](docs/unet_seg.zh-CN.md)，看看它能否分清只有 3 像素宽的细条边界。 | CPU 离线生成图形，或单张 CUDA GPU 训练 Facades |
| <a name="image-generation"></a>图像生成 | [对比 CIFAR-10 上的 DDPM 和 Flow Matching](docs/flow_matching.md#cifar-10-results)：相同 U-Net 和训练预算，采样分别为 1,000 步去噪和 32 步欧拉积分。想试一步或五步采样，选 [Improved MeanFlow](docs/meanflow.md)。 | 几何图形用 CPU；CIFAR-10 用一张 CUDA GPU（实测 RTX 4080） |
| <a name="image-editing"></a>图像编辑 | 用 [pix2pix](docs/pix2pix.md#reproduce-the-published-generator-output) 把建筑立面标签图变成照片，或用 [InstructPix2Pix LoRA](docs/instruct_pix2pix.md) 按文字指令编辑照片。 | pix2pix 演示用 CPU；LoRA 用一张 CUDA GPU |
| <a name="language-model-pretraining"></a>语言模型预训练 | 用《爱丽丝梦游仙境》[从零训练 Tiny GPT](docs/tiny_gpt.zh-CN.md)。把前文从 8 个字符扩展到 64 个，能更准确地预测下一个字符吗？ | 从源码安装后可用 CPU 离线运行，实测约 35 秒 |
| <a name="language-model-fine-tuning-and-alignment"></a>语言模型微调与对齐 | [试试加法奖励](docs/minimind_arithmetic.zh-CN.md)或按示范对话、偏好排序和奖励选择 [MiniMind-3（64M）示例](docs/minimind.zh-CN.md)。 | 交互实验用 CPU；完整训练用一张支持 BF16 的 CUDA GPU |
| <a name="video-generation"></a>视频生成 | [对比 Wan 2.1 原模型与 LoRA 微调 30 步、300 步的视频](docs/wan21.md)。这次实验中圆盘变小了，但没有像训练视频那样向右移动。 | 一张支持 BF16 的 CUDA GPU（实测 RTX 4080） |
| <a name="3d-reconstruction"></a>3D 重建 | 用[三维高斯](docs/gaussian_splat.md#higher-quality-on-one-gpu)渲染新视角，或从多视角图像拟合[彩色三角网格](docs/mesh_fit.md)。 | 小示例用 CPU；高分辨率高斯用一张 GPU。只有网格拟合需要 PyTorch3D。 |

[全部示例与硬件要求](tinyexp/examples/README.md) · [在 CPU 上用分布式蒙特卡洛法估算 π](tinyexp/examples/pi_exp.py)

## 从 CPU 到多卡训练

[第一课的 MNIST 命令](#cpu-quickstart)默认通过 Ray 启动两个训练进程，每个申请 4 个逻辑 CPU。如果有两张 CUDA GPU，下面两种方式**任选其一**。两条命令使用不同的 `exp_name`，以免覆盖 CPU 实验的检查点。

**Ray**：保留两个训练进程，为每个进程申请一张 GPU，选择分布式数据并行训练（DDP）：

```bash
python -m tinyexp.examples.mnist_exp accelerator_cfg.accelerator=ddp ray_cfg.ray_num_gpus_per_worker=1 exp_name=mnist_ray_ddp
```

**torchrun**：由 PyTorch 启动两个进程。设置 `launcher=mp`，让每个进程直接训练，不再启动 Ray：

```bash
torchrun --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp accelerator_cfg.accelerator=ddp exp_name=mnist_torchrun_ddp
```

<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[评估最佳检查点](docs/getting-started.md#run-and-inspect-an-experiment) · [启动多节点训练](docs/running-modes.md#static-ray-cluster)

<a name="documentation"></a>

## 文档

以下链接指向英文文档。

- <a name="why-tinyexp"></a>**了解 TinyExp** · [项目概览](docs/index.md)、<a name="design-philosophy"></a>[设计理念](docs/philosophy.md)和<a name="how-it-works"></a>[实验如何运行](docs/getting-started.md#how-it-works)。
- <a name="choose-how-workers-are-created"></a>**运行实验** · [启动方式与环境要求](docs/running-modes.md#mode-matrix)、[Redis 与实验追踪](docs/running-modes.md#optional-services)和[多节点任务中的 Redis 启停](docs/running-modes.md#redis-helper-lifecycle-in-multi-node-jobs)。
- **编写自己的实验** · [示例目录与运行说明](tinyexp/examples/README.md)、[API 参考](docs/modules.md)和<a name="codex-skill"></a>[TinyExp 智能体技能](SKILL.md)（[配置方法](docs/coding-agents.md#use-the-tinyexp-agent-skill)）。
- <a name="development"></a>**参与 TinyExp 开发** · [环境配置、检查和测试](CONTRIBUTING.md#get-started)以及[构建文档、打包和发布](CONTRIBUTING.md#build-and-release)。

[文档站点](https://hkust-sail.github.io/tinyexp/) ·
<a name="contributing"></a>[参与贡献，欢迎提交 issue 和 PR](CONTRIBUTING.md) · <a name="license"></a>[MIT 许可证](LICENSE)

[![main 分支构建状态](https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml/badge.svg?branch=main)](https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml)
[![main 分支覆盖率](https://codecov.io/gh/HKUST-SAIL/tinyexp/branch/main/graph/badge.svg)](https://codecov.io/gh/HKUST-SAIL/tinyexp)
