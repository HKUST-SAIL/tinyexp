<a name="tinyexp"></a>

# TinyExp — 麻雀虽小，五脏俱全

[English](README.md) · 简体中文

每个 PyTorch 实验都把运行命令、配置和训练循环放在一个文件里。例如，你可以先[用十张内置图片在 CPU 上跑通 ResNet-50](docs/getting-started.md#try-resnet-50-without-imagenet)，再用[同一个文件](tinyexp/examples/resnet_exp.py)在多张 GPU 上训练 ImageNet 分类模型。

[CPU 快速开始](#cpu-quickstart) · [对比 DDPM 与 Flow Matching](docs/flow_matching.md#cifar-10-results) · [微调 64M 语言模型](docs/minimind.md#train-and-merge-a-lora-adapter) · [启动多节点训练](docs/running-modes.md#static-ray-cluster)

![TinyExp 实验图集：手写数字分类、DINOv1 裁剪、DDPM 和 Flow Matching 生成的图像、照片编辑、MiniMind 对话、Wan 视频帧、三维高斯和重建网格。](docs/assets/task-gallery.svg)

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="cpu-quickstart"></a>

## CPU 快速开始

在当前 Python 环境中从<a name="option-b-run-the-bundled-example-from-source-for-development"></a>[源码](docs/getting-started.md#from-source)安装一次，下面两个实验任选一个。如果已经检出了这份代码，只需在仓库根目录执行最后一行。

```bash
git clone --branch dev https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python -m pip install -e ".[pytorch]"
```

如果只想试跑 MNIST，也可以[从 PyPI 安装](docs/getting-started.md#from-pypi)。0.2.2 安装包不含小鸭示例。

<a name="reconstruct-a-3d-duck-on-your-cpu"></a><a name="在-cpu-上重建一只-3d-小鸭"></a>

### 重建一只 3D 小鸭

用 24 张图像拟合 96 个三维高斯，再从训练时没见过的四个角度看这只小鸭。图像和相机位姿都已内置，不需要预训练权重。

```bash
python -m tinyexp.examples.gaussian_splat_exp
```

打开 `output/gaussian_splat_exp/comparison.png` 看自己的结果；同目录下的 `scene.ply` 可以用 3D 高斯查看器打开。[看 CPU 重建效果](docs/assets/gaussian-splat-duck-cpu-views.png) · [读训练代码](tinyexp/examples/gaussian_splat_exp.py) · [换个角度渲染](docs/gaussian_splat.md#your-own-cameras-or-images)

<a name="try-mnist-on-cpu"></a><a name="在-cpu-上试跑-mnist"></a>

### 用 MNIST 识别手写数字

从[一个文件](tinyexp/examples/mnist_exp.py)读懂训练、评估和保存检查点的过程。这个示例使用单个 CPU 进程，首次运行会下载 MNIST。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
```

训练三轮后，`output/mnist_exp/log.txt` 里有测试准确率，同目录的 `best.ckpt` 保存了表现最好的模型。<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[修改配置或评估检查点](docs/getting-started.md#run-and-inspect-an-experiment)。

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="运行示例"></a><a name="recipes-by-task"></a><a name="which-recipe-should-i-try"></a><a name="从哪个示例开始"></a>

## 按任务查找示例

| 任务 | 怎么选 | 硬件 |
| :--- | :--- | :--- |
| <a name="image-classification"></a>图像分类 | 从 [MNIST 手写数字](#try-mnist-on-cpu)或[用 ResNet-50 分类几何图形](docs/getting-started.md#try-resnet-50-without-imagenet)开始。完整 ImageNet 实验中，[DeiT-S 的 Top-1 准确率为 79.84%](docs/vit_tp.md#cross-check-record)，用 8 张 H200 以 DDP 从零训练了 17 小时 56 分钟。 | 数字和几何图形用 CPU；ImageNet 用 GPU |
| <a name="self-supervised-learning"></a>自监督学习 | 用无标签图像[预训练 DINOv1](docs/dinov1.md)，再用有标签样本评估冻结后的特征。 | 几何图形用 CPU；ImageNet 用 CUDA GPU |
| <a name="image-generation"></a>图像生成 | [对比 CIFAR-10 上的 DDPM 和 Flow Matching](docs/flow_matching.md#cifar-10-results)：相同 U-Net 和训练预算，采样分别为 1,000 步去噪和 32 步欧拉积分。想试一步或五步采样，选 [Improved MeanFlow](docs/meanflow.md)。 | 几何图形用 CPU；CIFAR-10 用一张 CUDA GPU（实测 RTX 4080） |
| <a name="image-editing"></a>图像编辑 | 用 [pix2pix](docs/pix2pix.md#reproduce-the-published-generator-output) 把建筑立面标签图变成照片，或用 [InstructPix2Pix LoRA](docs/instruct_pix2pix.md) 按文字指令编辑照片。 | pix2pix 演示用 CPU；LoRA 用一张 CUDA GPU |
| <a name="language-model-fine-tuning-and-alignment"></a>语言模型微调与对齐 | 按数据选择 [MiniMind-3（64M）示例](docs/minimind.md)：有示范回答选 SFT 或 LoRA，有排序回复选 DPO，有提示词和奖励模型选 GRPO 或 PPO。 | 一张支持 BF16 的 CUDA GPU |
| <a name="video-generation"></a>视频生成 | 对 [Wan 2.1 T2V 1.3B 做 LoRA 微调](tinyexp/examples/wan21_lora_exp.py)：用四段合成视频（[预览其中一段](docs/assets/wan-demo-training-clip.gif)），也可以换成自己的视频和描述。 | 一张支持 BF16 的 CUDA GPU |
| <a name="3d-reconstruction"></a>3D 重建 | 用[三维高斯](docs/gaussian_splat.md#higher-quality-on-one-gpu)渲染新视角，或从多视角图像拟合[彩色三角网格](docs/mesh_fit.md)。 | 小示例用 CPU；高分辨率高斯用一张 GPU。只有网格拟合需要 PyTorch3D。 |

[全部示例与硬件要求](tinyexp/examples/README.md) · [在 CPU 上用分布式蒙特卡洛法估算 π](tinyexp/examples/pi_exp.py)

<a name="documentation"></a>

## 文档

以下链接指向英文文档。

- <a name="why-tinyexp"></a>**了解 TinyExp** · [项目概览](docs/index.md)、<a name="design-philosophy"></a>[设计理念](docs/philosophy.md)和<a name="how-it-works"></a>[实验如何运行](docs/getting-started.md#how-it-works)。
- <a name="choose-how-workers-are-created"></a>**运行实验** · [启动方式与环境要求](docs/running-modes.md#mode-matrix)、[Redis 与实验追踪](docs/running-modes.md#optional-services)和[多节点任务中的 Redis 启停](docs/running-modes.md#redis-helper-lifecycle-in-multi-node-jobs)。
- **编写自己的实验** · [示例目录与运行说明](tinyexp/examples/README.md)、[API 参考](docs/modules.md)和<a name="codex-skill"></a>[TinyExp 智能体技能](SKILL.md)（[配置方法](docs/coding-agents.md#use-the-tinyexp-agent-skill)）。
- <a name="development"></a>**参与 TinyExp 开发** · [环境配置、检查和测试](CONTRIBUTING.md#get-started)以及[构建文档、打包和发布](CONTRIBUTING.md#build-and-release)。

[文档站点](https://hkust-sail.github.io/tinyexp/) ·
<a name="contributing"></a>[参与贡献，欢迎提交 issue 和 PR](CONTRIBUTING.md) · <a name="license"></a>[MIT 许可证](LICENSE)

[![主分支构建状态](https://github.com/zengarden/tinyexp/actions/workflows/main.yml/badge.svg?branch=main)](https://github.com/zengarden/tinyexp/actions/workflows/main.yml)
[![Codecov 覆盖率](https://codecov.io/gh/zengarden/tinyexp/branch/main/graph/badge.svg)](https://codecov.io/gh/zengarden/tinyexp)
