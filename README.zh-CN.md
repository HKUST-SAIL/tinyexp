<a name="tinyexp"></a>

# TinyExp — 麻雀虽小，五脏俱全

[English](README.md) · 简体中文

精简的单文件 PyTorch 示例，读得懂，一条命令就能跑。

每个 `*_exp.py` 文件都把运行命令、配置和训练循环放在一起。可以先看看 [MNIST 示例](tinyexp/examples/mnist_exp.py)。
你可以从 CPU 或单张 GPU 起步，再把研究实验扩展到[多节点训练](docs/running-modes.md#static-ray-cluster)。
例如，[DeiT-S](docs/vit_tp.md#cross-check-record) 用单节点上的 8 张 H200 GPU 从零训练 17 小时 56 分钟，取得了 79.84% 的 ImageNet Top-1 准确率。

![任务图集：数字与几何图形分类、DINOv1 的无标签裁剪、DDPM 和 Flow Matching 生成的汽车、pix2pix 立面照片、用文字指令编辑的咖啡照片、MiniMind 对话、Wan 视频帧、用三维高斯渲染的四个玩具鸭新视角，以及重建的奶牛网格。](docs/assets/task-gallery.svg)

<details>

<summary>预览内置的 Wan 训练片段</summary>

![一个薄荷绿圆盘在深蓝色背景上从左向右滑动。](docs/assets/wan-demo-training-clip.gif)

</details>

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a>

## 运行示例

| 任务 | 可运行示例 | 起步硬件 |
| :--- | :--- | :--- |
| 图像分类 | [MNIST](#try-mnist-on-cpu) · [ResNet-50（几何图形）](docs/getting-started.md#try-resnet-50-without-imagenet) · [ResNet-50（ImageNet）](tinyexp/examples/resnet_exp.py) · [DeiT-S](docs/vit_tp.md#usage) | MNIST 和几何图形示例可用 CPU，完整 ImageNet 实验需要 GPU |
| 自监督学习 | [DINOv1：预训练 ViT，线性评估冻结特征](docs/dinov1.md) | 内置几何图形可用 CPU，ImageNet 训练使用 CUDA GPU |
| 图像生成 | [类别条件 DDPM](docs/ddpm.md#full-cifar-10-experiment) · [Conditional Flow Matching](docs/flow_matching.md) · [Improved MeanFlow](docs/meanflow.md) | 内置几何图形示例可用 CPU，CIFAR-10 实验需要一张支持 CUDA 的 GPU |
| 图像编辑 | [pix2pix：从立面标签图生成照片](docs/pix2pix.md) · [InstructPix2Pix LoRA：按指令改图](docs/instruct_pix2pix.md) | pix2pix 演示可用 CPU；LoRA 微调用一张 CUDA GPU |
| 语言模型微调与对齐 | [MiniMind-3 Dense（64M）](docs/minimind.md) 提供 [SFT](docs/getting-started.md#fine-tune-minimind-on-one-gpu) · [LoRA](tinyexp/examples/minimind/minimind_lora_exp.py) · [DPO](tinyexp/examples/minimind/minimind_dpo_exp.py) · [GRPO](tinyexp/examples/minimind/minimind_grpo_exp.py) · [PPO](tinyexp/examples/minimind/minimind_ppo_exp.py) | 一张支持 BF16 的 CUDA GPU |
| 视频生成 | [Wan 2.1 T2V 1.3B（LoRA）](tinyexp/examples/wan21_lora_exp.py) | 一张支持 BF16 的 CUDA GPU |
| 3D 重建 | [从多视角图像训练 3D Gaussian Splatting](docs/gaussian_splat.md) · [用 PyTorch3D 拟合网格](docs/mesh_fit.md) | CPU 跑小例子，单卡训练高分辨率高斯；只有网格示例需要 PyTorch3D |

**读一个精简的训练示例。** [MNIST](tinyexp/examples/mnist_exp.py) 在同一个文件里展示了训练、评估和从检查点恢复训练。[MiniMind SFT](tinyexp/examples/minimind/minimind_sft_exp.py) 展示了用对话数据做监督微调的训练循环。

[全部示例与硬件要求](tinyexp/examples/README.md) · [在 CPU 上用分布式蒙特卡洛法估算 π](tinyexp/examples/pi_exp.py)

<a name="which-recipe-should-i-try"></a>

## 从哪个示例开始？

<a name="image-classification"></a>**图像分类。** 用十张内置几何图就能验证完整的训练流程，省去下载数据集的步骤。想在留出的手写数字上测准确率，可以选 MNIST。想在 ImageNet 上比较张量并行和数据并行，可以选 DeiT-S。

<a name="self-supervised-learning"></a>**自监督学习。** 只有图像、没有标签时，可以用 DINOv1 学习视觉特征：学生网络从同一张图的不同裁剪预测教师网络的输出，教师权重随学生权重滑动平均。预训练结束后，冻结教师骨干，用有标签的数据训练一个线性分类器，衡量特征的分类能力。

<a name="image-generation"></a>**图像生成。** 首页并排展示两种模型生成的 CIFAR-10 汽车。两者都在单张 RTX 4080 上训练；采样时固定随机种子 42 和引导强度 CFG 3，DDPM 用 1,000 步去噪，Flow Matching 用 32 步欧拉积分。[查看每种方法的全部 40 张样本和复现命令](docs/flow_matching.md#cifar-10-results)。也可以用 Improved MeanFlow 通过 1 步或 5 步采样生成指定类别的图像。

<a name="image-editing"></a>**图像编辑。** 要复现首页图集里的立面照片，可以[把 Facades 标签图转换成照片](docs/pix2pix.md#reproduce-the-published-generator-output)。要用“把照片调成暖棕色”这样的指令编辑原图，可以[比较 InstructPix2Pix 在 LoRA 微调前后的结果](docs/instruct_pix2pix.md)。

<a name="language-model-fine-tuning-and-alignment"></a>**语言模型。** 可以先用 SFT 在四条示例对话上微调并保存检查点。LoRA 用于训练和合并小型适配器。如果手头有成对的回复和偏好标注，可以选 DPO。如果要用奖励模型训练，可以选 GRPO 或 PPO。

<a name="video-generation"></a>**视频生成。** 用四段合成视频对 Wan 2.1 做 LoRA 微调，也可以通过带 `video,prompt` 两列的 CSV 提供自己的视频和描述。用相同的提示词和随机种子，分别从基础模型和加载了适配器的模型采样，再比较生成的 MP4 视频。

<a name="3d-reconstruction"></a>**3D 重建。** 首页图集左侧是[单卡 3DGS](docs/gaussian_splat.md#higher-quality-on-one-gpu) 的四个留出视角，训练使用 96 张原生 256×256 图像。想快速试跑，可以选[内置的 48px CPU 版](docs/gaussian_splat.md#run-offline-on-cpu)。右侧的网格示例对比了目标奶牛、CPU 拟合结果和 [20 视角全量版结果](docs/mesh_fit.md#full-tutorial-comparison)。

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="try-mnist-on-cpu"></a>

## 在 CPU 上试跑 MNIST

```bash
pip install "tinyexp[pytorch]"
python -m tinyexp.examples.mnist_exp
```

首次运行时会下载 MNIST 数据集。训练三个 epoch 后，可以在 `./output/mnist_exp/log.txt` 查看测试准确率，同一目录下的 `best.ckpt` 保存了表现最好的模型。更多操作见
<a name="option-b-run-the-bundled-example-from-source-for-development"></a>[从源码安装](docs/getting-started.md#from-source)和
<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[查看或覆盖配置，以及评估检查点](docs/getting-started.md#run-and-inspect-an-experiment)。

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
