<a name="tinyexp"></a>

<h1 align="center"><img src="docs/assets/terminal-duck.svg" width="40" height="40" align="top" alt=""> TinyExp</h1>

<h3 align="center">一个文件，一颗 CPU，一分钟。</h3>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  用单文件 PyTorch 实验理解深度学习算法，快速验证自己的想法。
</p>

<p align="center">
  <a href="#一分钟-cpu-实验室">六个 CPU 实验</a> ·
  <a href="https://hkust-sail.github.io/tinyexp/index.zh-CN/#one-minute-cpu-lab">互动实验</a>：<a href="https://hkust-sail.github.io/tinyexp/play/tiny-gpt.zh-CN/">Tiny GPT</a> / <a href="https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/">TinyVLM</a> ·
  <a href="https://hkust-sail.github.io/tinyexp/index.zh-CN/">文档</a>
</p>

<a name="本地运行"></a><a name="用两个-cpu-示例快速上手"></a><a name="在-cpu-上重建一只-3d-小鸭"></a><a name="reconstruct-a-3d-duck-on-your-cpu"></a><a name="重建一只-3d-小鸭"></a><a name="3d-reconstruction"></a><a name="换个没见过的角度模型还能画出这只小鸭吗"></a>

**用 CPU 重建一只 3D 小鸭。** 安装后按默认配置运行一次[约 10 秒](tinyexp/examples/README.md#cpu-experiments)（Intel Xeon Silver 4314 单线程实测）。<br>
已有配套的 PyTorch 和 TorchVision 可直接复用。Linux 或 Windows 全新环境建议[先装 CPU 版](docs/getting-started.zh-CN.md#cpu-only-pytorch)，避免下载 GPU 依赖。

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

<p align="center">
  <a href="docs/experiments/3d-vision/gaussian_splat.zh-CN.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-training.webp" width="604" alt="左侧是 24 张训练图中的 4 张，右侧是 96 个三维高斯逐渐还原四个新视角的过程。"></a><br>
  安装包自带 24 张训练照片和相机位姿，左边展示了其中四张。右边，96 个高斯点逐渐画出四个新角度下的小鸭。<br>
  <a href="https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py">读 Python 实验文件</a> · <a href="https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb">在 Colab 旋转相机</a>
</p>

打开 `output/gaussian_splat_exp/comparison.png`，看第二列的鸭嘴。对照上排的目标图，中排最接近的训练照片和下排的重建图，哪一个更像？

**少训练 600 步会怎样？** 在训练命令后加上 `train_cfg.steps=120 exp_name=duck120`。打开 `output/duck120/comparison.png`，[对比训练 120 步和 720 步后画出的鸭嘴](docs/experiments/3d-vision/gaussian_splat.zh-CN.md#多训练-600-步有什么变化)。

## 一分钟 CPU 实验室

点击第一列的实验名，就能在同一个 Python 文件里看到运行命令、配置和训练循环。部分实验会复用模型或数据处理代码。

| Python 实验文件 | 我们观察到了什么（种子 42） | CPU 耗时 |
| --- | --- | ---: |
| [CLIP](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/clip_exp.py) | [用没见过的颜色与形状组合搜图，97.9% 的查询把正确图片排在第一。](docs/experiments/vision-language/clip.zh-CN.md) | 8 秒 |
| [三维高斯泼溅](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py) | [在四个新视角上，96 个高斯的 PSNR 为 22.46 dB，最近训练图为 18.64 dB。](docs/experiments/3d-vision/gaussian_splat.zh-CN.md) | 10 秒 |
| [U-Net](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/image_understanding/unet_seg_exp.py) | [开启跳跃连接后，边界错误率从 14.64% 降到 5.10%。](docs/experiments/image-understanding/unet_seg.zh-CN.md) | 17 秒 |
| [DQN](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/reinforcement_learning/dqn_exp.py) | [关掉经验回放后，最后 900 次更新中得分从 141.4 跌到 25.5。](docs/experiments/reinforcement-learning/dqn.zh-CN.md) 需安装 `tinyexp[rl]`。 | 18 秒 |
| [TinyVLM](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py) | [打乱配图后，模型在未见组合上的描述准确率从 86.5% 降到 4.2%。](docs/experiments/vision-language/tiny_vlm.zh-CN.md) | 25 秒 |
| [Tiny GPT](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py) | [多读前文改善了整章预测，却降低了 `Alic` 后接 `e` 的概率。](docs/experiments/language-models/tiny_gpt.zh-CN.md) | 35 秒 |

安装后，六个实验都能离线训练和评估。[实测耗时](tinyexp/examples/README.md#cpu-experiments)为在 Intel Xeon Silver 4314 上按默认配置运行一次的时间，不含第二次对照实验。实际耗时因机器而异。

### Tiny GPT 能写出下一个词吗？

**[看 Tiny GPT 续写 `…when suddenly a White ___`](https://hkust-sail.github.io/tinyexp/play/tiny-gpt.zh-CN/)。** 它读过《爱丽丝梦游仙境》的前 11 章。用第一章的三个片段试试，看它在第 750 步和第 1,500 步分别写出了什么。两个在线实验都在本机运行，无需登录或安装。

<p align="center">
  <a href="https://hkust-sail.github.io/tinyexp/play/tiny-gpt.zh-CN/"><img src="docs/assets/tiny-gpt-lab.png" width="520" alt="读到 when suddenly a White，Tiny GPT 在第 750 步写出 was，第 1,500 步写出 Rabbit。"></a>
</p>

### TinyVLM 真的看图了吗？

**[再遮住一列像素](https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/)。** 单问颜色和形状，TinyVLM 仍然回答 `orange` 和 `diamond`。让它描述整张图，它会怎么说？

<p align="center">
  <a href="https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/"><img src="docs/assets/tiny-vlm-lab.png" width="520" alt="遮住 13 列像素后，TinyVLM 分别答对了橙色和菱形，却把整张图描述成橙色圆形。"></a>
</p>

**用 CPU 从零训练：** 沿用上面的安装环境，实验会在本地画图生成训练数据。

```bash
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

对比终端中的 `held out | matched` 和 `held out | shuffled`。[一次实测](docs/experiments/vision-language/tiny_vlm.zh-CN.md)中，192 张测试图里的颜色和形状组合都没在训练中出现过。打乱图片、仍按原答案评分，完整描述准确率从 **86.5% 降到 4.2%**。

打开 `output/tiny_vlm_exp/predictions.png` 看看哪些回答变了，或[在 Colab 训练](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb)。

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="cpu-quickstart"></a><a name="cpu-快速开始"></a><a name="try-mnist-on-cpu"></a><a name="在-cpu-上试跑-mnist"></a><a name="用-mnist-识别手写数字"></a><a name="第一个实验识别手写数字"></a><a name="改一个参数"></a><a name="在-mnist-上改一个参数"></a>

## 学习率为零，模型还能学会认数字吗？

用 CPU 在 MNIST 上训练两次，先用默认学习率，再把它设为零。两次合计需要几分钟。首次运行会下载 MNIST，第二次用 `exp_name=mnist_frozen` 将结果分开保存。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

<p align="center">
  <a href="docs/getting-started.zh-CN.md#read-the-results"><img src="docs/assets/mnist-before-after.png" width="520" alt="同样训练三轮，学习率为零时，模型把五个数字都猜成了 0。使用默认学习率时，它认出了 7、2、1、0 和 4。"></a>
</p>

对比 `output/mnist_exp/log.txt` 和 `output/mnist_frozen/log.txt` 中最后一条 `eval_metric`。实测训练三轮后，模型在 10,000 张测试图上的准确率达到 **98.83%**。学习率为零时，准确率一直停留在 **8.42%**。[查看逐轮结果](docs/getting-started.zh-CN.md#read-the-results) · [读训练循环](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/mnist_exp.py)

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="运行示例"></a><a name="recipes-by-task"></a><a name="which-recipe-should-i-try"></a><a name="从哪个示例开始"></a><a name="three-experiments-to-explore"></a><a name="三个值得动手试的实验"></a><a name="按任务查找示例"></a>

## 选择学习路径

<a name="option-b-run-the-bundled-example-from-source-for-development"></a>

<p align="center">
  <a href="docs/experiments/language-models/tiny_gpt.zh-CN.md"><img src="docs/assets/readme-gpt.png" width="23%" alt="给定前 64 个字符，Tiny GPT 预测 Alic 后面是 e 的概率为 96.38%"></a>
  <a href="docs/experiments/vision-language/clip.zh-CN.md"><img src="docs/assets/readme-clip.png" width="23%" alt="CLIP 根据文字找出蓝色三角形"></a>
  <a href="docs/experiments/image-understanding/unet_seg.zh-CN.md"><img src="docs/assets/readme-unet.png" width="23%" alt="U-Net 分割 CMP 建筑立面照片（Tyleček 和 Šára，CC BY-SA 3.0）"></a>
  <a href="docs/experiments/image-generation/sampling.zh-CN.md"><img src="docs/assets/readme-ddpm.png" width="23%" alt="DDPM 在 CIFAR-10 上生成的汽车和小狗"></a>
</p>

左侧的 Tiny GPT 和 CLIP 可以用 CPU 训练。右侧的建筑立面分割和汽车生成示例用 GPU 训练。

| 方向 | 从这里开始 → 下一步 |
| --- | --- |
| <a name="image-classification"></a><a name="self-supervised-learning"></a>图像理解 | [用 ResNet 分类几何图形](docs/getting-started.zh-CN.md#try-resnet-50-without-imagenet) → [用 U-Net 描出边界](docs/experiments/image-understanding/unet_seg.zh-CN.md) |
| <a name="image-editing"></a>视觉语言 | [用 CLIP 找图形](docs/experiments/vision-language/clip.zh-CN.md) → [让 TinyVLM 描述它](docs/experiments/vision-language/tiny_vlm.zh-CN.md) · [用一句话改图](docs/experiments/vision-language/instruct_pix2pix.zh-CN.md)（GPU） |
| 三维视觉 | [重建一只小鸭](docs/experiments/3d-vision/gaussian_splat.zh-CN.md) → [用 12 个视角拟合网格](docs/experiments/3d-vision/mesh_fit.zh-CN.md)（PyTorch3D） |
| <a name="language-model-pretraining"></a>语言模型 | [用 Tiny GPT 预测字母](docs/experiments/language-models/tiny_gpt.zh-CN.md) → [预训练 MiniMind](docs/experiments/language-models/minimind_pretrain.zh-CN.md)（GPU）· [教它遵循指令](docs/experiments/language-models/minimind.zh-CN.md) |
| <a name="language-model-fine-tuning-and-alignment"></a>算术推理 | [让 MiniMind 做 128 道加法](docs/experiments/language-models/minimind_arithmetic.zh-CN.md#arithmetic-benchmark) → [在 Colab 改奖励](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/minimind_arithmetic.ipynb) · [给它一个计算器](docs/experiments/language-models/minimind_agent.zh-CN.md) |
| 语音 | [在噪声中识别口令](docs/experiments/audio/speech_commands.zh-CN.md) → [把语音转成文字](docs/experiments/audio/asr.zh-CN.md) · [再读出来](docs/experiments/audio/tts.zh-CN.md) |
| 强化学习 | [用 DQN 让杆子保持直立](docs/experiments/reinforcement-learning/dqn.zh-CN.md) → [关闭经验回放](docs/experiments/reinforcement-learning/dqn.zh-CN.md#关掉经验回放) · [看两辆小车的对比动画](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/readme-dqn.webp) |
| <a name="image-generation"></a>图像生成 | [对比 DDPM、Flow Matching 和 MeanFlow](docs/experiments/image-generation/sampling.zh-CN.md) → [汽车对比图](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/cifar10-cars.png) · [Colab](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb) |
| <a name="video-generation"></a>视频生成 | [微调 Wan 2.1](docs/experiments/video-generation/wan21.zh-CN.md)（GPU） → [训练 30 步和 300 步后，圆盘动了吗？](docs/experiments/video-generation/wan21.zh-CN.md#比较训练-30-步和-300-步的结果) |

[按主题查找](docs/index.zh-CN.md#browse-by-topic) · [按硬件和耗时选择实验](tinyexp/examples/README.md)

## 从 CPU 到多卡训练

有两张 CUDA 显卡并已安装 CUDA 版 PyTorch？用 `torchrun` 启动两个进程，每张卡运行一份[相同的 MNIST 训练代码](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/mnist_exp.py)。

```bash
torchrun --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp accelerator_cfg.accelerator=ddp exp_name=mnist_torchrun_ddp
```

<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[评估检查点](docs/getting-started.zh-CN.md#run-and-inspect-an-experiment) · [选择启动方式](docs/running-modes.zh-CN.md#mode-matrix) · [多节点训练](docs/running-modes.zh-CN.md#static-ray-cluster)

<a name="documentation"></a>

## 文档

- **实验：** [在本地修改](docs/getting-started.zh-CN.md#from-source) · [试试更小的高斯点](docs/experiments/3d-vision/gaussian_splat.zh-CN.md#试试自己的想法) · <a name="how-it-works"></a>[编写自己的实验](docs/getting-started.zh-CN.md#how-it-works)
- <a name="why-tinyexp"></a><a name="design-philosophy"></a>**框架：** [设计理念](docs/philosophy.zh-CN.md) · [API 参考](docs/modules.zh-CN.md) · <a name="codex-skill"></a>[编程智能体](docs/coding-agents.zh-CN.md#use-the-tinyexp-agent-skill)
- <a name="choose-how-workers-are-created"></a>**环境：** [运行要求](docs/running-modes.zh-CN.md#common-requirements) · [Redis 与实验追踪](docs/running-modes.zh-CN.md#optional-services) · [从 0.2.3 升级](CHANGELOG.md#breaking-changes)
- <a name="development"></a><a name="contributing"></a>**项目：** [参与贡献](CONTRIBUTING.md) · [构建与发布](CONTRIBUTING.md#build-and-release) · <a name="license"></a>[MIT 许可证](LICENSE)

[MiniMind](https://github.com/jingyaogong/minimind) 由 Jingyao Gong 和贡献者开发。随 TinyExp 提供的[模型代码、分词器和数据处理代码](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98)遵循 [Apache 2.0 许可证](tinyexp/examples/language_models/minimind/LICENSE)。

<p align="center">
  <a href="https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml"><img src="https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml/badge.svg?branch=main" alt="main 分支构建状态"></a>
  <a href="https://codecov.io/gh/HKUST-SAIL/tinyexp"><img src="https://codecov.io/gh/HKUST-SAIL/tinyexp/branch/main/graph/badge.svg" alt="main 分支覆盖率"></a>
</p>
