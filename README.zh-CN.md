<a name="tinyexp"></a>

<h1 align="center">TinyExp</h1>

<h3 align="center">一个文件，一颗 CPU，一分钟。</h3>

<p align="center">
  <b>用单文件 PyTorch 实验理解深度学习算法，快速验证自己的想法。</b>
</p>

<p align="center">
  <b>10 秒</b>重建一只 3D 小鸭，<b>25 秒</b>训练 TinyVLM，<b>35 秒</b>训练 Tiny GPT。<br>
  <a href="tinyexp/examples/README.md#cpu-experiments">实测耗时</a>为安装后用 1 或 2 个 CPU 线程按默认配置各运行一次的时间。
</p>

<p align="center">
  <a href="#本地运行"><b>用 CPU 训练</b></a> ·
  <a href="#一分钟-cpu-实验室">六个离线实验</a> ·
  <a href="https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?lang=zh">在浏览器里玩 TinyVLM</a> ·
  <a href="https://hkust-sail.github.io/tinyexp/index.zh-CN/">中文文档</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <a href="docs/experiments/3d-vision/gaussian_splat.zh-CN.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-training.webp" width="604" alt="左侧是 24 张训练图中的 4 张，右侧是 96 个三维高斯逐渐还原四个新视角的过程。"></a><br>
  左边是四张训练照片。右边，96 个高斯点逐渐画出四个新角度下的小鸭。<br>
  <a href="tinyexp/examples/vision_3d/gaussian_splat_exp.py">读 Python 实验文件</a> · <a href="https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/gaussian_splat.ipynb">在 Colab 旋转相机</a>
</p>

## 一分钟 CPU 实验室

点击第一列的实验名，就能在同一个 Python 文件里看到运行命令、配置和训练循环。部分实验会复用模型或数据处理代码。

| Python 实验文件 | 动手试一试 | CPU 耗时 |
| --- | --- | ---: |
| [CLIP](tinyexp/examples/vision_language/clip_exp.py) | [找出训练时没见过的蓝色三角形。](docs/experiments/vision-language/clip.zh-CN.md) | 8 秒 |
| [三维高斯泼溅](tinyexp/examples/vision_3d/gaussian_splat_exp.py) | [对比训练 120 步和 720 步后画出的鸭嘴。](docs/experiments/3d-vision/gaussian_splat.zh-CN.md) | 10 秒 |
| [U-Net](tinyexp/examples/image_understanding/unet_seg_exp.py) | [关掉跳跃连接，还能描出只有 3 像素宽的细条吗？](docs/experiments/image-understanding/unet_seg.zh-CN.md) | 17 秒 |
| [DQN](tinyexp/examples/reinforcement_learning/dqn_exp.py) | [关掉经验回放，小车还能让杆子直立多久？](docs/experiments/reinforcement-learning/dqn.zh-CN.md) | 18 秒 |
| [TinyVLM](tinyexp/examples/vision_language/tiny_vlm_exp.py) | [打乱图片，回答会变吗？](docs/experiments/vision-language/tiny_vlm.zh-CN.md) | 25 秒 |
| [Tiny GPT](tinyexp/examples/language_models/tiny_gpt_exp.py) | [分别给出 8 和 64 个字符的前文，预测 `Alic` 后的字母。](docs/experiments/language-models/tiny_gpt.zh-CN.md) | 35 秒 |

从 PyPI 安装后，六个实验都能离线训练和评估。要运行 DQN，把下方命令中的 `tinyexp[pytorch]` 换成 `tinyexp[rl]`。[实测耗时](tinyexp/examples/README.md#cpu-experiments)为在 Intel Xeon Silver 4314 上按默认配置运行一次的时间，不含第二次对照实验。实际耗时因机器而异。

<a name="用两个-cpu-示例快速上手"></a>

## 本地运行

<a name="reconstruct-a-3d-duck-on-your-cpu"></a><a name="重建一只-3d-小鸭"></a><a name="3d-reconstruction"></a><a name="换个没见过的角度模型还能画出这只小鸭吗"></a>

### 在 CPU 上重建一只 3D 小鸭

准备一个独立的 Python 环境（实测 Python 3.12）。在 Linux 或 Windows 上，第一条命令安装 CPU 版 PyTorch，避免下载 GPU 依赖。**使用 macOS 或已安装兼容的 PyTorch 和 TorchVision 时，跳过第一条命令。** 安装包已包含 24 张训练照片和对应的相机位姿。

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install "tinyexp[pytorch]==0.3.0"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

打开 `output/gaussian_splat_exp/comparison.png`，看第二列的鸭嘴。对照上排的目标图，中排最接近的训练照片和下排的重建图，哪一个更像？[对比 120 步和 720 步](docs/experiments/3d-vision/gaussian_splat.zh-CN.md#多训练-600-步有什么变化)。

**试试自己的想法。** 高斯点小一点，鸭嘴会更清晰吗？[把初始尺寸减半](docs/experiments/3d-vision/gaussian_splat.zh-CN.md#试试自己的想法)，重新训练，再对比同样的四个视角。

### TinyVLM 真的看图了吗？

**颜色和形状都答对了，描述整张图时却会答错吗？** [试试一列像素挑战](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?color=orange&shape=diamond&cover=12&lang=zh)，再遮住一列像素，观察三个答案。浏览器在本机运行一个已训练好的模型，约有 13 万个参数，无需登录或安装。

沿用上面的安装环境，从零训练 TinyVLM。实验在本地画图生成数据。

```bash
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

对比终端中的 `held out | matched` 和 `held out | shuffled`。[一次实测](docs/experiments/vision-language/tiny_vlm.zh-CN.md)中，192 张测试图里的颜色和形状组合都没在训练中出现过。打乱图片、仍按原答案评分，完整描述准确率从 86.5% 降到 4.2%。打开 `output/tiny_vlm_exp/predictions.png` 查看回答，或[在 Colab 训练](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/tiny_vlm.ipynb)。

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="cpu-quickstart"></a><a name="cpu-快速开始"></a><a name="try-mnist-on-cpu"></a><a name="在-cpu-上试跑-mnist"></a><a name="用-mnist-识别手写数字"></a><a name="第一个实验识别手写数字"></a><a name="改一个参数"></a>

### 在 MNIST 上改一个参数

**把学习率设为零，模型还能学会认数字吗？** 沿用上面的环境，用单个 CPU 进程训练两次。第一次会下载 MNIST。第二次用 `exp_name=mnist_frozen` 将结果分开保存。

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

<p align="center">
  <a href="docs/getting-started.zh-CN.md#read-the-results"><img src="docs/assets/mnist-before-after.png" width="520" alt="同样训练三轮，学习率为零时，模型把五个数字都猜成了 0。使用默认学习率时，它认出了 7、2、1、0 和 4。"></a>
</p>

对比 `output/mnist_exp/log.txt` 和 `output/mnist_frozen/log.txt` 中最后一条 `eval_metric`。实测训练三轮后，模型在 10,000 张测试图上的准确率达到 **98.83%**。学习率为零时，准确率一直停留在 **8.42%**。[查看逐轮结果](docs/getting-started.zh-CN.md#read-the-results) · [读训练循环](tinyexp/examples/mnist_exp.py)

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="运行示例"></a><a name="recipes-by-task"></a><a name="which-recipe-should-i-try"></a><a name="从哪个示例开始"></a><a name="three-experiments-to-explore"></a><a name="三个值得动手试的实验"></a><a name="按任务查找示例"></a>

## 选择学习路径

<a name="option-b-run-the-bundled-example-from-source-for-development"></a>

<p align="center">
  <a href="docs/experiments/language-models/tiny_gpt.zh-CN.md"><img src="docs/assets/readme-gpt.png" width="23%" alt="给定前 64 个字符，Tiny GPT 预测 Alic 后面是 e 的概率为 96.38%"></a>
  <a href="docs/experiments/vision-language/clip.zh-CN.md"><img src="docs/assets/readme-clip.png" width="23%" alt="CLIP 根据文字找出蓝色三角形"></a>
  <a href="docs/experiments/image-understanding/unet_seg.zh-CN.md"><img src="docs/assets/readme-unet.png" width="23%" alt="U-Net 分割 CMP 建筑立面照片（Tyleček 和 Šára，CC BY-SA 3.0）"></a>
  <a href="docs/experiments/image-generation/sampling.zh-CN.md"><img src="docs/assets/readme-ddpm.png" width="23%" alt="DDPM 在 CIFAR-10 上生成的汽车和小狗"></a>
</p>

左边的 Tiny GPT 和 CLIP 可以用 CPU 训练。右边的建筑立面分割和 CIFAR-10 图像生成用 GPU 训练。从 0.2.3 升级时，可以对照[模块迁移表](CHANGELOG.md#breaking-changes)更新已有命令。

- <a name="image-classification"></a><a name="self-supervised-learning"></a>**从图像分类到像素分割**。先[用 ResNet 分类几何图形](docs/getting-started.zh-CN.md#try-resnet-50-without-imagenet)，再[关闭 U-Net 的跳跃连接](docs/experiments/image-understanding/unet_seg.zh-CN.md)，看看模型还能否分清 3 像素宽的细条。
- <a name="image-editing"></a>**视觉与语言**。训练时没见过蓝色三角形，[CLIP 能找到它吗](docs/experiments/vision-language/clip.zh-CN.md)？[TinyVLM 能描述它吗](docs/experiments/vision-language/tiny_vlm.zh-CN.md)？接下来试试[用一句话修改照片](docs/experiments/vision-language/instruct_pix2pix.zh-CN.md)。
- <a name="language-model-pretraining"></a><a name="language-model-fine-tuning-and-alignment"></a>**从续写到算术**。先[用《爱丽丝梦游仙境》训练 Tiny GPT](docs/experiments/language-models/tiny_gpt.zh-CN.md)，再[在 Colab 修改 MiniMind 的奖励](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/minimind_arithmetic.ipynb)。[实测中](docs/experiments/language-models/minimind_arithmetic.zh-CN.md#arithmetic-benchmark)，监督微调后的 MiniMind 每次都只回答一个整数，128 道加法却只算对了 20 道。接着用 PPO 或 GRPO 训练，都能答对 33 道。给它一个计算器，[它知道何时继续算、何时停下来回答吗](docs/experiments/language-models/minimind_agent.zh-CN.md)？

<p align="center">
  <a href="docs/experiments/language-models/minimind_arithmetic.zh-CN.md#arithmetic-benchmark"><img src="docs/assets/minimind-arithmetic.png" width="520" alt="MiniMind 的提升主要来自不进位的加法。PPO 和 GRPO 都算对了 128 道题中的 33 道。"></a>
</p>

- **从声音到口令**。同一句 `yes`，混入洗碗声后，模型听成了 `go`。[用 50 条录音在 CPU 上跑通关键词检测（KWS）](docs/experiments/audio/speech_commands.zh-CN.md)。首次只需下载 1.2 MiB，还可以用大数据集比较加噪训练的效果。
- **从语音到文字，再读出来**。一个拖长的 `no` 和连说三次的 `no`，模型怎么区分？[在 CPU 上训练自动语音识别（ASR）模型](docs/experiments/audio/asr.zh-CN.md)，再[用语音合成（TTS）读出同一句话](docs/experiments/audio/tts.zh-CN.md)。两段合成语音，模型都听写对了，你能听出区别吗？
- **从奖励到动作**。[用 DQN 训练小车保持杆子直立](docs/experiments/reinforcement-learning/dqn.zh-CN.md)，CPU 实测约 18 秒。图中两辆车从同一起点出发，关闭经验回放的车坚持了 26 步，开启回放的车坚持了 144 步。五个训练种子中，有四个在开启回放后平均得分更高。

<p align="center">
  <a href="docs/experiments/reinforcement-learning/dqn.zh-CN.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/readme-dqn.webp" width="520" alt="两辆小车同时出发。关闭回放时，杆子在第 26 步倾倒。开启回放时，小车在第 144 步越过左边界。"></a>
</p>

- <a name="image-generation"></a>**从噪声到图像**。[对比 DDPM、Flow Matching 和 MeanFlow](docs/experiments/image-generation/sampling.zh-CN.md)，看看采样从 1,000 步缩到 32 步、5 步和 1 步，画面有什么变化。[在 Colab 直接生成图片](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb)

<p align="center">
  <a href="docs/experiments/image-generation/sampling.zh-CN.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/cifar10-cars.png" width="520" alt="从同一批噪声生成 CIFAR-10 汽车，从上到下依次是 DDPM 1,000 步、Flow Matching 32 步、Improved MeanFlow 5 步和 1 步。"></a>
</p>

- <a name="video-generation"></a>**从图像到视频**。[用四段短视频微调 Wan 2.1](docs/experiments/video-generation/wan21.zh-CN.md)。看左上角的训练样例，圆盘一路向右滑。这次实验中，微调后生成的圆盘变小了，却几乎没有向右移动。

<p align="center">
  <a href="docs/experiments/video-generation/wan21.zh-CN.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/wan-lora-comparison.webp" width="520" alt="训练样例中的圆盘向右滑动。原始模型和 LoRA 微调 30 步、300 步后生成的圆盘都几乎静止。"></a>
</p>

[按主题查找](docs/index.zh-CN.md#browse-by-topic) · [按硬件和耗时选择实验](tinyexp/examples/README.md)

## 从 CPU 到多卡训练

运行 `python -m tinyexp.examples.mnist_exp mode=help` 查看配置。默认启动方式使用两个 Ray 进程。如果有两张 CUDA GPU，可以任选下面一种方式运行[同一份训练代码](tinyexp/examples/mnist_exp.py)。

**从 `dev` 安装？** 按[源码安装说明](docs/getting-started.zh-CN.md#from-source)运行 CPU 入门实验时，默认不再安装 Ray、Redis、W&B 和 Trackio。要用下面的 Ray 命令，请运行 `python -m pip install -e ".[pytorch,ray]"`。PyPI 0.3.0 已包含 Ray。

```bash
# Ray 为每个进程分配一张 GPU。
python -m tinyexp.examples.mnist_exp accelerator_cfg.accelerator=ddp ray_cfg.ray_num_gpus_per_worker=1 exp_name=mnist_ray_ddp

# torchrun 启动两个进程，launcher=mp 让各进程直接执行训练循环。
torchrun --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp accelerator_cfg.accelerator=ddp exp_name=mnist_torchrun_ddp
```

<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[评估检查点](docs/getting-started.zh-CN.md#run-and-inspect-an-experiment) · [选择启动方式](docs/running-modes.zh-CN.md#mode-matrix) · [多节点训练](docs/running-modes.zh-CN.md#static-ray-cluster)

<a name="documentation"></a>

## 文档

- <a name="why-tinyexp"></a><a name="how-it-works"></a>[编写实验](docs/getting-started.zh-CN.md#how-it-works) · <a name="design-philosophy"></a>[设计理念](docs/philosophy.zh-CN.md) · [API 参考](docs/modules.zh-CN.md)
- <a name="choose-how-workers-are-created"></a>[环境配置](docs/running-modes.zh-CN.md#common-requirements) · [Redis 与实验追踪](docs/running-modes.zh-CN.md#optional-services) · <a name="codex-skill"></a>[编程智能体](docs/coding-agents.zh-CN.md#use-the-tinyexp-agent-skill)
- <a name="development"></a><a name="contributing"></a>[参与贡献](CONTRIBUTING.md) · [构建与发布](CONTRIBUTING.md#build-and-release) · <a name="license"></a>[MIT 许可证](LICENSE)

<p align="center">
  <a href="https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml"><img src="https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml/badge.svg?branch=main" alt="main 分支构建状态"></a>
  <a href="https://codecov.io/gh/HKUST-SAIL/tinyexp"><img src="https://codecov.io/gh/HKUST-SAIL/tinyexp/branch/main/graph/badge.svg" alt="main 分支覆盖率"></a>
</p>
