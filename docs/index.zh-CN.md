---
title: 用 CPU 训练的单文件 PyTorch 实验
image: assets/tinyexp.png
---

# TinyExp

**一个文件，一颗 CPU，一分钟。** · [English](index.md)

用单文件 PyTorch 实验理解深度学习算法，快速验证自己的想法。

**无需安装，直接在浏览器里试试。**<br>
[Tiny GPT：猜猜《爱丽丝》的下一个词 →](https://hkust-sail.github.io/tinyexp/play/tiny-gpt.zh-CN/)<br>
[TinyVLM：再遮一列像素，它会改口吗？ →](https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/)

**[用 24 张照片重建一只 3D 小鸭](experiments/3d-vision/gaussian_splat.zh-CN.md#run-offline-on-cpu)。** 安装后，默认配置运行一次[约 **10 秒**](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md#cpu-experiments)（Intel Xeon Silver 4314 单线程实测）。

[![左边是四张训练照片，右边是模型逐渐画出四个新角度下的小鸭。](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-training.webp)](experiments/3d-vision/gaussian_splat.zh-CN.md#run-offline-on-cpu)

可以沿用已有的 PyTorch 和 TorchVision。Linux 或 Windows 全新环境可[先装 CPU 版](getting-started.zh-CN.md#cpu-only-pytorch)，避免下载 GPU 依赖。

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

打开 `output/gaussian_splat_exp/comparison.png`，看第二列的鸭嘴。对照上排的目标图，中排的训练照片和下排的重建图，哪一个位置更准？

**少训练 600 步会怎样？** 在训练命令后加上 `train_cfg.steps=120 exp_name=duck120`。打开 `output/duck120/comparison.png`，[对比训练 120 步和 720 步后画出的鸭嘴](experiments/3d-vision/gaussian_splat.zh-CN.md#compare-120-and-720-steps)。

[读 Python 实验文件](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py) · [安装指南](getting-started.zh-CN.md#from-pypi) · [按主题选实验](#browse-by-topic) · [按硬件查找全部实验](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md)

<a id="用-cpu-离线跑一个实验"></a><a id="one-minute-cpu-lab"></a>

## 一分钟 CPU 实验室

### 互动实验

无需安装，直接在浏览器里试试。两个模型都已训练好，在本机运行。

<div class="grid cards" markdown>

-   **[Tiny GPT · 逐字续写 →](https://hkust-sail.github.io/tinyexp/play/tiny-gpt.zh-CN/)**

    给它半句《爱丽丝梦游仙境》。再训练 750 步，它能写出下一个词吗？

-   **[TinyVLM · 看图问答 →](https://hkust-sail.github.io/tinyexp/play/tiny-vlm.zh-CN/)**

    再遮住一列像素，它还能认出橙色菱形吗？

</div>

### 六个可以用 CPU 训练的实验

下面是种子 42 的实验结果。打开教程，改一个条件，看看结论是否还成立。

六个实验安装后都能离线训练和评估。[实测耗时](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md#cpu-experiments)为在 Intel Xeon Silver 4314 上用 1 或 2 个线程按默认配置运行一次的时间。耗时和分数都可能随硬件和 PyTorch 版本变化。

<div class="grid cards" markdown>

-   **[用文字找图片](experiments/vision-language/clip.zh-CN.md)** · CLIP · 8 秒

    [![蓝色三角形排在绿色三角形和蓝色圆形之前](assets/preview-clip.png)](experiments/vision-language/clip.zh-CN.md)

    从 50 步训练到 400 步，未见组合的文搜图首位命中率从 **53.6% 提高到 97.9%**。

-   **[从照片重建小鸭](experiments/3d-vision/gaussian_splat.zh-CN.md)** · 三维高斯泼溅 · 10 秒

    [![从四个新角度看到的小鸭](assets/preview-duck.png)](experiments/3d-vision/gaussian_splat.zh-CN.md)

    在四个新视角上，96 个高斯的 PSNR 为 **22.46 dB**，最近训练图为 **18.64 dB**。

-   **[给每个像素分类](experiments/image-understanding/unet_seg.zh-CN.md)** · U-Net · 17 秒

    [![对照输入、标准答案和两组预测，红色标出了分错的像素](assets/preview-unet.png)](experiments/image-understanding/unet_seg.zh-CN.md)

    开启跳跃连接后，边界错误率从 **14.64% 降到 5.10%**。细条边界改善了多少？

-   **[预测下一个字符](experiments/language-models/tiny_gpt.zh-CN.md)** · Tiny GPT · 35 秒

    [![读完 64 个字符后，模型预测 Alic 后面是 e 的概率为 96.38%](assets/preview-tiny-gpt.svg)](experiments/language-models/tiny_gpt.zh-CN.md)

    多读前文改善了整章预测，但 `Alic` 后接 `e` 的概率却从 **98.26% 降到 96.38%**。

-   **[看图回答问题](experiments/vision-language/tiny_vlm.zh-CN.md)** · TinyVLM · 25 秒

    [![换图前后的问题与模型回答](assets/tiny-vlm.png)](experiments/vision-language/tiny_vlm.zh-CN.md)

    打乱配图后，模型在未见组合上的描述准确率从 **86.5% 降到 4.2%**。

-   **[让小车保持平衡](experiments/reinforcement-learning/dqn.zh-CN.md)** · DQN · 18 秒

    [![五个训练种子下，开启和关闭经验回放的得分对比](assets/dqn-replay.png)](experiments/reinforcement-learning/dqn.zh-CN.md)

    关掉经验回放后，最后 900 次更新中得分从 **141.4 跌到 25.5**。提前停下会得出什么结论？

    运行 DQN 请安装 `tinyexp[rl]`。

</div>

**在 Colab 里动手：** [亲手训练 TinyVLM](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb)、[旋转三维小鸭](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb)。

<a id="browse-by-topic"></a>

## 按主题选实验

- **图像理解**　模型能认出图里有什么，也能找出物体的轮廓吗？先识别[手写数字](getting-started.zh-CN.md#read-the-results)或[几何图形](getting-started.zh-CN.md#try-resnet-50-without-imagenet)，再[给每个像素分类](experiments/image-understanding/unet_seg.zh-CN.md)。还可以[让 DINOv1 从没有标签的图片中学习](experiments/image-understanding/dinov1.zh-CN.md)，或[用 DeiT-S 识别 ImageNet 图片](experiments/image-understanding/vit_tp.zh-CN.md)。
- **图像生成**　[比较三种从噪声生成图片的方法](experiments/image-generation/sampling.zh-CN.md)，或[把标注图变成建筑照片](experiments/image-generation/pix2pix.zh-CN.md)。
- **视频生成**　模型能从四段短视频中学会一个动作吗？[微调 Wan 2.1](experiments/video-generation/wan21.zh-CN.md)，对比训练前后生成的视频。
- **三维视觉**　从几个角度拍下一个物体，能重建出它的立体形状吗？试试用[高斯点](experiments/3d-vision/gaussian_splat.zh-CN.md)或[三角网格](experiments/3d-vision/mesh_fit.zh-CN.md)表示物体，再从新角度观察它。
- **语言模型**　怎样让只会续写的模型学会回答问题？先[用 Tiny GPT 预测下一个字符](experiments/language-models/tiny_gpt.zh-CN.md)，再[从零训练小型语言模型 MiniMind 续写句子](experiments/language-models/minimind_pretrain.zh-CN.md)，[教它按要求回答问题](experiments/language-models/minimind.zh-CN.md)。试试[给算对的加法题加分](experiments/language-models/minimind_arithmetic.zh-CN.md)，或[教它调用工具把两个乘积相加](experiments/language-models/minimind_agent.zh-CN.md)。
- **视觉与语言**　[用 CLIP 根据文字找图](experiments/vision-language/clip.zh-CN.md)，[让 TinyVLM 看图回答问题](experiments/vision-language/tiny_vlm.zh-CN.md)，或[用一句话修改照片](experiments/vision-language/instruct_pix2pix.zh-CN.md)。
- **音频**　用[关键词检测（KWS）](experiments/audio/speech_commands.zh-CN.md)在洗碗声中听清口令，用[自动语音识别（ASR）](experiments/audio/asr.zh-CN.md)转写重复的词，再用[语音合成（TTS）](experiments/audio/tts.zh-CN.md)把文字读出来。
- **强化学习**　[用 DQN 训练小车保持杆子直立](experiments/reinforcement-learning/dqn.zh-CN.md)。再关掉经验回放，只从刚走过的 32 步中学习，小车还能坚持多久？

## 运行和编写实验

- [改一行代码重建小鸭](experiments/3d-vision/gaussian_splat.zh-CN.md#try-your-own-idea)，或[查看配置并加载保存的模型](getting-started.zh-CN.md#run-and-inspect-an-experiment)。
- [了解 MNIST 实验的结构](getting-started.zh-CN.md#how-it-works)，阅读[设计理念](philosophy.zh-CN.md)，或[查找模块和接口](modules.zh-CN.md)。
- 查看 [RTX 4080 上的图像生成训练成本](experiments/image-generation/sampling.zh-CN.md#training-cost-and-limits)和 [MiniMind 的显存用量](experiments/language-models/minimind.zh-CN.md#what-did-the-runs-cost)，或[为多卡、多机训练选择启动方式](running-modes.zh-CN.md#mode-matrix)。

[让编程助手使用 TinyExp](coding-agents.zh-CN.md#use-the-tinyexp-agent-skill) · [检查文档](coding-agents.zh-CN.md#documentation-checks-and-invariants)
