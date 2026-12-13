# 用 CPU 学 3D Gaussian Splatting：24 张图，96 个高斯

[English](gaussian_splat.md) · [在 Colab 旋转相机](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/gaussian_splat.ipynb) · [查看 304 行 PyTorch 实验](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/gaussian_splat_exp.py)

换个角度看小鸭，直接找一张拍摄位置最近的训练图行不行？下面三列分别是随机初始化、训练 120 步和训练 720 步的场景。相机绕着它们转一圈，留意鸭嘴什么时候露出来，翅膀什么时候被身体挡住。

![同一条环绕路径下，初始场景是一团灰色，120 步出现轮廓，720 步能分辨鸭嘴和翅膀。](assets/gaussian-duck-orbit.gif)

## 先跑一次

在可写目录里运行以下两条命令。第一条安装依赖，第二条可以离线运行。无需 CUDA、预训练权重、额外数据集或编译渲染器。

```bash
python -m pip install "tinyexp[pytorch]>=0.2.3"
python -m tinyexp.examples.gaussian_splat_exp
```

打开 `output/gaussian_splat_exp/comparison.png`。每列是同一个测试视角，从上到下依次是**目标图、拍摄位置最近的训练图、模型渲染图**。

![四个测试视角，逐列比较目标、最近训练图和高斯重建结果。](assets/gaussian-splat-duck.png)

看第二列：中间那张图很清晰，但鸭嘴的朝向不对。下排虽然模糊，位置却更接近目标。四个测试视角合起来，直接复制最近训练图得到 **18.64 dB**，训练 720 步后得到 **22.46 dB**。这里的 PSNR 越高，说明像素误差越小，不代表已经恢复了精确的三维几何。

## 训练时，模型看到了什么？

这是全部 24 张训练图，每张 48×48 像素。[安装包](https://github.com/HKUST-SAIL/tinyexp/tree/dev/tinyexp/examples/assets/gaussian_duck)还给出了拍摄每张图时相机的位置、朝向和视场角。小鸭是合成场景，但训练器拿不到原始几何。另有四张测试图，只用于评估，不参与参数更新。

![全部 24 张训练图，包含正面、侧面和背面。](assets/gaussian-duck-inputs.png)

从这三个地方读代码：

1. [初始化](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/gaussian_splat_exp.py#L58-L65)。可以把每个高斯想成一个边缘渐淡的彩色椭球。位置 3 个数、旋转 4 个、尺寸 3 个、颜色 3 个、不透明度 1 个，共 **96 × 14 = 1,344 个可学习参数**。
2. [渲染](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/gaussian_splat_exp.py#L67-L115)。从相机看过去，椭球投影成椭圆。按从近到远的顺序混合颜色，前面的高斯越不透明，后面的颜色就越难看到。
3. [更新](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/gaussian_splat_exp.py#L263-L275)。每步随机选一个训练视角，有放回地抽取 512 个像素位置，计算预测颜色和真实颜色的平均绝对误差。Adam 根据梯度调整高斯，相机保持不变。

```python
prediction = model(views[index], width, height, cameras["focal"], pixels[batch])
loss = F.l1_loss(prediction, targets[index, batch])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

![相机固定时，右侧四个未见视角的渲染结果随训练逐渐成形。](assets/gaussian-splat-training.gif)

两段动画分别改变了一个条件：开头固定模型、转动相机；这里固定相机、更新模型。

## 多训练 600 步，有什么变化？

保持种子 42 和高斯数量不变。换个实验名，避免覆盖第一次的结果：

```bash
python -m tinyexp.examples.gaussian_splat_exp train_cfg.steps=120 exp_name=duck120
```

![上排训练 120 步，下排训练 720 步。](assets/gaussian-splat-steps.png)

| 四个测试视角 | 随机初始化 | 最近训练图 | 120 步 | 360 步 | 720 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB PSNR | 10.70 dB | 18.64 dB | 20.24 dB | 21.55 dB | 22.46 dB |

在 [Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/gaussian_splat.ipynb) 选择「全部运行」。把 `steps` 调到 360，重新运行试验单元格。再把 `angle` 调到 90，只运行最后一个单元格。此时转动的是相机，不会重新训练。角度 0 对应第一张测试图，额外渲染的角度不计入上表。

同一台 Intel Xeon Silver 4314 上使用单线程、Python 3.12.10 和 TinyExp 0.2.3，默认 720 步的两次独立记录如下。耗时包括 Python 启动、训练、评估和导出，不含安装。内存为进程峰值 RSS，并非最低配置要求。

| PyTorch | 耗时 | 峰值内存 |
| --- | ---: | ---: |
| 2.11.0+cpu | 9.36 秒 | 375 MiB |
| 2.15.0 | 9.65 秒 | 883 MiB |

## 把场景带走

在 `output/gaussian_splat_exp/` 里，`scene.ply` 可以用 [SuperSplat](https://superspl.at/editor) 打开。它保存的是高斯，不是三角网格。`last.ckpt` 保存模型和相机，运行 `python -m tinyexp.examples.gaussian_splat_exp mode=render` 可以重新生成 `render.png`。

这个教学实现固定高斯数量，颜色不随视角变化，没有原论文的自适应增密。要换自己的照片，需要先标定相机，不能只把照片放进文件夹。继续看[相机格式](gaussian_splat.md#your-own-cameras-or-images)、[高分辨率 GPU 对照](gaussian_splat.md#higher-quality-on-one-gpu)和[与 gsplat 的数值校验](gaussian_splat.md#what-matches-upstream)。
