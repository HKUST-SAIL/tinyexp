---
html_title: 用 CPU 学 3D Gaussian Splatting：从 24 张图重建小鸭
description: 用 PyTorch 训练 96 个高斯，比较训练 120 步和 720 步后的鸭嘴。再换到四个没见过的视角，看看模型能否胜过最近的一张训练图。
---

# 用 CPU 学 3D Gaussian Splatting：24 张图，96 个高斯

[在 Colab 旋转相机](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb) · [查看单文件 PyTorch 训练代码](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py)

换个角度看小鸭，直接找一张拍摄位置最近的训练图行不行？下面三列分别是随机初始化、训练 120 步和训练 720 步的场景。相机绕着它们转一圈，留意鸭嘴什么时候露出来，翅膀什么时候被身体挡住。

![同一条环绕路径下，初始场景是一团灰色，120 步出现轮廓，720 步能分辨鸭嘴和翅膀。](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/b154d9aec235c0433dbc40deba5e5acf733bab21/docs/gaussian-duck-orbit.webp)

<a id="run-offline-on-cpu"></a>

## 先跑一次

在可写目录里运行以下两条命令。照片和相机位姿已随包提供，安装后就能离线训练，无需 CUDA 或预训练权重。

已装好 CPU 入门实验的环境？跳过第一行即可。首次安装可参考 [Linux 或 Windows 仅装 CPU 版](../../getting-started.zh-CN.md#cpu-only-pytorch)或[安装指南](../../getting-started.zh-CN.md#from-pypi)。

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

打开 `output/gaussian_splat_exp/comparison.png`。每列是同一个测试视角，从上到下依次是**目标图、拍摄位置最近的训练图、模型渲染图**。

![四个测试视角，逐列比较目标、最近训练图和高斯重建结果。](../../assets/gaussian-splat-duck.png)

看第二列：中间那张图很清晰，但鸭嘴的朝向不对。下排虽然模糊，位置却更接近目标。四个测试视角合起来，直接复制最近训练图得到 **18.64 dB**，训练 720 步后得到 **22.46 dB**。这里的 PSNR 越高，说明像素误差越小，不代表已经恢复了精确的三维几何。

## 训练时，模型看到了什么？

这是全部 24 张训练图，每张 48×48 像素。[安装包](https://github.com/HKUST-SAIL/tinyexp/tree/dev/tinyexp/examples/assets/gaussian_duck)还给出了拍摄每张图时相机的位置、朝向和视场角。小鸭是合成场景，但训练器拿不到原始几何。另有四张测试图，只用于评估，不参与参数更新。

![全部 24 张训练图，包含正面、侧面和背面。](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-duck-inputs.png)

从这三个地方读代码：

1. [初始化](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py#L63-L70)。可以把每个高斯想成一个边缘渐淡的彩色椭球。位置 3 个数、旋转 4 个、尺寸 3 个、颜色 3 个、不透明度 1 个，共 **96 × 14 = 1,344 个可学习参数**。
2. [渲染](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py#L72-L120)。从相机看过去，椭球投影成椭圆。按从近到远的顺序混合颜色，前面的高斯越不透明，后面的颜色就越难看到。
3. [更新](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py#L268-L280)。每步随机选一个训练视角，有放回地抽取 512 个像素位置，计算预测颜色和真实颜色的平均绝对误差。Adam 根据梯度调整高斯，相机保持不变。

```python
prediction = model(views[index], width, height, cameras["focal"], pixels[batch])
loss = F.l1_loss(prediction, targets[index, batch])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

![相机固定时，右侧四个未见视角的渲染结果随训练逐渐成形。](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-training.webp)

两段动画分别改变了一个条件：开头固定模型、转动相机；这里固定相机、更新模型。

<a id="compare-120-and-720-steps"></a>

## 多训练 600 步，有什么变化？

**跟踪鸭嘴上的一个像素。** 假设两个高斯在这里重叠，不透明度都是 0.6。[前面的高斯贡献 60%](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py#L110-L120)，后面的只能分到剩余部分的 60%，也就是 24%。白色背景占最后的 16%。如果前后顺序互换，哪种颜色会占上风？转动相机，找一个鸭嘴与身体重叠的角度。

保持种子 42 和高斯数量不变。换个实验名，避免覆盖第一次的结果：

```bash
python -m tinyexp.examples.vision_3d.gaussian_splat_exp train_cfg.steps=120 exp_name=duck120
```

![上排训练 120 步，下排训练 720 步。](../../assets/gaussian-splat-steps.png)

| 四个测试视角 | 随机初始化 | 最近训练图 | 120 步 | 360 步 | 720 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB PSNR | 10.70 dB | 18.64 dB | 20.24 dB | 21.55 dB | 22.46 dB |

在 [Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb) 选择「全部运行」。把 `steps` 调到 360，重新运行试验单元格。再把 `angle` 调到 90，只运行最后一个单元格。此时转动的是相机，不会重新训练。角度 0 对应第一张测试图，额外渲染的角度不计入上表。

同一台 Intel Xeon Silver 4314 上使用单线程、Python 3.12.10 和 TinyExp 0.2.3，默认 720 步的两次独立记录如下。耗时包括 Python 启动、训练、评估和导出，不含安装。内存为进程峰值 RSS，并非最低配置要求。

| PyTorch | 耗时 | 峰值内存 |
| --- | ---: | ---: |
| 2.11.0+cpu | 9.36 秒 | 375 MiB |
| 2.15.0 | 9.65 秒 | 883 MiB |

<a id="try-your-own-idea"></a>

## 试试自己的想法

**高斯点小一点，鸭嘴会更清晰吗？** [以可编辑方式安装源码](../../getting-started.zh-CN.md#from-source)，打开 `tinyexp/examples/vision_3d/gaussian_splat_exp.py`。在 `GaussianScene.__init__` 里，把 `self.log_scales` 的 `math.log(0.12)` 改成 `math.log(0.06)`。这样只把初始尺寸减半，训练时高斯点仍能变大。在原来的 CPU 训练命令后加上 `exp_name=duck_small`，重新训练。

固定种子 42、96 个高斯点和 720 步训练，四个新视角的 RGB PSNR 从 **22.46 升到 22.81 dB**。这个分数衡量整张图。对比两份 `comparison.png` 第二列的鸭嘴，你能看出好在哪里吗？

## 把场景带走

在 `output/gaussian_splat_exp/` 里，`scene.ply` 可以用 [SuperSplat](https://superspl.at/editor) 打开。它保存的是高斯，不是三角网格。`last.ckpt` 保存模型和相机，运行 `python -m tinyexp.examples.vision_3d.gaussian_splat_exp mode=render` 可以重新生成 `render.png`。

下面可以试试[更换相机或照片](#your-own-cameras-or-images)，也可以看看[单卡高分辨率实验](#higher-quality-on-one-gpu)和[与 gsplat 的数值对照](#what-matches-upstream)。

<a id="your-own-cameras-or-images"></a>

## 换一个观察角度，或使用自己的照片

在训练小鸭的目录里运行下面的命令，把相机从 4 个测试视角换成 24 个训练视角。第一行从已安装的包中查找相机文件。

```bash
duck_assets=$(python -c 'from importlib.resources import files; print(files("tinyexp.examples") / "assets/gaussian_duck")')
python -m tinyexp.examples.vision_3d.gaussian_splat_exp mode=render "render_cfg.camera_path='$duck_assets/transforms_train.json'"
```

打开 `output/gaussian_splat_exp/render.png` 查看结果。想沿自己的路线观察小鸭，可以换成自己的 JSON 文件。文件需要水平视场角 `camera_angle_x` 和一个 `frames` 列表，每一帧用 `transform_matrix` 指定相机的位置和朝向。渲染时使用检查点中保存的测试图尺寸，无需提供图片路径。

如果要改用自己的照片训练，先标定相机，确定每张照片拍摄时的位置和朝向。将 `scene_cfg.data_root` 指向包含 `transforms_train.json` 和 `transforms_test.json` 的目录。

- 每帧还需提供相对于该目录的 `file_path`，省略扩展名时默认使用 `.png`。训练集和测试集要使用不同的照片和相机位姿。
- 使用主点居中、像素为正方形的针孔相机。水平视场角用弧度表示。矩阵采用 OpenGL **从相机到世界**的刚体变换，+X 向右，+Y 向上，−Z 向前。
- 同一组照片的尺寸要一致。带透明通道的图片会合成到白色背景上，`scene_cfg.image_size` 限制最长边。初始高斯中心均匀分布在 `[-0.6, 0.6]³` 内，请把物体放在世界原点附近，大小约为一个单位。

<a id="higher-quality-on-one-gpu"></a>

## 用一张显卡重建更清晰的小鸭

只调大 `scene_cfg.image_size` 无法增加原图的细节。在源码仓库中，先从场景重新生成 96 张 256 × 256 的训练图，覆盖 4 个仰角，采用两倍超采样。4 个测试视角和 CPU 实验相同。第一条命令需要一个新目录，已经生成过场景时可跳过。

```bash
OPENBLAS_NUM_THREADS=1 python scripts/render_gaussian_duck.py output/duck256
python -m tinyexp.examples.vision_3d.gaussian_splat_exp device=cuda exp_name=duck256_detail \
    scene_cfg.data_root=output/duck256 scene_cfg.image_size=256 \
    train_cfg.num_gaussians=1536 train_cfg.steps=12000 train_cfg.pixels_per_step=1024
python -m tinyexp.examples.vision_3d.gaussian_splat_exp mode=render device=cuda exp_name=duck256_detail
```

打开 `output/duck256_detail/comparison.png` 对比目标图、最近的训练照片和重建结果。也可以在查看器中打开 `scene.ply`。

![四个测试视角下的目标图、CPU 模型重新渲染的图片和单卡训练结果](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-duck-gpu.png)

中间一行用原来 96 个高斯的 CPU 检查点重新渲染到 256 × 256。为了看清小鸭本身的重建质量，表中还单独统计了目标图中透明度通道值大于 0.5 的前景像素，排除大片白色背景的影响。

| 训练设置（种子 42） | 训练图 | 高斯数量 / 更新次数 | 全图 PSNR | 前景 PSNR | 耗时 |
| --- | --- | --- | ---: | ---: | ---: |
| CPU | 24 张，边长 48 | 96 / 720 | 22.41 dB | 16.57 dB | — |
| 单张 H100，短训练 | 96 张，边长 256 | 768 / 4,400 | 28.24 dB | 23.64 dB | 30 秒 |
| 单张 H100，完整训练 | 96 张，边长 256 | 1,536 / 12,000 | **29.65 dB** | **24.94 dB** | 68 秒 |

耗时包含训练、保存检查点、导出 PLY 和评估，排除生成输入和启动任务的时间。使用 PyTorch 2.7.1+cu126，两次单卡实验的张量峰值显存分别为 183 和 231 MiB。直接复制 96 张训练图中视角最接近的一张，全图得分为 22.51 dB。

<a id="what-matches-upstream"></a>

## 和 gsplat 的计算结果相差多少？

这个教学版[三维高斯泼溅](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)固定高斯数量，从采样像素学习中心、各方向的尺度、旋转、颜色和不透明度。颜色不随视角变化。原论文的自适应增密、高阶球谐函数和分块 CUDA 渲染器都不在本次对照范围内。

[CPU 测试](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tests/examples/test_gaussian_splat_exp.py)使用相同的 7 个各向异性高斯、3 台相机和目标颜色，两边各用 Adam 更新 3 次。参考图由 [gsplat v1.5.3 的投影函数](https://github.com/nerfstudio-project/gsplat/blob/937e29912570c372bed6747a5c9bf85fed877bae/gsplat/cuda/_torch_impl.py)和 [v0.1.11 的 CPU 光栅化器](https://github.com/nerfstudio-project/gsplat/blob/2ddee2a7d62d079dc2e169b5aca86c795db9753e/gsplat/_torch_impl.py)独立生成。后者的输入中心平移半个像素，以对齐两个版本的坐标约定。

| 三步中的对照项（FP32） | 最大绝对差 |
| --- | ---: |
| 投影中心 / 逆协方差矩阵 | `4.77e-7` / `3.58e-7` |
| 渲染颜色 / L1 损失 | `2.98e-7` / `5.96e-8` |
| 五组参数的梯度 / Adam 更新后的参数 | `2.98e-8` / `1.19e-7` |

用训练好的 96 个高斯重建 4 张 48 × 48 测试图，在 `[0, 1]` 范围内，所有像素和颜色通道的最大绝对差为 `1.67e-6`。导出的 PLY 和 [gsplat v1.5.3 导出器](https://github.com/nerfstudio-project/gsplat/blob/937e29912570c372bed6747a5c9bf85fed877bae/gsplat/exporter.py)的结果逐字节一致。PlayCanvas SplatTransform 3.13.1 能导入全部 96 个高斯。

对上面训练 12,000 步的模型，每个测试视角固定抽取 40 个前景和 8 个背景像素。在这 192 个像素上，CUDA 渲染和 gsplat CPU 参考结果的颜色最大绝对差为 `9.54e-7`。两份 PLY 的文件头相同，浮点数最大绝对差为 `4.77e-7`。

离线测试默认读取预先保存的上游张量。要直接与上游源码比较，可下载以下三个文件。测试会先核验 SHA-256，再运行参考函数。

```bash
export GSPLAT_REFERENCE_DIR="$(mktemp -d)"
base=https://raw.githubusercontent.com/nerfstudio-project/gsplat
v153=937e29912570c372bed6747a5c9bf85fed877bae
v0111=2ddee2a7d62d079dc2e169b5aca86c795db9753e
curl -fsSL "$base/$v153/gsplat/cuda/_torch_impl.py" -o "$GSPLAT_REFERENCE_DIR/projection.py"
curl -fsSL "$base/$v0111/gsplat/_torch_impl.py" -o "$GSPLAT_REFERENCE_DIR/legacy_raster.py"
curl -fsSL "$base/$v153/gsplat/exporter.py" -o "$GSPLAT_REFERENCE_DIR/exporter.py"
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q -rP tests/examples/test_gaussian_splat_exp.py
```
