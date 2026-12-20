# 从 1,000 步到 1 步：生成一张图，少算了什么？

[在 Colab 直接生成图片](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb) · [Hugging Face 权重](https://huggingface.co/zengarden/tinyexp-cifar10)

在 Colab 选择「运行时 → 全部运行」。默认用 CPU 即可，不用训练或下载数据集。在 **Generate images** 中固定种子、改变步数，只需重新运行这个单元格。勾选 `include_ddpm` 可以加入较慢的 1,000 步采样。

先看最右边的两列。**同一份 Improved MeanFlow（iMF）权重，从同一批噪声出发，只改变采样步数。** 一步已经能看出飞机的轮廓，但天空里还有不少杂色。多走四步，机翼和背景分得更开。再看最下面一行，卡车的车身也更容易辨认。

![从左到右是 DDPM 1,000 步、Flow Matching 32 步、iMF 5 步和 1 步，每组每类四张。](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/cifar10-sampling.png)

我们重新训练了三个模型，图中是本轮四组采样的全部 160 张图片。每行对应一个类别，每组四张，原图为 32×32 像素，放大时没有平滑处理。已核对四组的初始噪声张量完全相同。DDPM 在后续去噪时还会引入随机噪声。

![从同一批噪声出发，四种采样设置分别生成飞机、汽车、狗、轮船和卡车。](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/b154d9aec235c0433dbc40deba5e5acf733bab21/docs/cifar10-trajectory.webp)

动图对齐的是**已完成步数占比，不是真实耗时**。每列取该类别的第一张样本，单独运行采样器记录真实状态，不插帧。最后一行的一步 iMF 直接从噪声跳到结果，中间没有其他状态。动图的颜色有限，细节请看上面的 PNG。

## 从 1,000 步减到 32 步，实际快了多少？

采样一步，就是把当前图像更新一次。更新前，模型可能要算不止一次。比如想生成汽车，可以分别问模型“指定汽车时该怎么画”和“不指定类别时该怎么画”，再放大两次预测的差异。这就是这里使用的无分类器引导（CFG）。

| 方法 | 采样步数 | 引导强度 | 模型前向次数 | 40 张耗时中位数 | 采样峰值显存分配 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DDPM](ddpm.zh-CN.md#reproduce-training-and-sampling) | 1,000 | 3 | 2,000 | 5,010 毫秒 | 115.5 MiB |
| [Flow Matching](flow_matching.zh-CN.md#reproduce-the-full-run) | 32 | 3 | 64 | 159.74 毫秒 | 115.1 MiB |
| [iMF](meanflow.zh-CN.md#reproduce-the-full-run) | 5 | 4.25 | 5 | 13.42 毫秒 | 37.6 MiB |
| iMF | 1 | 4.25 | 1 | 2.71 毫秒 | 36.7 MiB |

前两行用了相同结构的 U-Net，每步各算两次。预热后，**Flow Matching 生成这批图片的速度约为 DDPM 的 31.4 倍**。iMF 把引导强度作为输入，每步只算一次。同一份 iMF 权重用一步比五步快约 4.9 倍，但图中杂色也更多。想看相同引导强度下的结果，可以[对比 CFG 4.25 的 Flow Matching 与 iMF](meanflow.zh-CN.md#cifar-10-results)。

测速使用单张 RTX 4080 和 PyTorch 2.11.0+cu128。每组独立启动进程，固定种子 42，先预热两批，再测五批。每次调用 `sample_images` 前后同步 CUDA。表中取五次耗时中位数和最高的峰值分配显存（含模型权重），不计模型加载、回传 CPU、动画取帧和 PNG 编码。原教程记录的是含回传的首次采样，两种计时口径不能混用。

## 一步生成，能直接把步数改成 1 吗？

可以改，但改完并不会得到一个专门学过“一步走完全程”的模型。关键在于训练时要求网络预测什么。下面用 `x` 表示干净图片，`eps` 表示高斯噪声，代码省略了采样时间、类别等细节。

```python
# DDPM 预测噪声。
z = alpha_bar.sqrt() * x + (1 - alpha_bar).sqrt() * eps
loss = mse(prediction, eps)

# 流匹配预测当前时刻的速度。
z = (1 - t) * eps + t * x
loss = mse(prediction, x - eps)

# iMF 同时学习一段时间内的平均速度和当前时刻的速度。
z = (1 - t) * x + t * eps
estimate = average + (t - r) * derivative.detach()
loss = adaptive_l2(estimate - target) + adaptive_l2(instant - target)
```

- [DDPM](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/ddpm_exp.py#L117-L149) 学习预测混入图片的噪声。采样时沿着训练设定的噪声日程逐步还原图片。
- [Flow Matching](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/flow_matching_exp.py#L33-L52) 学习当前位置的速度。欧拉积分每走一步就重新估计方向；只走一步，相当于用起点的方向走完全程。
- [iMF](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/meanflow/meanflow_exp.py#L126-L172) 还学习从 `t` 到 `r` 整段的平均速度。它的时间方向与上面的 Flow Matching 相反，`target` 在 `eps - x` 上加入引导修正，`derivative` 是沿瞬时速度方向计算的导数。采样时可以直接预测整个区间的平均速度。

## 亲手试一次：跑到第 5 步，等于只用 5 步生成吗？

![Flow Matching 在内置几何图上从噪声生成圆、十字、菱形、正方形和三角形。](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/b154d9aec235c0433dbc40deba5e5acf733bab21/docs/flow-shapes-trajectory.webp)

这段动图记录了一次 32 步采样的起点和每次更新。**第 5 次更新只走完了 5/32 的路；独立跑 5 步，每步走 1/5，最后已经走完全程。**

[打开 Notebook](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/flow_matching.ipynb)，用 CPU 在五张内置几何图上训练 1,200 次。固定权重、噪声和类别，分别跑 1、5、32 步，还可以加上 8 步看看变化。这是帮助理解采样的独立小实验，不是开头的 CIFAR-10 模型。

<a id="training-cost-and-limits"></a>

## 训练成本和比较边界

三组都用 CIFAR-10 的 50,000 张训练图、200 轮、批大小 128、78,200 次参数更新。训练与采样种子均为 42，训练中随机丢弃 10% 的类别条件，采样使用最终的指数移动平均权重（衰减率 0.995）。相同种子不能保证不同网络的训练批次顺序也相同。

| 训练配置 | 参数量 | AdamW 学习率 | 单张 RTX 4080 训练耗时 | 训练峰值显存分配 |
| --- | ---: | ---: | ---: | ---: |
| [DDPM U-Net](ddpm.zh-CN.md#cifar-10-results) | 3,711,299 | 0.0003 | 41 分 48 秒 | 1,090.3 MiB |
| [Flow Matching U-Net](flow_matching.zh-CN.md#training-and-held-out-error) | 3,711,299 | 0.0003 | 43 分 10 秒 | 1,090.3 MiB |
| [iMF DiT](meanflow.zh-CN.md#training-and-held-out-error) | 1,314,400 | 0.0001 | 78 分 19 秒 | 1,008.5 MiB |

训练计时包含写入检查点，不含初始化和数据下载。重新加载本次导出的 EMA 权重后，四组 PNG 都能逐字节复现。与旧教程对比，两组 iMF 图片完全一致，DDPM 和 Flow Matching 存在少量像素差异。固定种子并不保证重训结果逐像素相同。

前两组共用训练循环。iMF 换了骨干网络、学习率、梯度裁剪和权重衰减。它的参数更少，训练时间却更长。相同更新次数不等于相同计算成本。

**还没有 FID 结果。** 这些数据可以回答各配置跑了多久、调用几次模型，不能给出同等画质下的速度排名。三种方法预测的目标不同，训练损失也不能直接横比。采样表中的方法名链接到各自的完整复现命令。

<a id="sample-from-ema-weights"></a>

## 用 EMA 权重直接采样

从 [Hugging Face 固定版本](https://huggingface.co/zengarden/tinyexp-cifar10/tree/3fa1298ae6db4d50806bdc3a169fe697f7529c96)下载三份 `.ckpt` 和 `SHA256SUMS`。使用[从源码安装的 TinyExp](../../getting-started.zh-CN.md#from-source) 和支持 CUDA 的 PyTorch，在下载目录中先核验文件，再运行四组采样命令。三份 EMA 文件只用于推理，不能恢复训练。原始训练检查点也支持 `mode=sample`。

```bash
sha256sum -c SHA256SUMS
python -m tinyexp.examples.image_generation.ddpm_exp mode=sample device=cuda resume_from=ddpm-ema.ckpt
python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample device=cuda resume_from=flow_matching-ema.ckpt
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda resume_from=meanflow-ema.ckpt sample_cfg.steps=5 sample_cfg.filename=imf-5.png
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda resume_from=meanflow-ema.ckpt sample_cfg.steps=1 sample_cfg.filename=imf-1.png
```

在 `output/ddpm_exp/`、`output/flow_matching_exp/` 和 `output/meanflow_exp/` 中查看图片。这几条命令只生成图片。测试机上四张 PNG 与测速时生成的文件逐字节相同。

<a id="optional-fid-50k"></a>

## 可选：评测 FID-50K

训练、采样和运行 Notebook 都不需要 FID。只有[评测脚本](https://github.com/HKUST-SAIL/tinyexp/blob/dev/scripts/evaluate_cifar10_fid.py)需要额外安装 [Clean-FID](https://github.com/GaParmar/clean-fid) 和 SciPy，首次还会下载约 128 MB 的 Inception 权重和 CIFAR-10 训练集参考统计。

在仓库根目录激活安装了 `tinyexp[pytorch]` 和 `requests` 的环境。将 `WEIGHTS` 设为上面已核验的 EMA 文件所在目录。下面把评测依赖安装到临时目录。Clean-FID 0.1.35 调用 `sqrtm` 时会传入 `disp` 参数，所以使用低于 1.18 的 SciPy。安装后，从最后四条命令中**选一条**运行。四组全部跑完需生成 20 万张图，其中 DDPM 最耗时。

```bash
WEIGHTS=/path/to/verified/ema/files
FID_DEPS=$(mktemp -d)
uv pip install --target "$FID_DEPS" --no-deps 'clean-fid==0.1.35' 'scipy<1.18'
PYTHONPATH="$FID_DEPS" python -m scripts.evaluate_cifar10_fid ddpm "$WEIGHTS/ddpm-ema.ckpt"
PYTHONPATH="$FID_DEPS" python -m scripts.evaluate_cifar10_fid flow_matching "$WEIGHTS/flow_matching-ema.ckpt"
PYTHONPATH="$FID_DEPS" python -m scripts.evaluate_cifar10_fid imf-5 "$WEIGHTS/meanflow-ema.ckpt"
PYTHONPATH="$FID_DEPS" python -m scripts.evaluate_cifar10_fid imf-1 "$WEIGHTS/meanflow-ema.ckpt"
```

每组使用最终 EMA 权重和种子 42，按表中的引导强度采样。每批 50 张，每类 5 张，共 1,000 批。脚本直接将单张 8 位 RGB 图像送入 Clean-FID，不写出海量 PNG。比较时应固定 `clean` 预处理、`train` 参考集和样本数。FID 越低，说明两组图像在特征空间的分布越接近，不代表每张图都符合指定类别。
