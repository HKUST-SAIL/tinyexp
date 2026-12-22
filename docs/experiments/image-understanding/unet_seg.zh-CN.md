# 用 U-Net 做语义分割

[单文件实验](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/image_understanding/unet_seg_exp.py) · [U-Net 论文](https://arxiv.org/abs/1505.04597)

**一根只有 3 像素宽的细条，分辨率连续减半两次后，还能找回它的边界吗？** 试着让 U-Net 给每个像素标上背景、圆盘或细条，再关掉跳跃连接，看看哪些像素容易分错。

**追踪一根 3 像素宽的细条。** 经过两次池化，粗网格相邻两点的间距相当于原图的 4 个像素。[看看两次 `join`](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/image_understanding/unet_seg_exp.py#L112-L123)，哪一次能传递原分辨率的细节？看对照图之前先猜：变化最大的是细条内部，还是[细条边界](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/image_understanding/unet_seg_exp.py#L125-L135)？下结论之前，再看看种子 44 的结果。

## 在 CPU 上跑两组对照

实验在本地生成数据，双线程 CPU 每组实测约 17 秒。

已装好 CPU 入门实验的环境就跳过第一行。[Linux 或 Windows 仅装 CPU 版](../../getting-started.zh-CN.md#cpu-only-pytorch) · [安装指南](../../getting-started.zh-CN.md#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.image_understanding.unet_seg_exp
```

再关掉跳跃连接，把第二次训练的结果单独保存：

```bash
python -m tinyexp.examples.image_understanding.unet_seg_exp model_cfg.skip=false exp_name=no_skip
```

打开 `output/unet_seg_exp/comparison.png` 和 `output/no_skip/comparison.png`。每张图依次展示输入、真值、预测和错分像素。下图把两次运行的前三张测试图放在一起。青色代表圆盘，黄色代表细条，最后两列用红色标出所有错分像素。

![第一行的下方横条在开启跳跃连接后恢复完整，第三行的竖条仍有一段被误判为圆盘](../../assets/unet-shapes.png)

先看第一行靠下的灰色横条。关闭跳跃连接时，模型把伸进圆盘的右端判成了圆盘。开启后，横条的右端恢复了。再看第三行，左上角的竖条紧贴圆盘，两组都没能完整分开它们。

## 跳跃连接传递了什么？

1. `shapes()` 在 48 × 48 的画布上交替画两个圆盘和两根细条。颜色随机，后画的图形覆盖前面的像素和标签。训练集固定 512 张（种子 2025），测试集固定 128 张（种子 2026）。
2. `UNet.forward()` 用两次最大池化把特征图从 48 × 48 缩到 24 × 24，再缩到 12 × 12。解码器逐级放大。每次放大后，`join()` 把编码器在同一分辨率下保留的特征拼到通道维上，供解码器定位边缘。
3. `model_cfg.skip=false` 把这两处特征换成等形状的零张量。两组都保留 118,627 个参数。相同种子下，初始权重、抽样顺序和更新次数相同。每步有放回地抽 8 张图，用逐像素交叉熵和 AdamW 训练，学习率 0.003，共 300 步。`exp_name` 只用来分开保存结果。

## 怎样读分数？

每类 **IoU** 把整个测试集中该类预测与真值的交集像素数除以并集像素数。**mIoU** 对各类 IoU 取平均，背景和细条权重相同。种子 42 下，开启跳跃连接后，背景、圆盘和细条的 IoU 分别从 98.89%、86.04%、69.84% 升到 100.00%、94.01%、84.35%。

**边界错误率**只统计真值中与上、下、左、右任一邻居类别不同的像素，边界两侧都算。**细条边界错误率**只看其中真值为细条的像素。表中箭头表示从关闭到开启跳跃连接。

| CPU 训练种子 | mIoU ↑ | 边界错误率 ↓ | 细条边界错误率 ↓ |
| ---: | ---: | ---: | ---: |
| 42 | 84.92% → 92.79% | 14.64% → 5.10% | 31.66% → 15.00% |
| 43 | 88.92% → 94.74% | 10.13% → 3.23% | 8.24% → 2.85% |
| 44 | 90.59% → 93.90% | 10.19% → 4.28% | 10.16% → 12.76% |

三个种子的整体边界错误率都降低了，细条边界只在两个种子上改善。种子 44 下，细条 IoU 从 82.06% 升到 86.79%，细条边界却错得更多。要复现这一行，给两条训练命令都加上 `seed=44`，并分别改用 `exp_name=shapes44` 和 `exp_name=no_skip44`。

每组的 `log.txt` 记录各类分数。用下面的命令重载 `last.ckpt` 重新评分和绘图，跳跃连接开关从检查点恢复。检查点仅用于评估。

```bash
python -m tinyexp.examples.image_understanding.unet_seg_exp mode=eval
python -m tinyexp.examples.image_understanding.unet_seg_exp mode=eval exp_name=no_skip
```

## 试试自己的想法

修改代码前，先[以可编辑方式安装源码](../../getting-started.zh-CN.md#from-source)。

**要描出细条，只留最高分辨率的跳跃连接够吗？** 在 `unet_seg_exp.py` 的 `UNet.forward` 里，把 `self.join(coarse, middle)` 改成 `self.join(coarse, torch.zeros_like(middle))`，保留 `fine` 这条连接。在默认 CPU 训练命令后加上 `exp_name=unet_fine`，保持跳跃连接开关开启，重新训练。

固定种子 42，训练 300 步后，细条边界错误率在关闭全部连接时为 **31.66%**，两条都开时为 **15.00%**，只留高分辨率连接时为 **12.30%**。再反过来试试：恢复中间那条连接，只把最后一次拼接的 `fine` 输入置零。哪个分辨率更重要？

<a id="segment-building-facades-on-one-gpu"></a>

## 在单卡上分割建筑立面

这里把 [pix2pix](../image-generation/pix2pix.zh-CN.md) 的任务反过来，从左半张照片预测右半张标注图中的 12 类像素。使用支持 CUDA 的 PyTorch。首次下载约 30 MB，已有数据时把 `work` 设为 `facades/` 的上级目录，跳过创建目录和下载两行。

```bash
work=/tmp/tinyexp-facades
mkdir -p "$work"
curl -fL https://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz | tar -xz -C "$work"
python -m tinyexp.examples.image_understanding.unet_seg_exp accelerator_cfg.accelerator=ddp dataloader_cfg.data_root="$work/facades" \
    train_cfg.steps=1500 exp_name=facades
python -m tinyexp.examples.image_understanding.unet_seg_exp accelerator_cfg.accelerator=ddp dataloader_cfg.data_root="$work/facades" \
    train_cfg.steps=1500 model_cfg.skip=false exp_name=facades_no_skip
python -m tinyexp.examples.image_understanding.unet_seg_exp accelerator_cfg.accelerator=ddp dataloader_cfg.data_root="$work/facades" \
    mode=eval exp_name=facades
```

按原划分用 `train/` 的 400 张图训练，在 `test/` 的 106 张图上评分。两半都缩到 128 × 128。标注用最近邻缩放，再按 RGB 距离匹配调色板中最近的颜色，得到[类别编号](https://vision.csi.miamioh.edu/data/CMP-dataset/label_names.txt)。JPEG 压缩会改变边缘颜色，边界评分也会受影响。

![两组都能辨认成排的窗户，但仍然漏掉了底层店铺和窗间立柱](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/unet-facades.png)

两组都找到了成排的窗户。图中开启跳跃连接后，窗户 IoU 达到 53.73%，立柱却只有 0.65%。两个种子的整体边界错误率都有所下降，改善幅度比合成图形小。

| Facades 训练种子 | mIoU（关 → 开） | 边界错误率（关 → 开） |
| ---: | ---: | ---: |
| 42 | 26.18% → 26.76% | 58.92% → 57.75% |
| 43 | 26.94% → 28.40% | 59.51% → 59.21% |

实测使用 Python 3.12.10、PyTorch 2.11.0+cu128、FP32、每批 8 张。种子 42 开启跳跃连接时，Intel Xeon Silver 4314 双线程跑合成图形用时 17.06 秒，峰值进程内存 948 MiB。单张 RTX 4080 跑 Facades 用时 28.81 秒，PyTorch 张量峰值显存 191 MiB。计时从启动到保存、评估和绘图结束，不含下载。种子 43 的两次单卡训练用 `nvidia-smi` 每 100 毫秒采样，测得进程峰值显存均为 512 MiB。

立面对照图由 [CMP Facade Database](https://cmp.felk.cvut.cz/~tylecr1/facade/) 的照片和标注缩放后加入预测及错分像素，沿用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。数据作者为 Radim Tyleček 和 Radim Šára，*Spatial Pattern Templates for Recognition of Objects with Regular Structure*，GCPR 2013。
