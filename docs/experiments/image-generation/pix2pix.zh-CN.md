# 用 pix2pix 把标注图变成建筑照片

如果只告诉模型窗户、墙壁和门分别在哪里，它能画出一栋楼吗？pix2pix 是一个把一类图像转换为另一类图像的模型。这里输入用不同颜色标记各个区域的 RGB 图，生成一张 256 × 256 的建筑立面照片。

![从左到右依次为建筑立面标注图、用公开权重生成的照片和真实照片](../../assets/pix2pix-label-to-photo.jpg)

上图使用 Facades 测试集的第一组图片。从左到右是**输入标注、模型生成的立面和真实照片**。在 [TinyExp 源码环境](../../getting-started.zh-CN.md#from-source)中可以[用 CPU 复现这张图](#reproduce-the-published-generator-output)，也可以[在一张显卡上训练自己的模型](#train-on-facades-one-gpu)。反过来，从照片预测每个像素的类别，可以试试 [U-Net 分割实验](../image-understanding/unet_seg.zh-CN.md#segment-building-facades-on-one-gpu)。

如果手头已有一张照片，想用一句话告诉模型怎么改，可以试试 [InstructPix2Pix](../vision-language/instruct_pix2pix.zh-CN.md)。

## 先用 CPU 离线试跑

用四对合成图片训练，再让保存下来的模型处理一张标注图。

```bash
export OMP_NUM_THREADS=1
python -m tinyexp.examples.image_generation.pix2pix_exp && python -m tinyexp.examples.image_generation.pix2pix_exp mode=edit
```

打开 `output/pix2pix_exp/comparison.png`，从左到右查看合成样本的输入标注、生成图片和目标图。

<a id="reproduce-the-published-generator-output"></a>

## 用公开权重复现建筑照片

下面的命令会下载 [Facades 数据集](https://cmp.felk.cvut.cz/~tylecr1/facade/)和公开的生成器权重（共约 250 MB），再用 CPU 处理第一张测试图，无需训练。

```bash
work=/tmp/tinyexp-facades
mkdir -p "$work"
curl -fL https://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz | tar -xz -C "$work"
curl -fL https://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/facades_label2photo.pth -o "$work/generator.pth"
OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.pix2pix_exp mode=edit exp_name=facades_pretrained \
    dataloader_cfg.data_root="$work/facades" edit_cfg.generator_path="$work/generator.pth"
```

结果保存在 `output/facades_pretrained/edited.png`。要用自己的标注图，请在最后一条命令末尾加上 `edit_cfg.label_path=/path/to/label.png`。

<a id="train-on-facades-one-gpu"></a>

## 在一张显卡上训练

复用刚才下载的数据，取全部 400 对训练图片，训练 200 轮。

```bash
python -m tinyexp.examples.image_generation.pix2pix_exp device=cuda exp_name=facades_train \
    dataloader_cfg.data_root=/tmp/tinyexp-facades/facades model_cfg.base_channels=64 train_cfg.epochs=200
```

想看自己训练的模型画出了什么，请在同一条命令末尾加上 `mode=edit` 再运行。程序会自动加载 `output/facades_train/last.ckpt`。
