# Semantic segmentation with U-Net

[Single-file experiment](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/image_understanding/unet_seg_exp.py) · [U-Net paper](https://arxiv.org/abs/1505.04597)

**Can a network trace a three-pixel-wide bar after halving the resolution twice?** Train a U-Net to label every pixel as background, disk or bar. Then switch off its skip connections and look for the pixels it misses.

**Follow a three-pixel bar.** After two rounds of pooling, four input pixels span one coarse grid interval. [Follow the two calls to `join`](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/image_understanding/unet_seg_exp.py#L112-L123): which can pass details at the original resolution? Before comparing the images, predict whether the biggest change will be inside the bar or [along its boundary](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/image_understanding/unet_seg_exp.py#L125-L135). Check seed 44 before generalizing.

## Run both models on CPU

The experiment draws its own data offline and took about 17 seconds per run on two CPU threads.

Already set up the CPU lab? Skip the first line. [CPU-only setup for Linux or Windows](../../getting-started.md#cpu-only-pytorch) · [Installation guide](../../getting-started.md#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.image_understanding.unet_seg_exp
```

Now disable skip connections and save the second run separately:

```bash
python -m tinyexp.examples.image_understanding.unet_seg_exp model_cfg.skip=false exp_name=no_skip
```

Open `output/unet_seg_exp/comparison.png` and `output/no_skip/comparison.png`. Each shows the input, ground truth, prediction and mistakes. The figure below combines the first three test images from both runs. Disks are teal and bars are yellow. Red marks all misclassified pixels in the last two columns.

![Skip connections recover the lower bar in the first row but still miss part of the vertical bar in the third row.](../../assets/unet-shapes.png)

Follow the lower gray bar in the first row. Without skips, the model labels the right end of the bar as part of the disk. With skips, it recovers the full bar. Now look at the vertical bar touching the upper disk in the third row. Both models miss part of it.

## What passes through a skip connection?

1. `shapes()` alternates two disks and two bars on a 48 × 48 canvas. Colors are random. Each new shape covers both the pixels and the labels underneath it. The 512 training images (seed 2025) and 128 test images (seed 2026) stay fixed.
2. `UNet.forward()` applies max pooling twice, taking the feature maps from 48 × 48 to 24 × 24 to 12 × 12. The decoder upsamples one level at a time. At each level, `join()` appends the encoder channels at the matching resolution so the decoder can use fine detail to locate edges.
3. `model_cfg.skip=false` replaces those encoder features with zeros of the same shape. Both models have 118,627 parameters. At the same seed they start with identical weights and see the same batches in the same order. Each run takes 300 AdamW steps at a learning rate of 0.003, sampling eight images with replacement per step and minimizing pixelwise cross-entropy. `exp_name` keeps the outputs separate.

## Read the scores

For each class, **IoU** divides the number of pixels in the intersection of prediction and ground truth by the number in their union, pooled across the test set. **mIoU** averages the class scores, giving the bar as much weight as the background. At seed 42, adding skips raised background, disk and bar IoU from 98.89%, 86.04% and 69.84% to 100.00%, 94.01% and 84.35%.

A **boundary pixel** has a different ground-truth class from at least one neighbor above, below, left or right. This includes both sides of the boundary. **Boundary error** is the fraction of these pixels the model misclassifies. **Bar boundary error** uses only boundary pixels labeled as bars in the ground truth. Each arrow goes from skips off to skips on.

| CPU training seed | mIoU ↑ | Boundary error ↓ | Bar boundary error ↓ |
| ---: | ---: | ---: | ---: |
| 42 | 84.92% → 92.79% | 14.64% → 5.10% | 31.66% → 15.00% |
| 43 | 88.92% → 94.74% | 10.13% → 3.23% | 8.24% → 2.85% |
| 44 | 90.59% → 93.90% | 10.19% → 4.28% | 10.16% → 12.76% |

Overall boundary error fell at all three seeds. Bar boundary error fell at two. At seed 44, bar IoU rose from 82.06% to 86.79% even as the model missed more bar boundary pixels. To reproduce that row, add `seed=44` to both training commands and use `exp_name=shapes44` and `exp_name=no_skip44` respectively.

Each run records per-class scores in `log.txt`. These commands reload `last.ckpt`, including the skip setting, to score the model and redraw the figure. The checkpoint is for evaluation only.

```bash
python -m tinyexp.examples.image_understanding.unet_seg_exp mode=eval
python -m tinyexp.examples.image_understanding.unet_seg_exp mode=eval exp_name=no_skip
```

## Try your own idea

[Install the editable source](../../getting-started.md#from-source) before changing the code.

**Is the finest skip connection enough for thin bars?** In `UNet.forward` in `unet_seg_exp.py`, replace `self.join(coarse, middle)` with `self.join(coarse, torch.zeros_like(middle))`. Leave the `fine` skip intact. Repeat the default CPU run with `exp_name=unet_fine` and skips enabled.

At seed 42 after 300 steps, bar boundary error was **31.66%** without skips, **15.00%** with both and **12.30%** with just the fine skip. Try the opposite: restore the middle skip and zero only the `fine` input to the last join. Which resolution matters more?

## Segment building facades on one GPU

Reverse the [pix2pix](../image-generation/pix2pix.md) task. Given the photo on the left of each pair, predict the 12 classes in the label map on the right. Use a CUDA build of PyTorch. The download is about 30 MB. If you already have the data, set `work` to the parent of `facades/` and skip the `mkdir` and `curl` lines.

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

The experiment uses all 400 images in `train/` and scores all 106 images in `test/`. It resizes both halves to 128 × 128, using nearest-neighbor sampling for the label map. Each label pixel gets the [class ID](https://vision.csi.miamioh.edu/data/CMP-dataset/label_names.txt) of the closest palette color in RGB space. JPEG compression can shift colors at edges and affect boundary scores.

![Both models identify rows of windows but miss many ground-floor shops and pillars between windows.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/unet-facades.png)

Both models picked out rows of windows. With skips at seed 42, window IoU reached 53.73% but pillar IoU was only 0.65%. Boundary error fell at both seeds, by much less than on synthetic shapes.

| Facades training seed | mIoU (off → on) | Boundary error (off → on) |
| ---: | ---: | ---: |
| 42 | 26.18% → 26.76% | 58.92% → 57.75% |
| 43 | 26.94% → 28.40% | 59.51% → 59.21% |

We used Python 3.12.10, PyTorch 2.11.0+cu128, FP32 and batches of eight. With skips at seed 42, shapes took 17.06 seconds on two Intel Xeon Silver 4314 threads with 948 MiB peak RSS. Facades took 28.81 seconds on one RTX 4080 with 191 MiB peak CUDA tensor allocation. Times include startup, training, saving, evaluation and rendering. Downloads are excluded. At seed 43, `nvidia-smi` sampled GPU memory every 100 ms and recorded a process peak of 512 MiB for both runs.

The Facades figure adapts photos and labels from the [CMP Facade Database](https://cmp.felk.cvut.cz/~tylecr1/facade/) by resizing them and adding predictions and error maps. It is shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Radim Tyleček and Radim Šára, *Spatial Pattern Templates for Recognition of Objects with Regular Structure*, GCPR 2013.
