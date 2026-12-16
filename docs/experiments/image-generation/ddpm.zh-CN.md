# 用 DDPM 从噪声中逐步生成图片

[CIFAR-10 数据集](https://cave.cs.toronto.edu/kriz/cifar.html) · [参考实现](https://github.com/dome272/Diffusion-Models-pytorch#conditional-model)

给一张汽车照片加上随机噪声，模型能猜出加进去的噪声吗？去噪扩散概率模型（DDPM）在训练时反复练习这个任务。生成图片时，从一片随机噪声出发，告诉它想画的类别，再一步步去噪。

<a id="full-cifar-10-experiment"></a>

## 类别提示有多大作用？

| CFG 1，使用给定类别，3.34 秒 | CFG 3，加强类别引导，6.50 秒 |
| --- | --- |
| ![使用类别条件生成的 40 张图片](../../assets/ddpm-cifar10-cfg1.png) | ![加强类别引导后生成的 40 张图片](../../assets/ddpm-cifar10-cfg3.png) |

每行是同一类别的四张图片，第一行是飞机，最后一行是卡车。先看两张图第二行的汽车，再比较飞机和马的轮廓。右侧加强引导后轮廓更清楚，但仍有些图片模糊。还可以[和 32 步流匹配、一步 MeanFlow 对比](sampling.zh-CN.md)。

两组使用相同的初始噪声和训练结束时的指数移动平均权重（EMA），都去噪 1,000 步。上方时间是单张 RTX 4080 生成 40 张图的耗时。用同一张卡启动新进程再次生成，CFG 3 的 PNG 文件逐字节相同。

<a id="cifar-10-results"></a>

### 模型预测噪声有多准？

用 10,000 张测试图比较预测噪声和实际加入的噪声。均方误差（MSE）越小，两者越接近。

| 权重和类别提示 | 噪声均方误差 |
| --- | ---: |
| 随机初始化，正确类别 | 1.105754 |
| 最终 EMA，正确类别 | **0.029878** |
| 最终 EMA，不提供类别 | 0.030135 |
| 最终 EMA，类别依次错开一位 | 0.030507 |

单张 RTX 4080 用全部 50,000 张训练图训练 U-Net 共 200 轮，AdamW 更新 78,200 次，用时 **40 分 32 秒**，不含下载。峰值分配显存 1,092.3 MiB，训练噪声均方误差从 `0.09013` 降到 `0.03040`。使用 Python 3.12.10、PyTorch 2.11.0+cu128 和 TorchVision 0.26.0+cu128。

<a id="reproduce-training-and-sampling"></a>

### 复现训练和采样

[从源码安装 TinyExp](../../getting-started.zh-CN.md#from-source)，然后选择一张 GPU 和一个新的输出目录。首次运行会下载 CIFAR-10。

```bash
export DDPM_ROOT=/tmp/tinyexp-ddpm-cifar10
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
python -m tinyexp.examples.image_generation.ddpm_exp launcher=mp device=cuda output_root="$DDPM_ROOT" exp_name=ddpm_cifar10 \
    dataloader_cfg.data_root="$DDPM_ROOT/cifar10" dataloader_cfg.batch_size=128 model_cfg.base_channels=64 \
    diffusion_cfg.noise_steps=1000 train_cfg.epochs=200 train_cfg.seed=42
```

每 5 轮和训练结束时，程序保存一次 `last.ckpt`。中断后，在训练命令末尾加 `resume_from="$DDPM_ROOT/ddpm_cifar10/last.ckpt"`，保持总轮数 `train_cfg.epochs=200`。训练完成后，用以下命令分别生成两张对比图。

```bash
python -m tinyexp.examples.image_generation.ddpm_exp mode=sample launcher=mp device=cuda output_root="$DDPM_ROOT" \
    exp_name=ddpm_cifar10 sample_cfg.samples_per_class=4 sample_cfg.seed=42 \
    sample_cfg.cfg_scale=1 sample_cfg.filename=cifar10-cfg1.png
python -m tinyexp.examples.image_generation.ddpm_exp mode=sample launcher=mp device=cuda output_root="$DDPM_ROOT" \
    exp_name=ddpm_cifar10 sample_cfg.samples_per_class=4 sample_cfg.seed=42 \
    sample_cfg.cfg_scale=3 sample_cfg.filename=cifar10-cfg3.png
```

默认设置使用随机水平翻转，把像素缩放到 `[-1, 1]`。学习率为 `3e-4`，每张图有 10% 的概率丢弃类别提示，EMA 衰减率为 `0.995`。每步加入噪声的系数 beta 从 `1e-4` 线性增加到 `0.02`。

## 在 CPU 上核对参考实现

| 检查内容 | 实测结果 |
| --- | --- |
| 正向加噪 | 全部 1,000 个 beta 和累积 alpha 完全一致。第 0、1、500、998、999 步的加噪张量也一致。 |
| 用 AdamW 更新 9 次 | 损失、梯度、最终权重和优化器状态完全一致。EMA 最大绝对误差为 `1.19e-7`。 |
| 反向去噪 | 32 步（CFG 0、1、3）和 1,000 步（CFG 3）的时间步、标签、随机数状态、中间张量和最终图片完全一致。浮点容差为 `3e-5`，8 位图片容差为一个色阶。 |
| 内置几何图形 | 从 5 张训练图固定生成 20 个带噪输入。更新 240 次后，EMA 误差从 `1.1460` 降至 `0.6736`。把类别错开后变为 `0.6749`。 |
| 恢复训练和独立采样 | 模型权重、EMA 权重和优化器状态与连续训练一致。两个新进程输出的 PNG 文件逐字节相同。 |

TinyExp 使用原始的 32 × 32 图片。dome272 的示例使用 64 × 64 图片，U-Net 结构也不同。离线测试采用该项目 `3ed73b9` 版本的[扩散和训练代码](https://github.com/dome272/Diffusion-Models-pytorch/blob/3ed73b91c9542d5e85ef40a4594849553f64bca5/ddpm_conditional.py)与 [EMA 代码](https://github.com/dome272/Diffusion-Models-pytorch/blob/3ed73b91c9542d5e85ef40a4594849553f64bca5/modules.py)片段，随附 Apache 2.0 许可证。对照双方使用相同的 TinyExp U-Net、初始权重、数据顺序、时间步、噪声和标签。

- 训练时两边都从时间步 0 开始，对每张图独立决定是否去掉类别提示。参考实现从第一次更新开始计算 EMA。
- 采样时，参考时间表开头加一个干净状态，模型时间步相应移动一位。两边在最后一步都不再抽取噪声。CFG 为 0 和 1 时关闭参考实现的引导，分别传入 `None`（对应可学习的空类别）和真实标签。CFG 为 3 时两边都使用引导。

1,000 步测试发现舍入误差会在反向更新中累积。TinyExp 现在按参考实现的运算顺序计算反向均值。运行以下命令可查看测试结果。

```bash
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q -rP --show-capture=stdout tests/examples/test_ddpm_exp.py
```

## 复现测试集的均方误差

在设置过 `DDPM_ROOT` 和 GPU 的终端里运行下面的脚本。测试集不做增强，四组实验使用相同的时间步和高斯噪声。种子 42 用于随机初始化，种子 2026 固定评估时的噪声和时间步。错开的标签按类别编号加一后对 10 取余。

```bash
python - <<'PY'
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from tinyexp.examples.image_generation.ddpm_exp import Exp

root = Path(os.environ['DDPM_ROOT'])
device = torch.device('cuda')
exp = Exp()
path = root / 'ddpm_cifar10' / 'last.ckpt'
checkpoint = exp.checkpoint_cfg.load_checkpoint(str(path), map_location='cpu')
extra = checkpoint['extra_state']
recipe = extra['ddpm']
assert recipe['dataset'] == 'cifar10' and checkpoint['global_step'] == 78_200
normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
test_set = datasets.CIFAR10(root / 'cifar10', train=False, transform=normalize)
assert len(test_set) == 10_000 and test_set.classes == recipe['class_names']

model_cfg = Exp.ModelCfg(**recipe['model_cfg'])
torch.manual_seed(42)
initial = model_cfg.build_model(len(test_set.classes), device).eval()
ema = model_cfg.build_model(len(test_set.classes), device).eval()
ema.load_state_dict(extra['ema_state_dict'])
diffusion_cfg = Exp.DiffusionCfg(**recipe['diffusion_cfg'])
diffusion = diffusion_cfg.build_diffusion(device)
generator = torch.Generator(device=device).manual_seed(2026)
totals = dict.fromkeys(('initial', 'ema', 'ema_null', 'ema_cycled'), 0.0)
with torch.no_grad():
    for images, labels in DataLoader(test_set, batch_size=128, num_workers=2):
        images, labels = images.to(device), labels.to(device)
        steps = torch.randint(diffusion_cfg.noise_steps, labels.shape, device=device, generator=generator)
        noise = torch.randn(images.shape, device=device, generator=generator)
        noised = diffusion.add_noise(images, steps, noise)
        conditions = (
            ('initial', initial, labels),
            ('ema', ema, labels),
            ('ema_null', ema, torch.full_like(labels, ema.null_class)),
            ('ema_cycled', ema, (labels + 1) % len(test_set.classes)),
        )
        for name, model, condition in conditions:
            estimate = model(noised, steps, condition)
            totals[name] += F.mse_loss(estimate, noise, reduction='sum').item()
    values = len(test_set) * images[0].numel()
    for name, total in totals.items():
        print(f'{name} MSE: {total / values:.6f}')
PY
```
