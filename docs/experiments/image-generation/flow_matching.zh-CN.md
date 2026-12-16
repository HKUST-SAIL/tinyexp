# 用流匹配把噪声变成图片

[流匹配实验代码](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.2/tinyexp/examples/flow_matching_exp.py#L33-L52)

把随机噪声和一张照片按不同比例混在一起，能得到从噪声到照片的一串中间状态。流匹配（Flow Matching）让模型学习从每个状态出发，像素应该朝哪个方向、以多快的速度变化。生成时按照预测的速度向前走，这里走 32 步。

<a id="cifar-10-results"></a>

## 同样的网络，生成图片要算多少次？

两次实验使用同一结构的 U-Net，都从零更新 78,200 次。[DDPM 学习预测噪声](ddpm.zh-CN.md)，流匹配学习预测速度。先比较第一组图中第二行的汽车，再看看[把步数降到一步会怎样](sampling.zh-CN.md)。

| 类别引导强度 | DDPM 去噪 1,000 步 | 流匹配用欧拉法前进 32 步 |
| --- | --- | --- |
| **CFG 3** | ![DDPM 加强引导后的样本](../../assets/ddpm-cifar10-cfg3.png)<br>计算 2,000 次，5.53 秒 | ![流匹配加强引导后的样本](../../assets/flow-matching-cifar10-cfg3.png)<br>计算 64 次，0.45 秒 |
| **CFG 1** | ![DDPM 使用普通类别提示的样本](../../assets/ddpm-cifar10-cfg1.png)<br>计算 1,000 次，3.19 秒 | ![流匹配使用普通类别提示的样本](../../assets/flow-matching-cifar10-cfg1.png)<br>计算 32 次，0.42 秒 |

每行四张，从上到下依次是飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船和卡车。流匹配在 CFG 3 下生成的飞机和马轮廓更清楚，有些鸟和鹿仍然很难与背景分开。

四组都用种子 42 和最终的指数移动平均权重（EMA）。时间来自同一张 RTX 4080，每次在新进程中生成一批 40 张图片，排除读取检查点和编码 PNG 的耗时。表中比较的是指定步数下的采样时间，各组画质有差异。

- **用 CPU 试跑**可以参考 [DDPM](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/image_generation/ddpm_exp.py#L5-L8) 和[流匹配](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/image_generation/flow_matching_exp.py#L5-L8)的演示命令。两者都能用内置的 5 张几何图形训练和生成图片，无需下载 CIFAR-10。
- **用 GPU 复现上图**可以分别运行 [DDPM 训练命令](ddpm.zh-CN.md#reproduce-training-and-sampling)和[流匹配训练命令](#reproduce-the-full-run)。单张 RTX 4080 上每个模型训练约 41 分钟。

<a id="training-and-held-out-error"></a>

### 训练成本与测试集误差

| 权重和类别提示 | 全部 10,000 张测试图上的速度均方误差 |
| --- | ---: |
| 初始权重，正确类别 | 1.373322 |
| 最终 EMA，正确类别 | **0.176902** |
| 最终 EMA，不提供类别 | 0.180580 |
| 最终 EMA，类别依次错开一位 | 0.184668 |

单张 RTX 4080 用 50,000 张训练图训练了 200 轮，耗时 40 分 42 秒。训练速度预测的均方误差从 `0.32006` 降至 `0.17748`。峰值分配显存为 1,092.8 MiB，每两秒用 `nvidia-smi` 采样一次，进程显存读数最高为 1,718 MiB。

速度误差和噪声误差的单位不同。为了比较两个模型还原图片的能力，我们给相同的 10,000 张测试图加入相同的噪声，并提供正确类别。当信号和噪声的功率大致相等时，流匹配的图像重建均方误差为 **0.030982**，DDPM 为 **0.031130**。这组结果只覆盖一个噪声水平。

<a id="reproduce-the-full-run"></a>

## 复现完整训练和采样

[从源码安装 TinyExp](../../getting-started.zh-CN.md#from-source)，使用新的输出目录。`DATA_ROOT` 指向已有的 CIFAR-10 目录，可复用 DDPM 下载的数据。最后的对照评估还会用到 `DDPM_CKPT` 指向的检查点。

```bash
export FLOW_ROOT=/tmp/tinyexp-flow-cifar10
export DATA_ROOT=/tmp/tinyexp-ddpm-cifar10/cifar10
export DDPM_CKPT=/tmp/tinyexp-ddpm-cifar10/ddpm_cifar10/last.ckpt
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
python -m tinyexp.examples.image_generation.flow_matching_exp device=cuda output_root="$FLOW_ROOT" dataloader_cfg.data_root="$DATA_ROOT" train_cfg.epochs=200
python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample device=cuda output_root="$FLOW_ROOT" sample_cfg.steps=32 sample_cfg.cfg_scale=1 sample_cfg.filename=cifar10-cfg1.png
python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample device=cuda output_root="$FLOW_ROOT" sample_cfg.steps=32 sample_cfg.cfg_scale=3 sample_cfg.filename=cifar10-cfg3.png
```

默认训练 32 × 32 的图像，基础通道数为 64，每批 128 张。使用 AdamW，学习率为 `3e-4`，EMA 衰减率为 `0.995`，每张图有 10% 的概率丢弃类别提示。种子为 42，训练 200 轮共更新 78,200 次。

## 与参考实现核对数值

| CPU 上使用 FP32 比较的内容 | 最大绝对差 |
| --- | ---: |
| 插值输入、时间、速度、损失、梯度和 AdamW 更新一次后的权重 | 0 |
| CFG 1 下 32 步欧拉轨迹和最终图片 | 0 |
| CFG 3 下 32 步欧拉轨迹 | `1.19e-6` |
| CFG 3 下最终浮点图片 | `4.77e-7` |

对照使用 [TorchCFM](https://github.com/atong01/conditional-flow-matching/blob/df912a8417e345a1aa2a141644963919e37c9a3a/torchcfm/conditional_flow_matching.py) 的 `ConditionalFlowMatcher(sigma=0)` 和 `torchdiffeq` 0.2.5 的固定网格欧拉求解器。两边使用相同的噪声、时间、标签和 U-Net 初始权重。以下可选测试需要安装这两个指定版本。

```bash
uv pip install 'torchcfm @ git+https://github.com/atong01/conditional-flow-matching@df912a8417e345a1aa2a141644963919e37c9a3a' torchdiffeq==0.2.5
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q -s tests/examples/test_flow_matching_exp.py::test_upstream_parity
```

首次比较发现 `lerp` 和参考插值公式的舍入结果不同。梯度相差 `5.22e-8`，经过一次 AdamW 更新，参数最大差异就达到 `2.81e-4`。按参考实现的运算顺序计算后差异消失。上面的结果来自调整后从零开始的训练。

## 复现速度和图像重建误差

每个训练样本都把一张图与独立的高斯噪声配对。在均匀抽取的时间 `t`，输入是 `(1−t) noise + t image`，速度目标是 `image − noise`。生成时用 32 步欧拉法从时间 0 走到 1。换一个进程重新生成，CFG 3 的 PNG 逐字节相同。两张 DDPM 图也与已发布的结果逐字节一致。

下面对未经增强的 10,000 张测试图进行评估。种子 2026 为每张图固定一份高斯噪声和一个时间点，四种类别设置共用这些随机值。

重建对照还会加载[保存的 DDPM 模型](ddpm.zh-CN.md#full-cifar-10-experiment)。给定 DDPM 输入 `z = a image + b noise`，估计的原图是 `(z − b predicted_noise) / a`。流匹配对应的输入是 `x = z / (a+b)`，时间为 `t = a / (a+b)`，估计的原图是 `x + (1−t) predicted_velocity`。两者都使用真实类别，在训练所用的 `[-1, 1]` 像素尺度上、裁剪数值前计算误差。

```bash
python - <<'PY'
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from tinyexp.examples.image_generation.ddpm_exp import Exp as DDPM
from tinyexp.examples.image_generation.flow_matching_exp import Exp, flow_training_batch

root = Path(os.environ['FLOW_ROOT'])
checkpoint = Exp().checkpoint_cfg.load_checkpoint(str(root / 'flow_matching_exp/last.ckpt'), map_location='cpu')
extra = checkpoint['extra_state']
recipe = extra['flow_matching']
assert checkpoint['epoch'] == 199 and checkpoint['global_step'] == 78_200 and recipe['dataset'] == 'cifar10'
normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
test = datasets.CIFAR10(os.environ['DATA_ROOT'], train=False, transform=normalize)
assert len(test) == 10_000 and test.classes == recipe['class_names']
device = torch.device('cuda')
cfg = Exp.ModelCfg(**recipe['model_cfg'])
torch.manual_seed(42)
initial = cfg.build_model(len(test.classes), device).eval()
ema = cfg.build_model(len(test.classes), device).eval()
ema.load_state_dict(extra['ema_state_dict'])
baseline_dir = Path(os.environ['DATA_ROOT']).parent / 'ddpm_cifar10'
ddpm_path = os.environ.get('DDPM_CKPT', baseline_dir / 'last.ckpt')
ddpm_checkpoint = DDPM().checkpoint_cfg.load_checkpoint(str(ddpm_path), map_location='cpu')
ddpm_extra = ddpm_checkpoint['extra_state']
ddpm_recipe = ddpm_extra['ddpm']
assert ddpm_checkpoint['global_step'] == 78_200 and ddpm_recipe['class_names'] == test.classes
ddpm = DDPM.ModelCfg(**ddpm_recipe['model_cfg']).build_model(len(test.classes), device).eval()
ddpm.load_state_dict(ddpm_extra['ema_state_dict'])
schedule = DDPM.DiffusionCfg(**ddpm_recipe['diffusion_cfg']).build_diffusion(device)
step = int((schedule.alpha_bar - 0.5).abs().argmin())
a = schedule.alpha_bar[step].sqrt()
b = (1 - schedule.alpha_bar[step]).sqrt()
flow_time = a / (a + b)
paired_rng = torch.Generator(device=device).manual_seed(2026)
torch.manual_seed(2026)
totals = dict.fromkeys(('initial', 'ema', 'ema_null', 'ema_cycled', 'ddpm_clean', 'flow_clean'), 0.0)
elements = 0
with torch.no_grad():
    for images, labels in DataLoader(test, batch_size=128, shuffle=False, num_workers=2):
        images, labels = images.to(device), labels.to(device)
        x, t, velocity = flow_training_batch(images)
        elements += velocity.numel()
        for name, model, condition in (
            ('initial', initial, labels), ('ema', ema, labels),
            ('ema_null', ema, torch.full_like(labels, ema.null_class)),
            ('ema_cycled', ema, (labels + 1) % len(test.classes)),
        ):
            totals[name] += F.mse_loss(model(x, t, condition), velocity, reduction='sum').item()
        z = a * images + b * torch.randn(images.shape, generator=paired_rng, device=device)
        clean_ddpm = (z - b * ddpm(z, torch.full_like(labels, step), labels)) / a
        x = z / (a + b)
        clean_flow = x + (1 - flow_time) * ema(x, flow_time.expand(len(labels)), labels)
        totals['ddpm_clean'] += F.mse_loss(clean_ddpm, images, reduction='sum').item()
        totals['flow_clean'] += F.mse_loss(clean_flow, images, reduction='sum').item()
print(f'Paired DDPM step {step}, flow time {flow_time.item():.6f}')
for name, total in totals.items():
    print(f'{name} MSE: {total / elements:.6f}')
PY
```
