# Class-conditional DDPM on CIFAR-10

## Full CIFAR-10 experiment

| CFG 1 (class conditioning), 3.34 s | CFG 3 (guidance), 6.50 s |
| --- | --- |
| ![CIFAR-10 DDPM samples with CFG scale 1](../../assets/ddpm-cifar10-cfg1.png) | ![CIFAR-10 DDPM samples with CFG scale 3](../../assets/ddpm-cifar10-cfg3.png) |

Each row shows four samples from one class, from airplane to truck. Look at the cars in the second row of the CFG 3 grid. [Compare them with 32-step Flow Matching and one-step MeanFlow.](sampling.md)

Both grids use the final EMA weights, the same starting noise and 1,000 denoising steps. At CFG 3 the airplane and horse silhouettes are clearer, though several samples remain blurry. The times above are for sampling 40 images on one RTX 4080. A fresh process on the same GPU reproduced the CFG 3 PNG byte for byte.

### CIFAR-10 results

| Model and labels | Noise MSE on all 10,000 test images |
| --- | ---: |
| Random initialization, correct labels | 1.105754 |
| Final EMA, correct labels | **0.029878** |
| Final EMA, null class | 0.030135 |
| Final EMA, cycled labels | 0.030507 |

One RTX 4080 trained the U-Net on all 50,000 images for 200 epochs (78,200 AdamW updates) in **40 min 32 s**, excluding the download. Peak CUDA memory allocated was 1,092.3 MiB. Training noise MSE fell from `0.09013` to `0.03040`. The run used Python 3.12.10, PyTorch 2.11.0+cu128, and TorchVision 0.26.0+cu128.

### Reproduce training and sampling

[Install TinyExp from source](../../getting-started.md#from-source), then select one GPU and a fresh output directory. The first run downloads CIFAR-10.

```bash
export DDPM_ROOT=/tmp/tinyexp-ddpm-cifar10
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
python -m tinyexp.examples.image_generation.ddpm_exp launcher=mp device=cuda output_root="$DDPM_ROOT" exp_name=ddpm_cifar10 \
    dataloader_cfg.data_root="$DDPM_ROOT/cifar10" dataloader_cfg.batch_size=128 model_cfg.base_channels=64 \
    diffusion_cfg.noise_steps=1000 train_cfg.epochs=200 train_cfg.seed=42
```

Training writes `last.ckpt` every five epochs and at the end. To resume, add `resume_from="$DDPM_ROOT/ddpm_cifar10/last.ckpt"` to the training command and keep `train_cfg.epochs=200`. Run the following commands to sample from the final checkpoint.

```bash
python -m tinyexp.examples.image_generation.ddpm_exp mode=sample launcher=mp device=cuda output_root="$DDPM_ROOT" \
    exp_name=ddpm_cifar10 sample_cfg.samples_per_class=4 sample_cfg.seed=42 \
    sample_cfg.cfg_scale=1 sample_cfg.filename=cifar10-cfg1.png
python -m tinyexp.examples.image_generation.ddpm_exp mode=sample launcher=mp device=cuda output_root="$DDPM_ROOT" \
    exp_name=ddpm_cifar10 sample_cfg.samples_per_class=4 sample_cfg.seed=42 \
    sample_cfg.cfg_scale=3 sample_cfg.filename=cifar10-cfg3.png
```

The default recipe uses random horizontal flips, pixels scaled to `[-1, 1]`, learning rate `3e-4`, class dropout `0.1`, EMA decay `0.995`, and linearly spaced betas from `1e-4` to `0.02`. [CIFAR-10 dataset](https://cave.cs.toronto.edu/kriz/cifar.html)

## CPU cross-checks

| Check | Observed result |
| --- | --- |
| Forward diffusion | All 1,000 betas and cumulative alphas matched exactly, as did the noised tensors at steps 0, 1, 500, 998 and 999. |
| Nine AdamW updates | Losses, gradients, final weights and optimizer state matched exactly. EMA maximum absolute error was `1.19e-7`. |
| Reverse diffusion | Timesteps, labels, RNG state, latents and final images matched exactly at 32 steps (CFG 0, 1 and 3) and 1,000 steps (CFG 3). Tolerances are `3e-5` for float tensors and one level for uint8 images. |
| Geometry learning check | After 240 updates, EMA MSE on 20 fixed-noise inputs from the five training images fell from `1.1460` to `0.6736`. Cycling the labels raised it to `0.6749`. |
| Resume and standalone sampling | Model weights, EMA weights and optimizer state matched uninterrupted training exactly. Two fresh processes produced byte-identical PNGs. |

The TinyExp recipe trains at CIFAR-10’s native 32×32 resolution. The upstream dome272 example uses 64×64 images and a different U-Net. [Upstream sample recipe](https://github.com/dome272/Diffusion-Models-pytorch#conditional-model)

The offline tests use diffusion and EMA excerpts from dome272 commit `3ed73b9`, bundled with their Apache 2.0 license. Both sides share TinyExp's U-Net architecture and initial weights, batch order, timesteps, noise, and labels. [Upstream diffusion and training](https://github.com/dome272/Diffusion-Models-pytorch/blob/3ed73b91c9542d5e85ef40a4594849553f64bca5/ddpm_conditional.py) · [Upstream EMA](https://github.com/dome272/Diffusion-Models-pytorch/blob/3ed73b91c9542d5e85ef40a4594849553f64bca5/modules.py)

- Training uses TinyExp's zero-based timesteps and per-image condition dropout on both sides. The reference EMA starts averaging on the first update.
- Sampling prepends a clean state to the reference schedule and shifts its model timesteps by one. The final update skips the noise draw in both loops. The test disables upstream CFG for TinyExp scales 0 and 1, supplying `None` (mapped to the learned null class) and real labels respectively. Scale 3 uses guidance on both sides.

The 1,000-step check caught rounding differences that accumulated across the reverse updates. TinyExp now evaluates the reverse mean in the same operation order as the reference.

```bash
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q -rP --show-capture=stdout tests/examples/test_ddpm_exp.py
```

## Reproduce the test MSE

This command uses the `DDPM_ROOT` and GPU selected above. It evaluates the unaugmented test split with identical timesteps and Gaussian noise across all four conditions. Seed 42 initializes the baseline model, and seed 2026 fixes the evaluation noise and timesteps. Cycled labels are shifted by one class ID modulo ten.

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
