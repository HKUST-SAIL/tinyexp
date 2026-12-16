# Conditional Flow Matching on CIFAR-10

## CIFAR-10 results

Both models use the same U-Net architecture, trained from scratch for 78,200 updates. [DDPM predicts noise](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.2/tinyexp/examples/ddpm_exp.py#L127-L149) and [Flow Matching learns a velocity field](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.2/tinyexp/examples/flow_matching_exp.py#L33-L52). Compare the cars in the **second row** of each CFG 3 grid below, then [try the same comparison with MeanFlow](sampling.md).

| Guidance | DDPM · 1,000 denoising steps | Flow Matching · 32 Euler steps |
| --- | --- | --- |
| **CFG 3** | ![DDPM CFG 3 samples](../../assets/ddpm-cifar10-cfg3.png)<br>2,000 forwards · 5.53 s | ![Flow Matching CFG 3 samples](../../assets/flow-matching-cifar10-cfg3.png)<br>64 forwards · 0.45 s |
| **CFG 1** | ![DDPM CFG 1 samples](../../assets/ddpm-cifar10-cfg1.png)<br>1,000 forwards · 3.19 s | ![Flow Matching CFG 1 samples](../../assets/flow-matching-cifar10-cfg1.png)<br>32 forwards · 0.42 s |

**Reading the grids:** each row contains four samples. From top to bottom: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. In the Flow Matching grids, CFG 3 gives airplanes and horses clearer outlines. Some birds and deer are hard to distinguish from their backgrounds.

All grids use seed 42 and the final EMA weights. Times cover one batch of 40 images in a fresh process on the same RTX 4080, excluding checkpoint loading and PNG encoding. They compare sampling time at the stated step counts, not at matched image quality.

- **Try the workflow on CPU:** the [DDPM](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/image_generation/ddpm_exp.py#L5-L8) and [Flow Matching](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/image_generation/flow_matching_exp.py#L5-L8) demo commands train and sample using five bundled shapes, without downloading CIFAR-10.
- **Reproduce these grids on a GPU:** follow the [DDPM](ddpm.md#reproduce-training-and-sampling) and [Flow Matching](#reproduce-the-full-run) recipes. Each model took about 41 minutes to train on one RTX 4080 before sampling.

### Training and held-out error

| Model and labels | Velocity MSE on all 10,000 test images |
| --- | ---: |
| Initial weights, correct class | 1.373322 |
| Final EMA, correct class | **0.176902** |
| Final EMA, null class | 0.180580 |
| Final EMA, cycled class | 0.184668 |

One RTX 4080 trained the U-Net from scratch on all 50,000 training images for 200 epochs (78,200 updates) in 40 min 42 s. Training velocity MSE went from `0.32006` to `0.17748`. Peak CUDA memory allocated was 1,092.8 MiB. The highest process memory reading from `nvidia-smi`, sampled every two seconds, was 1,718 MiB.

At matched corruption near unit signal-to-noise ratio, clean-image reconstruction MSE was **0.030982 for Flow Matching** and **0.031130 for DDPM**. Both models saw the same 10,000 images, noise and correct labels. This measures reconstruction at one noise level.

## Reproduce the full run

[Install TinyExp from source](../../getting-started.md#from-source) and use a fresh output directory. Set `DATA_ROOT` to the existing CIFAR-10 directory to reuse the DDPM download.

```bash
export FLOW_ROOT=/tmp/tinyexp-flow-cifar10
export DATA_ROOT=/tmp/tinyexp-ddpm-cifar10/cifar10
export DDPM_CKPT=/tmp/tinyexp-ddpm-cifar10/ddpm_cifar10/last.ckpt
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
python -m tinyexp.examples.image_generation.flow_matching_exp device=cuda output_root="$FLOW_ROOT" dataloader_cfg.data_root="$DATA_ROOT" train_cfg.epochs=200
python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample device=cuda output_root="$FLOW_ROOT" sample_cfg.steps=32 sample_cfg.cfg_scale=1 sample_cfg.filename=cifar10-cfg1.png
python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample device=cuda output_root="$FLOW_ROOT" sample_cfg.steps=32 sample_cfg.cfg_scale=3 sample_cfg.filename=cifar10-cfg3.png
```

The default recipe trains on 32×32 images with 64 base channels, batch size 128, AdamW at `3e-4`, EMA decay `0.995` and per-image class dropout `0.1`. Seed 42 and 200 epochs give 78,200 updates.

## Upstream numerical comparison

| CPU FP32 comparison | Observed maximum absolute difference |
| --- | ---: |
| Interpolated inputs, time, velocity, loss, gradients and weights after one AdamW update | 0 |
| Euler trajectory and final image, 32 steps at CFG 1 | 0 |
| Euler trajectory, 32 steps at CFG 3 | `1.19e-6` |
| Final float image, CFG 3 | `4.77e-7` |

The CPU test uses `ConditionalFlowMatcher(sigma=0)` from TorchCFM and the fixed-grid Euler solver from `torchdiffeq` 0.2.5. Both sides receive the same noise, times, labels and U-Net initialization. Install the two pinned reference packages to run the optional test. [TorchCFM source](https://github.com/atong01/conditional-flow-matching/blob/df912a8417e345a1aa2a141644963919e37c9a3a/torchcfm/conditional_flow_matching.py)

```bash
uv pip install 'torchcfm @ git+https://github.com/atong01/conditional-flow-matching@df912a8417e345a1aa2a141644963919e37c9a3a' torchdiffeq==0.2.5
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q -s tests/examples/test_flow_matching_exp.py::test_upstream_parity
```

The first comparison exposed a rounding difference between `lerp` and the upstream interpolation expression. A gradient difference of `5.22e-8` yielded a maximum parameter difference of `2.81e-4` after one AdamW update. Matching the upstream operation order removed the difference. The reported run trained from scratch with that change.

## Held-out velocity and image reconstruction MSE

Flow Matching uses the same class-conditional U-Net as the [DDPM baseline](ddpm.md). Each training example pairs independent Gaussian noise with an image. At a uniformly sampled time `t` the input is `(1−t) noise + t image` and the velocity target is `image − noise`. During sampling, 32 forward Euler steps carry noise from time 0 to time 1. A second process reproduced the CFG 3 PNG byte for byte. Both DDPM grids also matched the published baseline byte for byte.

Evaluate the final EMA on all 10,000 test images without augmentation. Each image gets one fixed Gaussian draw and one time at seed 2026. All four conditions use the same draws. Velocity MSE measures the Flow Matching training objective. The DDPM report measures noise-prediction MSE against a different target.

For a comparison in common units, the command also uses the [saved DDPM checkpoint](ddpm.md#full-cifar-10-experiment). Both EMA models reconstruct the same clean test images from the same Gaussian corruption at approximately equal signal and noise power. Given a DDPM input `z = a image + b noise`, its clean estimate is `(z − b predicted_noise) / a`. The equivalent flow input is `x = z / (a+b)` at `t = a / (a+b)`, so its clean estimate is `x + (1−t) predicted_velocity`. Both use the true class. MSE is measured before clipping in the training pixel range `[-1, 1]`.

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
