# Improved MeanFlow on CIFAR-10

## CIFAR-10 results

Improved MeanFlow (iMF) generates a class-conditional image in one forward pass or refines it over five equal time intervals. Guidance strength is a model input, so each interval takes one forward pass. The grids compare it with the 32-step [Flow Matching U-Net](flow_matching.md).

| iMF, 1 step | iMF, 5 steps | Flow Matching, 32 steps |
| --- | --- | --- |
| ![meanflow 1-step CIFAR-10 samples](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/meanflow-cifar10-1step-cfg425.png)<br>1 forward, 0.29 s | ![meanflow 5-step CIFAR-10 samples](../../assets/meanflow-cifar10-5step-cfg425.png)<br>5 forwards, 0.25 s | ![flow_matching 32-step CIFAR-10 samples](../../assets/flow-matching-cifar10-32step-cfg425.png)<br>64 forwards, 0.45 s |

All three grids use the final EMA, seed 42 and guidance 4.25, with four samples per class in dataset order. The five-step airplanes and trucks have clearer outlines and less speckled noise than the one-step samples from the same initial noise. Timings cover one fresh-process batch of 40 images on an RTX 4080, excluding checkpoint load and PNG encoding. A second process reproduced the iMF one-step PNG byte for byte in 0.24 s.

### Training and held-out error

One RTX 4080 trained the 1,314,400-parameter DiT on all 50,000 training images for 200 epochs (78,200 updates) in 72 min 37 s. Peak CUDA memory allocated was 1008.5 MiB. The TinyExp Flow Matching baseline trained for the same number of updates.

Both models also reconstructed all 10,000 unaugmented CIFAR-10 test images from the same midpoint between image and Gaussian noise (seed 2026, batch size 128, guidance 1). The clean-image MSE in `[-1, 1]` was **0.032624** for the iMF instantaneous head and **0.030997** for the Flow Matching velocity field. With cycled class labels the iMF instantaneous head gave **0.033705**. The iMF average head integrated the interval from `t=0.5` to `r=0` in one forward with MSE **0.033907**.

## Reproduce the full run

[Install TinyExp from source](../../getting-started.md#from-source). Use a fresh output directory and point `DATA_ROOT` at the CIFAR-10 download used for the other recipes. Training writes `last.ckpt` under `$IMF_ROOT/meanflow_exp/`. To resume, add `resume_from="$IMF_ROOT/meanflow_exp/last.ckpt"` to the training command and keep the same epoch target.

```bash
export IMF_ROOT=/tmp/tinyexp-imf-cifar10
export DATA_ROOT=/tmp/tinyexp-ddpm-cifar10/cifar10
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp device=cuda output_root="$IMF_ROOT" dataloader_cfg.data_root="$DATA_ROOT" train_cfg.epochs=200
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda output_root="$IMF_ROOT" sample_cfg.steps=1 sample_cfg.cfg_scale=4.25 sample_cfg.filename=one.png
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda output_root="$IMF_ROOT" sample_cfg.steps=5 sample_cfg.cfg_scale=4.25 sample_cfg.filename=five.png
```

### Recipe

| | TinyExp | Upstream CIFAR-10 |
| --- | --- | --- |
| DiT width / depth / heads / patch size | 128 / 4 / 4 / 4 | 512 / 12 / 8 / 2 |
| Training budget | 200 epochs, batch 128 (78,200 updates) | 200,000 updates, batch 64 |
| Optimizer | FP32 AdamW, constant LR `1e-4`, zero weight decay, clip norm 5 | BF16, warmup then cosine decay |
| Sampling | EMA, guidance 4.25, seed 42, four images per class | README grid at one step and guidance 2.0. The current CIFAR-10 config gives the sampler a midpoint guidance of 4.25 and its default is five steps. |

Both recipes draw two logit-normal times and sort them, use learned guidance from 1 to 7.5 and drop 10% of class labels. During training the JVP differentiates the average head along `(v_cond, 1, 0)` in `(z, t, r)`. Its value is detached when forming the average-head loss. Both heads use the upstream per-image adaptive L2 weighting. [Pinned objective and sampler](https://github.com/haidog-yaqub/MeanFlow/blob/787c2400784942d7bd00b6d7736bd8d9252d05fa/meanflow.py) · [Upstream configuration](https://github.com/haidog-yaqub/MeanFlow/blob/787c2400784942d7bd00b6d7736bd8d9252d05fa/configs/cifar10.py)

### Sample a reference checkpoint

`sample_cfg.upstream_weights` reads the raw CIFAR-10 `state_dict` saved by the pinned upstream trainer. It infers width, depth, patch size and heads from the tensors, loads both velocity heads strictly, and uses CIFAR-10 dataset class order. Set guidance explicitly when comparing with the upstream README grid.

```bash
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample sample_cfg.upstream_weights=/tmp/tinyexp-imf-reference/step_0200000.pt sample_cfg.steps=1 sample_cfg.cfg_scale=2 output_root=/tmp/tinyexp-imf-reference
```

`model_cfg.reference=true` selects the compatible DiT for TinyExp training. The upstream network dimensions are `model_cfg.width=512 model_cfg.depth=12 model_cfg.heads=8 model_cfg.patch=2`. Training still uses the TinyExp optimizer schedule and budget in the table above. The default compact DiT continues to read its original checkpoints.

## Upstream numerical comparison

The independent-model test trains the upstream `MFDiT` and the TinyExp reference architecture for three FP32 AdamW updates, starting from identical nonzero weights. Each implementation draws its own times, guidance, noise and label drops from matched seeds. Across all three updates the loss difference was zero, the largest clipped-gradient difference was `9.31e-10`, and the largest parameter difference was `2.98e-8`. Reading the upstream model’s raw state dict gave identical one- and five-step float images.

On the first 512 actual CIFAR-10 training images, two independently initialized width-32, depth-2 reference models started with identical parameters at seed 42. In 64 CPU updates (batch 8, dataset order, no augmentation, NumPy and Torch seeded with `2026 + step` per update), the largest absolute differences were `0` for loss, `3.73e-9` for clipped gradients and `5.96e-8` for weights.

A separate CLI check used the full 59,105,816-parameter upstream architecture with nonzero test weights, classes airplane and automobile, seed 42 and CFG 2. Both one- and five-step PNGs matched the upstream sampler byte for byte. The CIFAR-10 results above use the trained compact model. Reproducing the [upstream 200,000-update one-step result](https://github.com/haidog-yaqub/MeanFlow/tree/787c2400784942d7bd00b6d7736bd8d9252d05fa#examples) remains unverified.

The compact-model test separately checks the objective with fixed inputs and shared weights. The FP32 loss matched exactly and the maximum parameter-gradient error was `5.59e-9`. The offline tests check an analytic JVP, checkpoint resume, EMA, optimizer state and fresh-process PNGs. The independent upstream test also requires `timm` (included in `tinyexp[vit]`) and `einops`.

```bash
git clone https://github.com/haidog-yaqub/MeanFlow /tmp/tinyexp-imf-reference
git -C /tmp/tinyexp-imf-reference checkout 787c2400784942d7bd00b6d7736bd8d9252d05fa
uv pip install --target /tmp/tinyexp-imf-reference/deps einops==0.8.2
PYTHONPATH=/tmp/tinyexp-imf-reference:/tmp/tinyexp-imf-reference/deps CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m pytest -q -s tests/examples/test_meanflow_exp.py
```

## Try the bundled shapes on CPU

Print the run header for commands to train on five bundled images, resume from a checkpoint and sample on CPU.

```bash
python -c 'from tinyexp.examples.image_generation.meanflow import meanflow_exp; print(meanflow_exp.__doc__)'
```

The five-shape experiment used width 32, depth 2, LR `0.001` and 4,000 full-batch updates. With 20 fixed noise draws at seed 2026, `t=0.5`, `r=0.25` and guidance 1, the instantaneous-head velocity MSE fell from `1.64494` at initialization to `0.46794` with the final EMA. Cycling the class labels raised the EMA error to `0.75625`.

| One forward, 0.01 s | Five forwards, 0.05 s |
| --- | --- |
| ![One-step geometry samples](../../assets/meanflow-shapes-1.png) | ![Five-step geometry samples](../../assets/meanflow-shapes-5.png) |

The two grids use the same EMA, seed 42 and guidance 4.25. Each row shows four samples for one class in dataset order. Timings cover one single-threaded CPU batch of 20 images.
