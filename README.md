<a name="tinyexp"></a>

# TinyExp — Small files, complete experiments

English · [简体中文](README.zh-CN.md)

Each PyTorch recipe keeps its run commands, configuration and training loop in one file. For example, you can [try ResNet-50 on ten bundled images on CPU](docs/getting-started.md#try-resnet-50-without-imagenet), then use [the same file](tinyexp/examples/resnet_exp.py) to train on ImageNet across GPUs.

[CPU quickstart](#cpu-quickstart) · [Compare DDPM and Flow Matching](docs/flow_matching.md#cifar-10-results) · [Fine-tune a 64M language model](docs/minimind.md#train-and-merge-a-lora-adapter) · [Launch a multi-node run](docs/running-modes.md#static-ray-cluster)

![TinyExp experiments: digit classification, DINOv1 crops, DDPM and Flow Matching samples, photo edits, MiniMind chats, Wan video frames, Gaussian splats and a reconstructed mesh.](docs/assets/task-gallery.svg)

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a>

## CPU quickstart

Install both examples from <a name="option-b-run-the-bundled-example-from-source-for-development"></a>[source](docs/getting-started.md#from-source) in your active Python environment, then choose either one. If you already have this checkout, run just the last line from its root.

```bash
git clone --branch dev https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python -m pip install -e ".[pytorch]"
```

If you only want to try MNIST, the [PyPI installation](docs/getting-started.md#from-pypi) works too. The 0.2.2 wheel does not include the duck.

<a name="reconstruct-a-3d-duck-on-your-cpu"></a>

### Reconstruct a 3D duck

Fit 96 Gaussian splats to 24 images, then see the duck from four angles the model never saw during training. The images and camera poses are bundled; no pretrained weights are needed.

```bash
python -m tinyexp.examples.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png` to see your result; the `scene.ply` beside it opens in a Gaussian splat viewer. [See the CPU result](docs/assets/gaussian-splat-duck-cpu-views.png) · [Read the trainer](tinyexp/examples/gaussian_splat_exp.py) · [Try your own camera angles](docs/gaussian_splat.md#your-own-cameras-or-images)

<a name="try-mnist-on-cpu"></a>

### Classify handwritten digits with MNIST

Follow a [single-file training loop](tinyexp/examples/mnist_exp.py) from training to evaluation and checkpointing. This example runs in one CPU process and downloads MNIST on the first run.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
```

After three epochs, `output/mnist_exp/log.txt` shows the test accuracy and `best.ckpt` in the same directory holds the best model. <a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[Change a setting or evaluate the checkpoint](docs/getting-started.md#run-and-inspect-an-experiment).

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="which-recipe-should-i-try"></a>

## Recipes by task

| Task | What to try | Hardware |
| :--- | :--- | :--- |
| <a name="image-classification"></a>Image classification | Start with [MNIST digits](#try-mnist-on-cpu) or [ResNet-50 on shapes](docs/getting-started.md#try-resnet-50-without-imagenet). On ImageNet, [DeiT-S reached 79.84% top-1](docs/vit_tp.md#cross-check-record) from scratch in 17h 56m with DDP on 8× H200. | CPU for digits or shapes; GPUs for ImageNet |
| <a name="self-supervised-learning"></a>Self-supervised learning | [Pretrain DINOv1](docs/dinov1.md) on unlabeled images, then use labeled examples to evaluate its frozen features. | CPU for shapes; CUDA GPUs for ImageNet |
| <a name="image-generation"></a>Image generation | Compare [DDPM and Flow Matching](docs/flow_matching.md#cifar-10-results) on CIFAR-10: same U-Net and training budget, 1,000 denoising steps vs. 32 Euler steps at sampling. For one- or five-step samples, try [Improved MeanFlow](docs/meanflow.md). | CPU for shapes; one CUDA GPU for CIFAR-10 (tested on an RTX 4080) |
| <a name="image-editing"></a>Image editing | Turn facade labels into photos with [pix2pix](docs/pix2pix.md#reproduce-the-published-generator-output), or edit a photo with a text instruction using [InstructPix2Pix LoRA](docs/instruct_pix2pix.md). | CPU for the pix2pix demo; one CUDA GPU for LoRA |
| <a name="language-model-fine-tuning-and-alignment"></a>Language model fine-tuning & alignment | Choose a [MiniMind-3 (64M) recipe](docs/minimind.md) by data: SFT or LoRA for example answers, DPO for ranked replies, GRPO or PPO for prompts with a reward model. | One BF16-capable CUDA GPU |
| <a name="video-generation"></a>Video generation | Fine-tune [Wan 2.1 T2V 1.3B with LoRA](tinyexp/examples/wan21_lora_exp.py) on four synthetic clips ([preview one](docs/assets/wan-demo-training-clip.gif)) or your own captioned videos. | One BF16-capable CUDA GPU |
| <a name="3d-reconstruction"></a>3D reconstruction | Render new views with [Gaussian splats](docs/gaussian_splat.md#higher-quality-on-one-gpu), or fit a [colored triangle mesh](docs/mesh_fit.md) to multiple views. | CPU for the small examples; one GPU for higher-resolution splats. Only mesh fitting needs PyTorch3D. |

[All recipes and hardware requirements](tinyexp/examples/README.md) · [Distributed Monte Carlo π on CPU](tinyexp/examples/pi_exp.py)

## Documentation

- <a name="why-tinyexp"></a>**Why TinyExp:** [project overview](docs/index.md),
  <a name="design-philosophy"></a>[design philosophy](docs/philosophy.md), and
  <a name="how-it-works"></a>[how an experiment works](docs/getting-started.md#how-it-works).
- <a name="choose-how-workers-are-created"></a>**Run experiments:** [launcher choices and environment requirements](docs/running-modes.md#mode-matrix), [Redis and experiment tracking](docs/running-modes.md#optional-services), and [Redis ownership in multi-node jobs](docs/running-modes.md#redis-helper-lifecycle-in-multi-node-jobs).
- **Write your own:** [example catalog and run instructions](tinyexp/examples/README.md), [API reference](docs/modules.md), and
  <a name="codex-skill"></a>[TinyExp agent skill](SKILL.md) ([setup](docs/coding-agents.md#use-the-tinyexp-agent-skill)).
- <a name="development"></a>**Develop TinyExp:** [environment setup, checks, and tests](CONTRIBUTING.md#get-started) and [building the docs, package, and releases](CONTRIBUTING.md#build-and-release).

[Documentation site](https://hkust-sail.github.io/tinyexp/) ·
<a name="contributing"></a>[Contributing: issues and PRs welcome](CONTRIBUTING.md) · <a name="license"></a>[MIT License](LICENSE)

[![Main](https://github.com/zengarden/tinyexp/actions/workflows/main.yml/badge.svg?branch=main)](https://github.com/zengarden/tinyexp/actions/workflows/main.yml)
[![codecov](https://codecov.io/gh/zengarden/tinyexp/branch/main/graph/badge.svg)](https://codecov.io/gh/zengarden/tinyexp)
