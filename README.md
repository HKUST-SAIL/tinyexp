<a name="tinyexp"></a>

# TinyExp: Single-File PyTorch Experiments

English · [简体中文](README.zh-CN.md)

> **Our goal is to make TinyExp an encyclopedia of runnable, single-file experiments in modern deep learning.**

Each recipe keeps its commands, configuration and training loop in one Python file. Inspect the settings, change one parameter and compare results from the command line. For experiments like MNIST, switch from CPU to multiple GPUs without rewriting the loop.

**Quick demo: reconstruct a 3D duck on CPU**

![Four of 24 training images on the left. On the right, the model learns to render the duck from four unseen angles.](docs/assets/gaussian-splat-training.gif)

**Can a model draw a duck from an angle it has never seen?** On the left are four of 24 training images. On the right, 96 Gaussian splats gradually reproduce four new views.

[Orbit the duck in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/gaussian_splat.ipynb) · [Run offline in about 10 s after installation](#reconstruct-a-3d-duck-on-your-cpu) · [How it works](docs/gaussian_splat.md)

<p align="center">
  <a href="#cpu-quickstart"><img src="docs/assets/preview-mnist.png" width="140" alt="Recognize handwritten digits on CPU: illustrated 7"></a>
  <a href="docs/sampling.md"><img src="docs/assets/preview-diffusion.png" width="140" alt="Compare DDPM, Flow Matching and Improved MeanFlow on CIFAR-10"></a>
  <a href="docs/tiny_gpt.md"><img src="docs/assets/preview-tiny-gpt.svg" width="140" alt="Train Tiny GPT on CPU to predict the next letter in Alice"></a>
  <a href="docs/minimind.md"><img src="docs/assets/preview-minimind.png" width="140" alt="Compare MiniMind replies and learn from example chats"></a>
  <a href="docs/wan21.md"><img src="docs/assets/preview-wan.png" width="140" alt="Fine-tune Wan 2.1 with LoRA: three frames from a training clip"></a>
</p>

[All experiments](#recipes-by-task) · [Training code](tinyexp/examples/mnist_exp.py) · [Hardware and timings](tinyexp/examples/README.md) · [Multi-GPU training](#from-cpu-to-multiple-gpus)

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="cpu-quickstart"></a><a name="try-mnist-on-cpu"></a><a name="classify-handwritten-digits-with-mnist"></a>

## First experiment: recognize handwritten digits

**Can a model recognize a 7 it has never seen?** Train on labeled digits and test on 10,000 new images. No GPU or clone needed. The default run needs 8 logical CPUs. [Fewer CPUs? Use one process](docs/getting-started.md#single-process).

Use a fresh Python environment (tested on Python 3.12) and a writable directory.

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.mnist_exp
```

The first run downloads MNIST. After each pass through the training set, look for `eval_metric` in the terminal or `output/mnist_exp/log.txt`. It tells you what percentage of test digits the model got right.

Our [two-worker CPU run](docs/getting-started.md#read-the-results) took **1 min 57 s**, including the download. Accuracy went from **8.42% before training** to **98.86% after three passes**. We measured the initial accuracy separately. The first logged score comes after epoch 0. Here are its predictions for the same five digits:

<p align="center">
  <a href="docs/getting-started.md#read-the-results"><img src="docs/assets/mnist-before-after.png" width="440" alt="Before training the model guessed 0 for all five digits. After training it recognized 7, 2, 1, 0 and 4."></a>
</p>

## Change one setting

Inspect the full configuration without starting training:

```bash
python -m tinyexp.examples.mnist_exp mode=help
```

**What if the model sees every image but cannot learn from its mistakes?** Set the learning rate to zero to stop weight updates. `exp_name` keeps the two runs in separate directories.

```bash
python -m tinyexp.examples.mnist_exp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

Compare the last three `eval_metric` values in `output/mnist_frozen/log.txt` and `output/mnist_exp/log.txt`. The frozen model should stay at its starting accuracy. [Compare measured single-process runs with and without updates](docs/getting-started.md#read-the-results).

In the [MNIST `_evaluate` method](tinyexp/examples/mnist_exp.py), the model picks the digit with the highest score and counts matches with the correct labels:

```python
predictions = preds.argmax(dim=-1)
accurate += (predictions == labels).sum()
```

<a name="option-b-run-the-bundled-example-from-source-for-development"></a>[Install from source](docs/getting-started.md#from-source) · [Read the training loop in `_train`](tinyexp/examples/mnist_exp.py) · [Use two GPUs](#from-cpu-to-multiple-gpus)

## Three experiments to explore

<a name="reconstruct-a-3d-duck-on-your-cpu"></a>

**3D reconstruction: what do 600 extra steps change?** Install once, then run offline using the bundled images. Skip the first line if you already installed `tinyexp[pytorch]>=0.2.3`.

```bash
python -m pip install "tinyexp[pytorch]>=0.2.3"
python -m tinyexp.examples.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png`. Does the reconstruction (bottom) look closer to the target (top) than the nearest training photo (middle) does? [Compare 120 and 720 steps](docs/gaussian_splat.md#compare-120-and-720-steps) · [Notebook](notebooks/gaussian_splat.ipynb) · [Code](tinyexp/examples/gaussian_splat_exp.py)

**Image generation: what do 1,000 vs. 32 sampling steps look like?** DDPM and Flow Matching use different methods. Both trained for about 41 minutes on one RTX 4080 with the same network and training budget.

<p align="center">
  <img src="docs/assets/cifar10-cars.png" width="520" alt="Four DDPM samples at 1,000 steps above four Flow Matching samples at 32 steps.">
</p>

[Generate CIFAR-10 images in Colab](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb) · [Pretrained weights](https://huggingface.co/zengarden/tinyexp-cifar10) · [Compare all three methods](docs/sampling.md) · [Train on shapes](notebooks/flow_matching.ipynb)

**Language models: does answering with a number mean the model can add?** After 512 worked examples, MiniMind returned a bare integer on all 128 test questions but got only 20 sums right. Try changing the reward on CPU in Colab, or see the full GPU comparison below.

<p align="center">
  <a href="docs/minimind_arithmetic.md#arithmetic-benchmark"><img src="docs/assets/minimind-arithmetic.png" width="520" alt="MiniMind test results: after arithmetic SFT, PPO and GRPO each got 33 of 128 sums right, mostly on questions without a carry."></a>
</p>

[Change the reward in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/minimind_arithmetic.ipynb) · [Compare replies on CPU](docs/minimind.md#compare-replies-on-cpu) · [Compare four methods](docs/minimind_arithmetic.md#arithmetic-benchmark) · [Run SFT](docs/getting-started.md#fine-tune-minimind-on-one-gpu)

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="which-recipe-should-i-try"></a>

## Recipes by task

**Where next?** After MNIST, [classify shapes with ResNet](docs/getting-started.md#try-resnet-50-without-imagenet) on CPU. For generation, follow [DDPM](docs/ddpm.md) → [Flow Matching](docs/flow_matching.md) → [MeanFlow](docs/meanflow.md). For language models, [teach Tiny GPT to continue a sentence](docs/tiny_gpt.md), then [teach MiniMind to follow instructions and learn from preferences](docs/minimind.md).

[View the full experiment gallery](docs/assets/task-gallery.svg)

| Task | What to try | Hardware |
| :--- | :--- | :--- |
| <a name="image-classification"></a>Image classification | Start with [MNIST digits](#try-mnist-on-cpu) or [ResNet-50 on shapes](docs/getting-started.md#try-resnet-50-without-imagenet). On ImageNet, [DeiT-S reached 79.84% top-1](docs/vit_tp.md#cross-check-record) from scratch in 17h 56m with DDP on 8× H200. | CPU for digits or shapes; GPUs for ImageNet |
| <a name="self-supervised-learning"></a>Self-supervised learning | [Pretrain DINOv1](docs/dinov1.md) on unlabeled images, then use labeled examples to evaluate its frozen features. | CPU for shapes; CUDA GPUs for ImageNet |
| Image–text retrieval | [Train a small CLIP model](docs/clip.md). Can it find a blue triangle after seeing blue circles and red triangles? | Offline on CPU or one CUDA GPU |
| Semantic segmentation | [Train a U-Net with and without skip connections](docs/unet_seg.md). Can it trace a bar just three pixels wide? | Offline shapes on CPU or Facades on one CUDA GPU |
| <a name="image-generation"></a>Image generation | Compare [DDPM and Flow Matching](docs/flow_matching.md#cifar-10-results) on CIFAR-10: same U-Net and training budget, 1,000 denoising steps vs. 32 Euler steps at sampling. For one- or five-step samples, try [Improved MeanFlow](docs/meanflow.md). | CPU for shapes; one CUDA GPU for CIFAR-10 (tested on an RTX 4080) |
| <a name="image-editing"></a>Image editing | Turn facade labels into photos with [pix2pix](docs/pix2pix.md#reproduce-the-published-generator-output), or edit a photo with a text instruction using [InstructPix2Pix LoRA](docs/instruct_pix2pix.md). | CPU for the pix2pix demo; one CUDA GPU for LoRA |
| <a name="language-model-pretraining"></a>Language model pretraining | [Train Tiny GPT from scratch](docs/tiny_gpt.md) on *Alice's Adventures in Wonderland*. Does seeing 64 characters instead of 8 improve next-character predictions? | Source install, then offline on CPU in about 35 s |
| <a name="language-model-fine-tuning-and-alignment"></a>Language model fine-tuning & alignment | [Try arithmetic rewards](docs/minimind_arithmetic.md) or choose a [MiniMind-3 (64M) recipe](docs/minimind.md) for chats, ranked replies or rewards. | CPU for the lab; one BF16-capable CUDA GPU for the full recipes |
| <a name="video-generation"></a>Video generation | [Compare Wan 2.1 before and after 30 and 300 LoRA updates](docs/wan21.md). In this run the disc got smaller but did not move to the right as in the training clips. | One BF16-capable CUDA GPU (tested on RTX 4080) |
| <a name="3d-reconstruction"></a>3D reconstruction | Render new views with [Gaussian splats](docs/gaussian_splat.md#higher-quality-on-one-gpu), or fit a [colored triangle mesh](docs/mesh_fit.md) to multiple views. | CPU for the small examples; one GPU for higher-resolution splats. Only mesh fitting needs PyTorch3D. |

[All recipes and hardware requirements](tinyexp/examples/README.md) · [Distributed Monte Carlo π on CPU](tinyexp/examples/pi_exp.py)

## From CPU to multiple GPUs

The first [MNIST command](#cpu-quickstart) starts two Ray workers with four CPUs each. Each command uses a separate `exp_name` to preserve the CPU checkpoints. To use two CUDA GPUs, choose **one** of the following commands.

**Ray:** keep both workers, request one GPU per worker and select distributed data parallel training (DDP):

```bash
python -m tinyexp.examples.mnist_exp accelerator_cfg.accelerator=ddp ray_cfg.ray_num_gpus_per_worker=1 exp_name=mnist_ray_ddp
```

**torchrun:** PyTorch starts both processes. Set `launcher=mp` so they train directly without starting Ray:

```bash
torchrun --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp accelerator_cfg.accelerator=ddp exp_name=mnist_torchrun_ddp
```

<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[Evaluate the best checkpoint](docs/getting-started.md#run-and-inspect-an-experiment) · [Launch a multi-node run](docs/running-modes.md#static-ray-cluster)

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

[![Main branch CI](https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml/badge.svg?branch=main)](https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml)
[![Main branch coverage](https://codecov.io/gh/HKUST-SAIL/tinyexp/branch/main/graph/badge.svg)](https://codecov.io/gh/HKUST-SAIL/tinyexp)
