<a name="tinyexp"></a>

# TinyExp

English · [简体中文](README.zh-CN.md)

Read the training loop, change a setting and rerun the same PyTorch file.

[DDPM vs. Flow Matching](docs/flow_matching.md#cifar-10-results) · [LoRA on a 64M language model](docs/minimind.md#train-and-merge-a-lora-adapter) · [3D Gaussian Splatting](docs/gaussian_splat.md)

## Reconstruct a 3D duck on your CPU

Fit 96 Gaussian splats to 24 small images of a toy duck. The top row shows four views held out of training; the bottom row is what the model rendered from those same camera angles.

[![Four held-out views of a toy duck (top) and the corresponding CPU reconstructions (bottom).](docs/assets/gaussian-splat-duck-cpu-views.png)](docs/gaussian_splat.md#run-offline-on-cpu)

**Run it on CPU.** The images and camera poses come with TinyExp; there are no extra datasets or pretrained weights to download.

```bash
python -m pip install "tinyexp[pytorch]>=0.2.3"
python -m tinyexp.examples.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png` to see your result. The `scene.ply` beside it opens in a Gaussian splat viewer. [Read the trainer](tinyexp/examples/gaussian_splat_exp.py) · [Try your own camera angles](docs/gaussian_splat.md#your-own-cameras-or-images)

<a name="pick-a-task"></a><a name="example-experiments"></a>

## Run a recipe

| Task | Runnable examples | Hardware to start with |
| :--- | :--- | :--- |
| Image classification | [MNIST](#try-mnist-on-cpu) · [ResNet-50 (shapes)](docs/getting-started.md#try-resnet-50-without-imagenet) · [ResNet-50 (ImageNet)](tinyexp/examples/resnet_exp.py) · [DeiT-S](docs/vit_tp.md#usage) | CPU for MNIST and shapes; GPUs for the full ImageNet recipes |
| Self-supervised learning | [DINOv1: pretrain a ViT and evaluate its frozen features](docs/dinov1.md) | CPU for bundled shapes; CUDA GPUs for ImageNet |
| Image generation | [Class-conditional DDPM](docs/ddpm.md#full-cifar-10-experiment) · [Conditional Flow Matching](docs/flow_matching.md) · [Improved MeanFlow](docs/meanflow.md) | CPU for bundled shapes or one CUDA GPU for CIFAR-10 |
| Image editing | [Facade labels to photos with pix2pix](docs/pix2pix.md) · [Instruction editing with InstructPix2Pix LoRA](docs/instruct_pix2pix.md) | CPU for the pix2pix demo; one CUDA GPU for LoRA |
| Language model fine-tuning & alignment | [MiniMind-3 Dense (64M)](docs/minimind.md): [SFT](docs/getting-started.md#fine-tune-minimind-on-one-gpu) · [LoRA](tinyexp/examples/minimind/minimind_lora_exp.py) · [DPO](tinyexp/examples/minimind/minimind_dpo_exp.py) · [GRPO](tinyexp/examples/minimind/minimind_grpo_exp.py) · [PPO](tinyexp/examples/minimind/minimind_ppo_exp.py) | One BF16-capable CUDA GPU |
| Video generation | [Wan 2.1 T2V 1.3B (LoRA)](tinyexp/examples/wan21_lora_exp.py) | One BF16-capable CUDA GPU |
| 3D reconstruction | [3D Gaussian splatting from posed images](docs/gaussian_splat.md) · [Mesh fitting with PyTorch3D](docs/mesh_fit.md) | CPU smoke or one GPU for higher-resolution splats; only mesh fitting needs PyTorch3D |

**Read a minimal trainer:** [MNIST](tinyexp/examples/mnist_exp.py) shows training, evaluation, and checkpoint resume in one file; [MiniMind SFT](tinyexp/examples/minimind/minimind_sft_exp.py) shows the loop for supervised fine-tuning on chat data.

[All recipes and hardware requirements](tinyexp/examples/README.md) · [Distributed Monte Carlo π on CPU](tinyexp/examples/pi_exp.py)

<details>
<summary>See the task gallery</summary>

![Task gallery: classification, DINOv1 crops, DDPM and Flow Matching samples, photo edits, MiniMind chats, Wan video frames, Gaussian splats and a reconstructed mesh.](docs/assets/task-gallery.svg)

</details>

## Which recipe should I try?

<a name="image-classification"></a>**Image classification.** Use the ten bundled shapes without a dataset download, or MNIST to measure accuracy on held-out digits. To compare tensor and data parallelism, see [DeiT-S](docs/vit_tp.md#cross-check-record): 79.84% ImageNet top-1 in 17h 56m on eight H200 GPUs. [Multi-node training](docs/running-modes.md#static-ray-cluster)

<a name="self-supervised-learning"></a>**Self-supervised learning.** Use DINOv1 when you have images without labels. The student learns to match its moving-average teacher across crops of the same image. A separate linear probe measures how well the frozen features distinguish labeled classes.

<a name="image-generation"></a>**Image generation.** The gallery shows the automobile row from two CIFAR-10 models trained on one RTX 4080. With the same seed (42) and guidance (CFG 3), DDPM takes 1,000 denoising steps and Flow Matching takes 32 Euler steps. [See all 40 samples per method and reproduce both grids.](docs/flow_matching.md#cifar-10-results) Try Improved MeanFlow to generate a class in one or five steps.

<a name="image-editing"></a>**Image editing.** [Turn a Facades label map into a photograph](docs/pix2pix.md#reproduce-the-published-generator-output) to reproduce the gallery result. For edits such as “Give the photo a warm sepia tone,” [compare InstructPix2Pix before and after LoRA fine-tuning](docs/instruct_pix2pix.md).

<a name="language-model-fine-tuning-and-alignment"></a>**Language models.** Start with SFT to fine-tune on four example chats and save a checkpoint. Choose LoRA to train and merge a small adapter, DPO if you have preferred and rejected replies, or GRPO/PPO to train with a reward model.

<a name="video-generation"></a>**Video generation.** Fine-tune Wan 2.1 with LoRA on four synthetic clips ([preview one](docs/assets/wan-demo-training-clip.gif)), or supply your own clips and captions in a `video,prompt` CSV. Sample the base model and the adapter with the same prompt and seed to compare their MP4 outputs.

<a name="3d-reconstruction"></a>**3D reconstruction.** The gallery shows four held-out views from the [single-GPU Gaussian splatting recipe](docs/gaussian_splat.md#higher-quality-on-one-gpu), trained on 96 native 256×256 images. Try the [48px CPU version](docs/gaussian_splat.md#run-offline-on-cpu) for a quick offline run. The adjacent mesh-fitting example compares the target cow, the CPU result and the [full 20-view fit](docs/mesh_fit.md#full-tutorial-comparison).

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a>

## Try MNIST on CPU

```bash
pip install "tinyexp[pytorch]"
python -m tinyexp.examples.mnist_exp launcher=mp
```

MNIST downloads on the first run. After three epochs, `./output/mnist_exp/log.txt` shows the test accuracy and
`best.ckpt` in the same directory holds the best model. See the guide to
<a name="option-b-run-the-bundled-example-from-source-for-development"></a>[install from source](docs/getting-started.md#from-source),
<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[inspect or override settings and evaluate a checkpoint](docs/getting-started.md#run-and-inspect-an-experiment).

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
