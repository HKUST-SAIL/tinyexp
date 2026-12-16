<a name="tinyexp"></a>

# TinyExp · Single-file PyTorch experiments

English · [简体中文](README.zh-CN.md)

TinyExp is a growing encyclopedia of runnable deep learning experiments. Each Python file contains the commands, configuration and training loop. Run it, change one setting and see what happens on held-out data.

**[All experiments and hardware](tinyexp/examples/README.md)** · [Browse by topic](docs/index.md#browse-by-topic) · [Documentation](https://hkust-sail.github.io/tinyexp/) · [Multi-GPU training](#from-cpu-to-multiple-gpus)

<a name="reconstruct-a-3d-duck-on-your-cpu"></a><a name="3d-reconstruction"></a>

## Can a model draw a duck from an angle it has never seen?

[![Four of the 24 training images on the left. On the right, 96 Gaussian splats learn to render four new views.](docs/assets/gaussian-splat-training.gif)](docs/gaussian_splat.md)

The left side shows four training photos. On the right, 96 Gaussian splats learn to render four new views. Try it in a fresh Python environment (tested on 3.12) in a writable directory. The images come with the package, so training works offline and took about **10 seconds on CPU** in our run.

```bash
python -m pip install "tinyexp[pytorch]>=0.2.3"
python -m tinyexp.examples.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png`. Look at the beak in the second column. Which is closer to the target, the nearest training photo or the model's rendering?

[Compare 120 and 720 steps](docs/gaussian_splat.md#compare-120-and-720-steps) · [Orbit the duck in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/gaussian_splat.ipynb) · [Training code](tinyexp/examples/gaussian_splat_exp.py)

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="cpu-quickstart"></a><a name="try-mnist-on-cpu"></a><a name="classify-handwritten-digits-with-mnist"></a><a name="first-experiment-recognize-handwritten-digits"></a><a name="change-one-setting"></a>

## Change one setting on MNIST

**What happens if the learning rate is zero?** With the same installation, train a digit classifier twice in one CPU process. The first run downloads MNIST. The second saves its results separately under `exp_name=mnist_frozen`.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

[![The untrained model guesses zero for all five examples. After training it recognizes 7, 2, 1, 0 and 4.](docs/assets/mnist-before-after.png)](docs/getting-started.md#read-the-results)

Compare the last `eval_metric` in `output/mnist_exp/log.txt` and `output/mnist_frozen/log.txt`. After three passes, our model recognized **98.83%** of 10,000 test digits. At zero learning rate it stayed at **8.42%**. [See both runs](docs/getting-started.md#read-the-results) or [read the training loop](tinyexp/examples/mnist_exp.py).

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="which-recipe-should-i-try"></a><a name="recipes-by-task"></a><a name="three-experiments-to-explore"></a>

## Choose a learning path

<a name="option-b-run-the-bundled-example-from-source-for-development"></a>

[Install from source](docs/getting-started.md#from-source) for the latest experiments, including CLIP, U-Net and Tiny GPT. All three run offline on CPU after installation.

- <a name="image-classification"></a><a name="self-supervised-learning"></a>**From images to pixels.** After MNIST, [classify shapes with ResNet](docs/getting-started.md#try-resnet-50-without-imagenet), then [remove U-Net's skip connections](docs/unet_seg.md). Can it still trace a three-pixel-wide bar?
- <a name="image-editing"></a>**From text to images.** Can [CLIP find a blue triangle](docs/clip.md) when that combination was missing from training? Then [edit a photo with a sentence](docs/instruct_pix2pix.md).
- <a name="language-model-pretraining"></a><a name="language-model-fine-tuning-and-alignment"></a>**From spelling to arithmetic.** [Train Tiny GPT on *Alice*](docs/tiny_gpt.md), then [change MiniMind's reward in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/minimind_arithmetic.ipynb). In [one test](docs/minimind_arithmetic.md#arithmetic-benchmark), it answered all 128 questions with integers but got only 20 sums right.
- <a name="image-generation"></a><a name="video-generation"></a>**From noise to images.** [Compare DDPM, Flow Matching and MeanFlow](docs/sampling.md) at 1,000, 32, five and one sampling steps. [Try the pretrained models in Colab](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb).

[![CIFAR-10 cars generated with 1,000 DDPM steps and 32 Flow Matching steps.](docs/assets/cifar10-cars.png)](docs/flow_matching.md#cifar-10-results)

[Find more topics, including 3D and video](docs/index.md#browse-by-topic) · [Choose by hardware and training time](tinyexp/examples/README.md)

## From CPU to multiple GPUs

Inspect settings with `python -m tinyexp.examples.mnist_exp mode=help`. The default launcher uses two Ray workers. For two CUDA GPUs, choose either Ray or torchrun. Both commands use the [same training file](tinyexp/examples/mnist_exp.py).

```bash
# Ray assigns one GPU to each worker.
python -m tinyexp.examples.mnist_exp accelerator_cfg.accelerator=ddp ray_cfg.ray_num_gpus_per_worker=1 exp_name=mnist_ray_ddp

# torchrun starts both processes. launcher=mp runs the loop directly in each one.
torchrun --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp accelerator_cfg.accelerator=ddp exp_name=mnist_torchrun_ddp
```

<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[Evaluate a checkpoint](docs/getting-started.md#run-and-inspect-an-experiment) · [Choose a launcher](docs/running-modes.md#mode-matrix) · [Launch across machines](docs/running-modes.md#static-ray-cluster)

## Documentation

- <a name="why-tinyexp"></a><a name="how-it-works"></a>[Write an experiment](docs/getting-started.md#how-it-works) · <a name="design-philosophy"></a>[Design](docs/philosophy.md) · [API reference](docs/modules.md)
- <a name="choose-how-workers-are-created"></a>[Environment setup](docs/running-modes.md#common-requirements) · [Redis and tracking](docs/running-modes.md#optional-services) · <a name="codex-skill"></a>[Coding agents](docs/coding-agents.md#use-the-tinyexp-agent-skill)
- <a name="development"></a><a name="contributing"></a>[Contributing](CONTRIBUTING.md) · [Build and release](CONTRIBUTING.md#build-and-release) · <a name="license"></a>[MIT License](LICENSE)

[![Main branch CI](https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml/badge.svg?branch=main)](https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml)
[![Main branch coverage](https://codecov.io/gh/HKUST-SAIL/tinyexp/branch/main/graph/badge.svg)](https://codecov.io/gh/HKUST-SAIL/tinyexp)
