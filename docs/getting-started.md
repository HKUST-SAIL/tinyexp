# Getting started

Start with a 3D duck. The training images are included. Already ran it? [Change the number of steps](experiments/3d-vision/gaussian_splat.md#compare-120-and-720-steps) or [try a learning rate of zero on handwritten digits](#single-process).

<a id="install-and-run-mnist"></a>

## From PyPI

Use an active Python environment (tested on 3.12) and a writable directory. Keep your existing PyTorch and TorchVision, CPU or GPU. On a fresh Linux or Windows setup, [install CPU builds first](#cpu-only-pytorch) to skip GPU downloads.

Using Python 3.15 or seeing a Ray installation error? [Use this alternative install](#without-ray). Only have `torch`? [Match TorchVision first](#pytorch-versions).

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png`. Look at the beak in the second column. [Which image is closer to the target](experiments/3d-vision/gaussian_splat.md#run-offline-on-cpu), the training photo or the reconstruction?

This installation covers MNIST and five [offline experiments](index.md#one-minute-cpu-lab). For DQN as well, replace `pytorch` with `rl` in the install command.

[Installation help](#installation-options) · [Upgrade TinyExp](#upgrade-tinyexp) · [Edit the source](#from-source) · [Choose dependencies](#all-extras)

<a id="single-process"></a>

## Can a model learn with a learning rate of zero?

Train a [handwritten digit classifier](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/mnist_exp.py) for three passes through MNIST. The first run downloads the dataset. Allow several minutes for both runs. `launcher=mp` runs training in one CPU process.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
```

Open `output/mnist_exp/predictions.png`. **Pred** is the prediction (green for a match, red for a mistake). **True** is the dataset label.

![Ten test digits with predicted and true labels after three epochs.](assets/mnist-predictions.png)

Now start from the same seed and set the learning rate to zero. A new `exp_name` keeps the first run's files intact.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

## Read the results

Open `output/mnist_frozen/predictions.png`. With no weight updates, our model guessed zero for most of these digits.

![Predictions with zero learning rate on the same ten images.](assets/mnist-frozen.png)

Compare the last three `eval_metric` lines in `output/mnist_exp/log.txt` and `output/mnist_frozen/log.txt`. They measure accuracy on all 10,000 test digits. The first logged score comes **after** the first pass (epoch 0). We measured the initial score separately.

| Learning rate | Before training | Epoch 0 | Epoch 1 | Epoch 2 | Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 8.42% | 98.11% | 98.72% | 98.83% | 3 min 58 s |
| Zero | 8.42% | 8.42% | 8.42% | 8.42% | 3 min 37 s |

Both runs used seed 42, batches of 32, two Intel Xeon Silver 4314 cores, Python 3.12.10 and PyTorch 2.11.0. Times exclude dataset preparation (14.5 s). With zero learning rate, the model still guessed some digits correctly, but its accuracy never improved.

## Run and inspect an experiment

To check a change without training, add `mode=help`. Compare the batch size in these two configurations:

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=help
python -m tinyexp.examples.mnist_exp launcher=mp mode=help dataloader_cfg.train_batch_size_per_device=16
```

![A terminal session shows the MNIST configuration before and after a batch-size override](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tinyexp-demo-short.webp)

To train with 16 images per batch, remove `mode=help` and choose a new name. Reusing a name appends to the log and replaces the images and checkpoints.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp dataloader_cfg.train_batch_size_per_device=16 exp_name=mnist_batch16
```

In the log, `epoch` counts passes through the data, `loss` measures error on the current batch and `lr` is the learning rate. `last.ckpt` stores the latest training state. To evaluate the best model from the **original** run, load `best.ckpt`:

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=eval resume_from=./output/mnist_exp/best.ckpt
```

[Read the training loop](#how-it-works) · [Try another CPU experiment](index.md#one-minute-cpu-lab) · [Train with two workers](#two-ray-workers)

## Installation options

### CPU-only PyTorch

**Optional, only for a fresh Linux or Windows environment.** Run this once **before** installing TinyExp. Skip this step on macOS or if you already have PyTorch, including a GPU build.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Return to [the duck](#from-pypi) or your chosen tutorial and run its installation and training commands. On Python 3.15, use the [alternative install](#without-ray) below.

<a id="without-ray"></a>

### Python 3.15 or a missing Ray package

`No matching distribution found for ray` can occur because TinyExp 0.3.0 requires Ray, but Ray 2.61.0 has no CPython 3.15 wheel on PyPI. For CPU experiments, use this pinned snapshot **instead of** the 0.3.0 install. It skips Ray and works with compatible PyTorch and TorchVision on Linux x86-64 (tested on Python 3.15.2). For DQN, replace `pytorch` with `rl`.

```bash
python -m pip install "tinyexp[pytorch] @ https://codeload.github.com/HKUST-SAIL/tinyexp/zip/8a865d00af23bcb09c4b671643b4f1dd80673f16"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Skip the PyPI install line in other CPU tutorials and run the experiment command directly. This snapshot still installs Accelerate. For MNIST, use [one process](#single-process). If you need Ray, use a separate environment with a compatible Python version such as 3.12.

### Upgrade TinyExp

In a fresh environment, pip selects the latest compatible release. If TinyExp is already installed, pip normally keeps it. To upgrade a PyPI installation, run:

```bash
python -m pip install -U "tinyexp[pytorch]"
```

For DQN, replace `pytorch` with `rl`. If an older installation reports `No module named 'tinyexp.examples.vision_3d'`, upgrade and retry the duck command. See the [module migration table](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.0/CHANGELOG.md#breaking-changes) for paths that changed after 0.2.3.

<a id="pytorch-versions"></a>

### PyTorch and TorchVision versions

If you have only `torch`, choose [matching TorchVision builds](https://pytorch.org/get-started/previous-versions/) for your PyTorch version and backend before installing TinyExp. For CUDA, ROCm or vendor builds, see [environment setup](running-modes.md#common-requirements).

**`cannot import name 'DTensor'` on CPU?** Install the [`dev` source](#from-source) to skip the tensor-parallel backend. We ran all six CPU experiments on Python 3.12 with PyTorch 2.3.1 CPU, TorchVision 0.18.1 CPU and NumPy 1.26.4.

### From source

To edit an algorithm, check out the tag matching your installed version (for example, `v0.3.0`). For development or a [Python version without Ray](#without-ray), use `dev` instead. If you already have the checkout, run only the last line from its root. For DQN, use `.[rl]`.

```bash
git clone --depth 1 --branch v0.3.0 https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python -m pip install -e ".[pytorch]"
```

The editable install uses the Python files in your checkout. Run the default first, [change one line in the duck experiment](experiments/3d-vision/gaussian_splat.md#try-your-own-idea) and repeat with a new `exp_name` to keep both results. Restore the original line before trying the rest of the tutorial.

<a id="all-extras"></a>

### Choose an installation: core, PyTorch or all runtime extras

On `dev`, `.[pytorch]` covers five CPU experiments and `.[rl]` covers all six without Accelerate, Ray, Redis, W&B or Trackio. If [Ray is unavailable](#without-ray), use one of these two options. Both PyPI 0.3.0 and `dev`'s `all` require Ray.

| Goal | PyPI | `dev` checkout |
| --- | --- | --- |
| Framework without PyTorch | `pip install tinyexp` | `pip install -e .` |
| Recommended first run | `pip install "tinyexp[pytorch]"` | `pip install -e ".[pytorch]"` |
| All runtime extras | For 0.3.0: `pip install "tinyexp[pytorch,rl,vit,video,swanlab]"` | `pip install -e ".[all]"` |

Use `pip install "tinyexp[all]"` **only after a release provides `all`**. With 0.3.0, pip can warn that the extra is missing and still finish without installing the extras. The [Ray-free snapshot](#without-ray) also lacks `all`.

`all` includes the video stack but excludes development and documentation tools. Trackio requires Python 3.10+ and is skipped on 3.9. To add just one integration, [choose the extras you need](running-modes.md#common-requirements).

Check each experiment's run header for additional requirements. Mesh fitting needs a matching PyTorch3D build. Use a separate environment for MiniMind recipes that pin a different Transformers version. GPU drivers and services such as Redis Server are installed separately.

## Further experiments

### Two Ray workers

On `dev`, run `python -m pip install -e ".[pytorch,ray]"` in the checkout first. Single-process MNIST and `torchrun` work without Ray.

With eight logical CPUs, try the default MNIST launcher in a separate working directory to preserve the single-process results.

```bash
python -m tinyexp.examples.mnist_exp
python -m tinyexp.examples.mnist_exp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

The preview shows every other test digit from worker 0. Accuracy covers both workers. The first command reached 98.44%, 98.86% and 98.86% over three epochs. Reloading the last checkpoint reproduced 98.86%.

On the [same machine](#read-the-results), Ray 2.58.0 used four logical CPUs and 32 images per worker. The 1 min 57 s includes startup, download, training, evaluation, export and shutdown. The global batch size and initial learning rate also changed, so this is not a controlled speed comparison. [Configure local workers](running-modes.md#local-ray-workers).

### Fine-tune MiniMind on one GPU

MiniMind is a small language model. This example starts with a base model trained to continue text and shows it four conversations to teach it how to answer questions. Training on example answers is called **supervised fine-tuning (SFT)**. You can also [train the base model yourself](experiments/language-models/minimind_pretrain.md).

Use a BF16-capable CUDA GPU and CUDA-enabled PyTorch in a [dedicated Python 3.12 environment](experiments/language-models/minimind.md#compare-replies-on-cpu). The local recipes use Transformers 4.57.6. Do not install it into the Wan or Colab environment. For CPU-only training, [try the arithmetic lab](experiments/language-models/minimind_arithmetic.md).

```bash
python -m pip install "datasets==3.6.0"
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_sft_exp launcher=mp
```

The first run downloads pretrained MiniMind-3 Dense weights (64M parameters) from Hugging Face. The tokenizer and four training chats are bundled.
Look for the per-step loss in `./output/minimind_sft_exp/log.txt` and the fine-tuned checkpoint in `last.ckpt`
alongside it. To use your own conversations, set `dataloader_cfg.data_path` to a JSONL file in the same format as
`tinyexp/examples/assets/minimind/sft_smoke.jsonl`.

Next, [compare ways to reward a reply](experiments/language-models/minimind.md#choose-a-training-signal) or [let MiniMind call a multiplication tool](experiments/language-models/minimind.md#train-with-a-tool).

### Try ResNet-50 without ImageNet

From the [source checkout](#from-source), run one CPU epoch on the bundled shape images: five for training, five for
validation. This exercises the full training loop without a dataset download or Redis server.

```bash
OMP_NUM_THREADS=1 python -m tinyexp.examples.image_understanding.resnet_exp launcher=mp \
  accelerator_cfg.accelerator=cpu redis_cfg.redis_cache_enabled=false \
  dataloader_cfg.demo_data=true max_train_epochs=1 \
  dataloader_cfg.train_batch_size_per_device=5 dataloader_cfg.val_batch_size_per_device=5 \
  dataloader_cfg.train_data_worker_per_gpu=0 dataloader_cfg.val_data_worker_per_gpu=0
```

The validation score is in `./output/resnet_exp/log.txt`, beside `last.ckpt` and `best.ckpt`.

## How it works

1. Define an experiment class that inherits from `TinyExp`.
2. Keep the model, data, optimizer, and scheduler configurations in nested dataclasses.
3. Implement `run()` and the training and evaluation helpers in that same experiment definition.
4. Run the module and override individual settings from the command line.

Training helpers can depend on `tinyexp.tiny_engine.accelerator.AcceleratorProtocol`: CPU, DDP, and Hugging Face
Accelerate backends share methods for model preparation, reduction, synchronization, and cleanup. See the
[API reference](modules.md) for the interfaces and the [design philosophy](philosophy.md) for why the loop stays
in your experiment.
