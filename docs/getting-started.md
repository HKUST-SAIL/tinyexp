# Getting started

For a first offline run, [reconstruct a 3D duck on CPU](experiments/3d-vision/gaussian_splat.md#run-offline-on-cpu). This guide goes further: [train a digit classifier](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/mnist_exp.py) twice and compare predictions with and without learning. MNIST downloads on the first run. Allow several minutes for the comparison.

## Install and run MNIST

Use a fresh Python environment (tested on 3.12) and a writable directory. Choose **one** installation, then [train on one CPU process](#single-process). If you already installed TinyExp for another tutorial, go straight to the training commands.

### From PyPI

TinyExp 0.3.0 includes MNIST and the [six offline CPU experiments](index.md#one-minute-cpu-lab). On Linux or Windows, the first command installs CPU-only PyTorch. Skip it on macOS or if you already have compatible PyTorch and TorchVision builds. For DQN, replace `pytorch` with `rl` in the second command.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install "tinyexp[pytorch]==0.3.0"
```

### From source

To edit the algorithms, use Git to check out the release that matches the tutorials. For ongoing development, replace `v0.3.0` with `dev`. If you already have the checkout, run only the last line from its root. For DQN, use `.[rl]`.

```bash
git clone --depth 1 --branch v0.3.0 https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python -m pip install -e ".[pytorch]"
```

`--depth 1` downloads only the selected snapshot. Omit it for a full clone, or run `git fetch --unshallow` later to fetch the history.

**On `dev`**, install CPU-only PyTorch first as [above](#from-pypi) on Linux or Windows. Then `python -m pip install -e ".[rl]"` covers all six CPU experiments without Ray, Redis, W&B or Trackio. Use `.[pytorch]` if you skip DQN. Version 0.3.0 still installs these integrations by default (Trackio on Python 3.10+).

**Testing an idea?** The editable install uses the Python files in your checkout. Run the default first, edit one line and repeat the training command with a new `exp_name` to keep both results. Restore the original line before trying the rest of the tutorial.

You can now [choose an experiment](index.md#browse-by-topic) or continue with MNIST below. For a specific CUDA, ROCm or vendor build, see [environment setup](running-modes.md#common-requirements).

## Single process

After [installation](#install-and-run-mnist), train a digit classifier. The first command downloads MNIST and trains for three epochs. The optional second run keeps the seed and launcher fixed but sets the learning rate to zero. Compare the two `eval_metric` scores in [the results](#read-the-results).

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

## Two Ray workers

On `dev`, run `python -m pip install -e ".[pytorch,ray]"` in the checkout first. Single-process MNIST and `torchrun` work without Ray.

With eight logical CPUs, you can try the default launcher instead. Use a separate working directory if you want to keep both sets of outputs.

```bash
python -m tinyexp.examples.mnist_exp
python -m tinyexp.examples.mnist_exp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

## Read the results

![Ten test digits with predicted and true labels after three epochs.](assets/mnist-predictions.png)

Open `output/mnist_exp/predictions.png`. **Pred** is the predicted digit (green for a match, red for a mistake). **True** is the dataset label. The preview shows up to ten digits from the first test batch on rank 0. The default two-worker run splits the test set between workers, so its preview shows every other digit, starting at index 0. The score covers both workers.

In the terminal or `output/mnist_exp/log.txt`, look for:

- `epoch`: one pass through the training set. The three passes are numbered 0, 1 and 2.
- `loss`: the training error on the current batch. Lower is better, but individual batches vary.
- `lr`: the learning rate, which controls how far the model updates its weights.
- `eval_metric`: accuracy on all 10,000 test digits. Higher is better.

Compare the last three `eval_metric` lines in `output/mnist_exp/log.txt` and `output/mnist_frozen/log.txt`. Reusing a name appends to the log and replaces the image and checkpoints (`last.ckpt` and `best.ckpt`). Use a new `exp_name` to keep previous files.

We separately evaluated the initial weights before any updates. The first logged accuracy comes **after** the first pass (epoch 0). Zero updates does not mean zero accuracy: some guesses are already correct.

| Run | Before training | Epoch 0 | Epoch 1 | Epoch 2 | Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default (two Ray workers) | 8.42% | 98.44% | 98.86% | 98.86% | 1 min 57 s |
| Single process | 8.42% | 98.11% | 98.72% | 98.83% | 3 min 58 s |
| Single process, zero learning rate | 8.42% | 8.42% | 8.42% | 8.42% | 3 min 37 s |

![With no updates, the model guesses zero on most of these same ten images.](assets/mnist-frozen.png)

All runs used seed 42, 32 images per worker, an Intel Xeon Silver 4314, Python 3.12.10 and PyTorch 2.11.0. The default run used Ray 2.58.0 with four logical CPUs per worker. Its time includes Ray startup, the first MNIST download, training, evaluation, export and shutdown, but not package installation. Reloading the final checkpoint reproduced 98.86% on all 10,000 test images.

The two [single-process runs](#single-process) used two CPU cores and excluded dataset preparation (14.5 s). Compare those two runs to isolate the learning rate. The default run uses a larger global batch and a different initial learning rate, so the timings are not a controlled speed comparison.

## Run and inspect an experiment

![A terminal session shows the MNIST configuration before and after a batch-size override](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tinyexp-demo-short.webp)

These examples use `launcher=mp` for one CPU training process. To try a different batch size, run the second command instead of the first:

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp dataloader_cfg.train_batch_size_per_device=16
```

Configuration overrides use Hydra’s `key=value` syntax. Preview the resolved settings with `mode=help`; it exits
without starting workers:

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=help
python -m tinyexp.examples.mnist_exp launcher=mp mode=help dataloader_cfg.train_batch_size_per_device=16
```

Evaluate the best checkpoint from your CPU run.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=eval resume_from=./output/mnist_exp/best.ckpt
```

Modes vary by experiment. MNIST and ResNet provide `train` and `eval`, Monte Carlo π provides `run`, and DeiT-S also provides `bench`.
To try MNIST with two local Ray workers instead, see [local Ray workers](running-modes.md#local-ray-workers).

## Fine-tune MiniMind on one GPU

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

## Try ResNet-50 without ImageNet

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
