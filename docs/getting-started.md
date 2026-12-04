# Getting started

## Install and run MNIST

### From PyPI

For the one-minute quick start, install TinyExp and launch MNIST in an active Python environment.
Download and training time depend on your machine.

```bash
pip install "tinyexp[pytorch]"
python -m tinyexp.examples.mnist_exp launcher=mp
```

MNIST downloads on the first run. The experiment trains on CPU for three epochs, logs test accuracy as `eval_metric`,
and writes `log.txt`, `best.ckpt`, and `last.ckpt` under `./output/mnist_exp/`.

### From source

For the recipes in this checkout, including MiniMind, use the `dev` branch. With Git, `uv`, and `make` installed:

```bash
git clone https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
git switch dev
make install-pytorch
source .venv/bin/activate
```

`make install-pytorch` selects the default PyPI builds. If your GPU needs a particular CUDA, ROCm, or vendor build,
follow the [backend-specific installation instructions](running-modes.md#common-requirements) instead.
Once the environment is active, [run MNIST with its defaults](#run-and-inspect-an-experiment) or
[fine-tune MiniMind](#fine-tune-minimind-on-one-gpu).

## Run and inspect an experiment

Use the active environment’s `python -m` to run a bundled example. `launcher=mp` runs MNIST directly; its default
uses two Ray workers with four CPUs each. To run with those defaults, or change just the batch size:

```bash
python -m tinyexp.examples.mnist_exp
python -m tinyexp.examples.mnist_exp dataloader_cfg.train_batch_size_per_device=16
```

Configuration overrides use Hydra’s `key=value` syntax. Preview the resolved settings with `mode=help`; it exits
without starting workers:

```bash
python -m tinyexp.examples.mnist_exp mode=help
python -m tinyexp.examples.mnist_exp mode=help dataloader_cfg.train_batch_size_per_device=16
```

![Preview the MNIST configuration and override its batch size in the terminal](assets/tinyexp-demo-short.min.gif)

Modes are experiment-specific. In the source checkout, MNIST and ResNet provide `train`/`eval`, Monte Carlo π
provides `run`, and DeiT-S provides `train`/`eval`/`bench`. To evaluate the MNIST checkpoint from your CPU run:

```bash
python -m tinyexp.examples.mnist_exp launcher=mp mode=eval resume_from=./output/mnist_exp/best.ckpt
```

## Fine-tune MiniMind on one GPU

Use the [source installation](#from-source) with a BF16-capable CUDA GPU and CUDA-enabled PyTorch. MiniMind-3 Dense
(64M parameters) comes with a tokenizer and four training chats; the first run downloads pretrained weights from
Hugging Face. In the activated environment:

```bash
uv pip install "transformers==4.57.6" "datasets==3.6.0"
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.minimind.minimind_sft_exp launcher=mp
```

Look for the per-step loss in `./output/minimind_sft_exp/log.txt` and the fine-tuned checkpoint in `last.ckpt`
alongside it. To use your own conversations, set `dataloader_cfg.data_path` to a JSONL file in the same format as
`tinyexp/examples/assets/minimind/sft_smoke.jsonl`.

## Try ResNet-50 without ImageNet

From the [source checkout](#from-source), run one CPU epoch on the bundled shape images: five for training, five for
validation. This exercises the full training loop without a dataset download or Redis server.

```bash
OMP_NUM_THREADS=1 python -m tinyexp.examples.resnet_exp launcher=mp \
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
