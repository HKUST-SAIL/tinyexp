# Getting started

![A terminal session shows the MNIST configuration before and after a batch-size override](assets/tinyexp-demo-short.min.gif)

## Install and run MNIST

### From PyPI

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.mnist_exp launcher=mp
```

After three CPU epochs, open `./output/mnist_exp/log.txt` and look for `eval_metric` (test accuracy).
The same directory holds `best.ckpt` and `last.ckpt`. The first run downloads MNIST.

DDPM and Flow Matching are included in TinyExp **0.2.2**. If you have 0.2.1, upgrade with `python -m pip install --upgrade "tinyexp[pytorch]"` to run either recipe.

### From source

To install the CPU duck and MNIST recipes together, use the `dev` branch. In an active Python environment with Git available:

```bash
git clone --branch dev https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python -m pip install -e ".[pytorch]"
```

From an existing checkout, run only the install line. You can now [reconstruct the duck](gaussian_splat.md#run-offline-on-cpu) or [run MNIST on CPU](#run-and-inspect-an-experiment). For automatic GPU backend selection with `make install-pytorch`, or a specific CUDA, ROCm or vendor build, see [environment setup](running-modes.md#common-requirements).
For other tasks, [try pix2pix on four offline facade pairs](pix2pix.md#run-on-cpu-without-downloads) or [fine-tune MiniMind on one GPU](#fine-tune-minimind-on-one-gpu).

## Run and inspect an experiment

Keep `launcher=mp` to use one CPU training process, as in the quickstart. To try a different batch size, run the second command instead of the first:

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

Use a BF16-capable CUDA GPU and CUDA-enabled PyTorch in the [source environment](#from-source).

```bash
uv pip install "transformers==4.57.6" "datasets==3.6.0"
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.minimind.minimind_sft_exp launcher=mp
```

The first run downloads pretrained MiniMind-3 Dense weights (64M parameters) from Hugging Face. The tokenizer and four training chats are bundled.
Look for the per-step loss in `./output/minimind_sft_exp/log.txt` and the fine-tuned checkpoint in `last.ckpt`
alongside it. To use your own conversations, set `dataloader_cfg.data_path` to a JSONL file in the same format as
`tinyexp/examples/assets/minimind/sft_smoke.jsonl`.

For adapter training, preference pairs or reward-scored replies, see [Language model fine-tuning and alignment with MiniMind](minimind.md).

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
