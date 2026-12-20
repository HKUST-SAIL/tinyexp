# DeiT-S with Tensor Parallelism (`vit_tp_exp`)

## Measured on 2× RTX 4080 (DeiT-S, 224, AMP)

| Parallel strategy | Batch per rank | Step time | Effective images/s | Peak memory per GPU |
| --- | ---: | ---: | ---: | ---: |
| Data parallel (DDP=2) | 256 | 294.7 ms | 1,737 | 13.44 GB |
| Tensor parallel (TP=2) | 256 | 841.0 ms | 304 | 8.61 GB |
| Tensor parallel (TP=2) | 384 | 1,262.5 ms | 304 | 12.87 GB |

At batch 256 per rank, TP saved 4.83 GB per GPU and delivered 17% of DDP throughput. DDP ranks process distinct images while TP ranks share a batch. On these 16 GB cards, DDP ran out of memory at batch 288 and TP at 512.

**ImageNet accuracy.** Evaluating the official checkpoint gave 79.82% top-1 at TP=1 and 79.81% at TP=2. A separate 300-epoch run trained from scratch with **DDP on 8× H200** and reached **79.84% top-1 in 17 h 56 min**. [Cross-check record](#cross-check-record)

## Data preparation

Point `IMAGENET_HOME` or `dataloader_cfg.data_root` (default `./data/imagenet/`) at an ImageNet-1k directory:

```
<root>/train/<wnid>/*.JPEG    # 1.28M images, 1000 class dirs (full training)
<root>/val/<wnid>/*.JPEG      # 50k images (eval-only cross-check)
```

## Usage

From the [source checkout](../../getting-started.md#from-source), install the ViT dependencies with `python -m pip install -e ".[vit]"`.
On `dev`, use `.[vit,ray]` for the Ray commands below. Add `trackio` for local metrics or `redis` for the byte cache.

Full recipe (2 GPUs, TP=2, official defaults: 300 epochs, AdamW wd 0.05, cosine with
5-epoch warmup, mixup 0.8/cutmix 1.0, repeated augmentation):

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp
```

View training and evaluation metrics locally with Trackio:

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp trackio_cfg.enable_trackio=true
TRACKIO_DIR=./output/trackio trackio show --project TinyExp
```

With a custom `output_root`, set `TRACKIO_DIR` to `<output_root>/trackio` when opening the dashboard.
Training records `train_loss`, `train_lr`, `test_loss`, `test_acc1`, `test_acc5`, `epoch`, and
`n_parameters`; standalone eval records `test_loss`, `test_acc1`, and `test_acc5`. Accuracy is
reported in percent. `mode=bench` runs without tracker initialization.

Eval-only against the official checkpoint (accuracy cross-check, expects 79.8 ± 0.1):

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp mode=eval \
    module_cfg.pretrained_from=https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth
```

Throughput / memory benchmark (compare against DDP by overriding the accelerator):

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp mode=bench
python -m tinyexp.examples.image_understanding.vit_tp_exp mode=bench accelerator_cfg.accelerator=ddp
```

CPU smoke test (no ImageNet, ray 2 workers x 2 CPUs, gloo TP=2). The batch overrides are required:
`fake_data` has 64 samples and the default batch of 256 with `drop_last=True` yields no training step:

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp dataloader_cfg.fake_data=true dataloader_cfg.input_size=32 \
    dataloader_cfg.train_batch_size_per_device=8 dataloader_cfg.val_batch_size_per_device=8 \
    module_cfg.img_size=32 module_cfg.num_classes=10 epochs=1 max_train_steps=4 \
    ray_cfg.ray_num_gpus_per_worker=0.0 ray_cfg.ray_num_cpus_per_worker=2
```

Full 300-epoch training on many GPUs (e.g. 8×H200/H800 single node, DDP — DeiT-S has
6 heads and cannot shard over TP=8), with the Redis byte cache for slow shared
filesystems (D7; the ray mixin starts the Redis shards itself):

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp accelerator_cfg.accelerator=ddp \
    ray_cfg.ray_num_worker=8 redis_cfg.redis_cache_enabled=true redis_cfg.redis_cache_max_memory=300
```

Recipe note (global batch / lr): the official linear rule `lr × global_batch / 512`
is applied verbatim — the default 2×256=512 gives lr 5e-4 (the same scaling point as
the official 1024 @ 1e-3), and the 8×256=2048 H200 run below used lr 2e-3.

## Cross-check record

| Check | Setup | Result |
| --- | --- | --- |
| L1. Numerical equivalence | CPU/Gloo, FP32, `tests/examples/test_vit_tp_exp.py` | TP=2 logits and one-step gradients match a single process at `atol=1e-5`. Split and official fused QKV forward outputs match at `atol=1e-6`. |
| L2. Official checkpoint | 50,000 ImageNet validation images | Top-1 / top-5 was **79.82% / 94.95%** at TP=1 and **79.81% / 94.94%** at TP=2. The reference top-1 was 79.8%. |
| L3. Train from scratch | 300 epochs, DDP on 8× H200 | **79.84% top-1 / 94.99% top-5** in 17 h 56 min. The paper reports 79.8% / ~95.0%. |
| L4. Throughput and memory | Bench mode on 2× RTX 4080 | TP used less memory per GPU and DDP processed more images per second. [Benchmark measurements](#measured-on-2-rtx-4080-deit-s-224-amp) |

The L3 run used a global batch of 2048, learning rate `2e-3` and the Redis byte cache. Each epoch took about 3.5 minutes including full validation. Top-1 accuracy rose from 58.6% at epoch 45 to 69.7% at 113, 74.1% at 181, 78.4% at 249 and 79.84% at 299. `<output_root>/<exp_name>/` holds the per-epoch `log.txt` and the `last.ckpt` and `best.ckpt` checkpoints in official fused-QKV layout.

Two engine hardenings landed with this example, each held by a regression test:
`DDPAccelerator.reduce` stages CPU tensors through the device so nccl
metric-sync works at epoch boundaries, and `store_and_run_exp` resolves the
canonical importable twin of a `python -m` `__main__` class so ray ships it by
reference (robust against cluster agents that replace `builtins.print` after
import).

Redis cache behavior measured on the L3 run: `RASampler(num_repeats=3)` visits
~1/3 unique indices per epoch, so the cache fills over ~3 epochs to the full
1,281,167-key train set (6 shards × 213,528); once warm, data time drops to
~0.6 ms/step and steps run at ~0.25 s.

## Why DeiT-S (and not DeiT-Ti)

Tensor parallelism shards attention on head boundaries. DeiT-S has 6 heads, so each of two ranks gets 3. DeiT-Ti’s 3 heads cannot split evenly across two ranks. DeiT-S has 22,050,664 parameters and its official 300-epoch recipe reaches 79.8% top-1 on ImageNet validation.

## Ported sources (pinned)

| Component | Source |
| --- | --- |
| Vision transformer blocks, attention, MLP and patch embedding | timm `vision_transformer` configured for timm 0.3.2 DeiT behavior, with a local split-QKV attention implementation |
| Factory hyperparameters and checkpoint URL | facebookresearch/deit `models.py` at `7e160fe4` |
| Train/eval loops, transforms, `RASampler` and `MetricLogger` | DeiT `engine.py`, `main.py`, `datasets.py`, `samplers.py` and `utils.py` at the same commit |
| Mixup, transforms, loss scaling and scheduling | timm >= 1.0 |

`TPAccelerator` wraps PyTorch’s `ColwiseParallel` for `attn.q/k/v` and `mlp.fc1`, and `RowwiseParallel` for `attn.proj` and `mlp.fc2`. Attention runs locally per head with `scaled_dot_product_attention`, using FlashAttention on supported CUDA devices.

## Sanctioned deviations (each covered by a test)

| Change from the official DeiT recipe | Effect |
| --- | --- |
| D1. Split `attn.qkv` into `q`, `k` and `v` | Sharding follows head boundaries. `convert_fused_qkv_to_split` and `convert_split_qkv_to_fused` translate weights so saved checkpoints retain the official layout. |
| D2. Reshape attention with `-1` | Each TP rank uses its local shape. At TP=1 the shapes match the official implementation. |
| D3. Add `mode=bench` | Measures synthetic throughput and memory independently of training. |
| D4. Disable EMA at TP>1 | An EMA copy holds full weights and would require expensive per-step gathers. |
| D5/D6. Share input batches and the RNG seed across TP ranks | TP collectives require identical inputs. The upstream `seed + rank` applies to DDP data sharding. |
| D7. Optionally cache JPEG bytes in Ray-managed Redis | The cache preserves `ImageFolder` samples byte for byte. Failed cache writes fall back to disk. Off by default. |
| D8. Reject an empty train dataloader | If `drop_last=True` drops every sample, TinyExp raises `ValueError` before training. |
| D9. Optionally publish rank-zero epoch and evaluation metrics to W&B or Trackio | Metrics match the JSON log. Trackio writes to `<output_root>/trackio`. Trackers finish before accelerator cleanup, including on exceptions. Off by default. |
