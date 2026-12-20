# Self-supervised learning with DINOv1

[DINOv1](https://arxiv.org/abs/2104.14294) learns a vision transformer (ViT) from images alone. The student sees two global crops and several smaller local crops of each image. Its target is the centered, sharpened output of a teacher on a **different** global view of the same image. After each optimizer step, the teacher weights move toward the student weights by exponential moving average (EMA). The center tracks the mean teacher logits across all workers.

The experiment module `tinyexp.examples.self_supervised.dinov1_exp` supports pretraining and two evaluations:

| Mode | Data | What learns | What to inspect |
| --- | --- | --- | --- |
| `train` | Images anywhere under `train/`, including loose files; no annotations or `val/` needed | Student backbone and projection head | DINO loss and the EMA teacher in `last.ckpt` |
| `linear_eval` | `train/<class>/` and `val/<class>/`, with matching class names | A new linear classifier on the frozen teacher backbone | Validation top-1/top-5 and the best probe in `linear_probe/best.ckpt` |
| `knn_eval` | The same labeled splits | No fitted parameters: validation images vote over labeled training neighbors | Weighted 20-NN validation top-1 |

## ImageNet-1k results

The baseline is the official DINO README’s [Vanilla DINO training](https://github.com/facebookresearch/dino/tree/main#vanilla-dino-training-sauropod) recipe for ViT-S/16 pretrained for 100 epochs. TinyExp used a global batch of 512. Both evaluations used the same final EMA teacher, all 1,281,167 training images and all 50,000 validation images.

| Evaluation | TinyExp top-1 | Official vanilla DINO top-1 | TinyExp − official (percentage points) |
| --- | ---: | ---: | ---: |
| Weighted 20-NN (`T=0.07`) | 69.59% (34,795/50,000) | 69.3% | +0.29 |
| Linear probe, best (epoch 94/100) | 73.92% | 74.0% | −0.08 |
| Linear probe, last (epoch 100/100) | 73.90% | 74.0% | −0.10 |

The final TinyExp linear probe reached 91.41% top-5.

## Try both stages on CPU

From a [`dev` checkout](../../getting-started.md#from-source), run `python -m pip install -e ".[vit]"` in your active environment. The CPU example needs no Ray or Redis. Inspect the full configuration or pretrain a two-block ViT for one step on the five bundled training shapes:

```bash
python -m tinyexp.examples.self_supervised.dinov1_exp mode=help
OMP_NUM_THREADS=1 python -m tinyexp.examples.self_supervised.dinov1_exp \
  output_root=./output-dino-smoke launcher=mp accelerator_cfg.accelerator=cpu dataloader_cfg.demo_data=true \
  dataloader_cfg.num_workers=0 dataloader_cfg.batch_size_per_device=5 \
  model_cfg.image_size=64 model_cfg.embed_dim=48 model_cfg.depth=2 \
  model_cfg.hidden_dim=64 model_cfg.out_dim=128 \
  dataloader_cfg.local_size=32 dataloader_cfg.local_crops=2 \
  train_cfg.epochs=1 train_cfg.warmup_epochs=0
```

Fit a linear head on the labeled training shapes and score the five held-out shapes. The probe reads the backbone dimensions from the checkpoint; there is no need to repeat the model overrides.

```bash
OMP_NUM_THREADS=1 python -m tinyexp.examples.self_supervised.dinov1_exp \
  output_root=./output-dino-smoke launcher=mp accelerator_cfg.accelerator=cpu dataloader_cfg.demo_data=true \
  dataloader_cfg.num_workers=0 mode=linear_eval probe_cfg.epochs=1 \
  resume_from=./output-dino-smoke/dinov1_exp/last.ckpt
```

Look for `DINO loss` and `Linear probe` in `./output-dino-smoke/dinov1_exp/log.txt`. With only five classes, top-5 is always 100%.

## ImageNet recipe

Set `IMAGENET_HOME` or `dataloader_cfg.data_root` to the dataset root. Pretraining needs only `train/`, which can contain loose images. Both evaluations need labeled `train/` and `val/` splits; these can come from a different dataset than the one used for pretraining.

```bash
torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp
torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp \
  mode=linear_eval resume_from=./output/dinov1_exp/last.ckpt
torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp \
  mode=knn_eval resume_from=./output/dinov1_exp/last.ckpt
```

| Setting | Pretraining default |
| --- | --- |
| Backbone and head | ViT-S/16 (384 channels, 12 blocks, 6 heads); 3-layer MLP, normalized 256-dimensional bottleneck, 65,536 prototypes |
| Views | 2 × 224² covering 40–100% of the image area, 8 × 96² covering 5–40% |
| Temperatures | Student 0.1; teacher 0.04; center momentum 0.9 |
| Optimizer | FP32 AdamW, 64 images per rank, base LR `0.0005 × global_batch / 256` |
| Schedule | 100 epochs, 10 warmup epochs, then cosine LR toward `1e-6`; cosine weight decay 0.04 → 0.4 and teacher momentum 0.996 → 1 |

Without `torchrun`, `python -m tinyexp.examples.self_supervised.dinov1_exp` defaults to Ray with one GPU and nine CPUs per worker. For one GPU without Ray, pass `launcher=mp`.

**Optional Redis cache (off by default).** Enable it on slow shared filesystems to cache the original image bytes from `train/` and `val/`. Random crops and color transforms are recomputed on every access. Ray manages Redis itself; for `torchrun`, use the project wrapper:

```bash
tinyexp-run-with-redis -- torchrun --standalone --nproc-per-node=8 \
  -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp \
  redis_cfg.redis_cache_enabled=true
```

Set `redis_cfg.redis_cache_max_memory` to the total cache budget in GiB. A missing or unavailable entry falls back to the image file. See [Redis ownership](../../running-modes.md#redis-helper-lifecycle-in-multi-node-jobs) for externally managed caches.

### Checkpoints and evaluation

- Pretraining writes `<output_root>/<exp_name>/last.ckpt` every `train_cfg.save_every` epochs (default 10) and at the final epoch. `model_state_dict` holds the student; `extra_state` holds the teacher, center, model configuration and steps per epoch. The checkpoint also includes AdamW state, completed epoch and global step.
- To continue an interrupted pretraining run, repeat its command with `resume_from=/path/to/last.ckpt`. Keep the data, model, batch size, worker topology, seed and schedule the same to continue the same trajectory. Training restarts at the next epoch.
- Linear evaluation concatenates normalized CLS tokens from the teacher’s last four blocks (all blocks on a shallower model). It trains the classifier for 100 epochs with momentum SGD and a cosine LR. `linear_probe/best.ckpt` stores the head with the highest validation top-1, its class names, block count and source checkpoint path. Keep the pretraining checkpoint alongside the probe to reuse it.
- k-NN uses the **final block only**, with a deterministic resize and center crop for both splits. Each validation feature is compared against every L2-normalized training feature. The nearest 20 vote with weight `exp(cosine_similarity / 0.07)` (all neighbors for a smaller dataset). Sampler padding is discarded before scoring.
