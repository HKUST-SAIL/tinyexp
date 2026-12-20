# Changelog

## [0.3.1] - 2026-12-20

**Lightweight by default.** Run the CPU lab without Ray, Redis, W&B, Trackio or Accelerate. Start with `python -m pip install "tinyexp[pytorch]"`. Use `tinyexp[rl]` for all six experiments, including DQN.

### Upgrading from 0.3.0

- Run `python -m pip install -U "tinyexp[pytorch]"` to upgrade. In fresh environments, add the integrations you use explicitly. Ray, Redis, W&B and Trackio are no longer core dependencies. The `pytorch`, `rl` and `vit` extras no longer install Accelerate.
- For MNIST, run `python -m tinyexp.examples.mnist_exp launcher=mp` in one process or install `tinyexp[pytorch,ray]` for the default two workers. For `accelerate launch` or `HFAccelerator`, install `tinyexp[pytorch,accelerate]`.
- To reproduce the previous integration set, run `python -m pip install -U "tinyexp[pytorch,accelerate,ray,redis,wandb,trackio]"`. Trackio requires Python 3.10+.

### Added and fixed

- `python -m pip install "tinyexp[all]"` installs all declared runtime extras, including Ray and video dependencies. See the [installation guide](https://hkust-sail.github.io/tinyexp/getting-started/#all-extras) for platform limits and experiment-specific requirements.
- CPU runs no longer import tensor-parallel APIs that are missing from older PyTorch builds. The six offline experiments were verified with PyTorch 2.3.1 CPU and TorchVision 0.18.1 CPU.
- Missing optional packages now point to the extra needed by the selected experiment. The bilingual quick start shows how to compare two runs without overwriting the baseline.

## [0.3.0] - 2026-12-20

**One file. One CPU. One minute.** Train a model, inspect its predictions and change one line to test your own idea. All six [CPU experiments](https://hkust-sail.github.io/tinyexp/#one-minute-cpu-lab) now run from PyPI without a Git checkout.

### Quick start

Use compatible PyTorch and TorchVision builds (CPU or GPU). In a fresh Linux or Windows environment, [install CPU-only PyTorch first to skip GPU downloads](docs/getting-started.md#cpu-only-pytorch).

```bash
python -m pip install "tinyexp[pytorch]==0.3.0"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png` to see four new views of the duck. For all six experiments, use `tinyexp[rl]==0.3.0` instead to include Gymnasium for DQN.

### Added

- Train Tiny GPT on *Alice's Adventures in Wonderland*, retrieve image–text pairs with CLIP, segment thin shapes with U-Net, balance a pole with DQN and answer visual questions with TinyVLM. These five experiments join the 3D Gaussian splatting duck. All six train and evaluate offline after installation.
- Compare a baseline with a one-line algorithm change in each English and Chinese starter tutorial. [Try the trained TinyVLM in a browser](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/) or train it yourself in Colab.
- Explore MiniMind pretraining and multi-step tool use, keyword spotting, speech recognition and speech synthesis. See the [experiment catalog](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.0/tinyexp/examples/README.md) for data and hardware requirements.

### Breaking changes

Experiment modules are grouped by topic. For example, replace `python -m tinyexp.examples.gaussian_splat_exp` with `python -m tinyexp.examples.vision_3d.gaussian_splat_exp`. Apply the same change to Python imports. Paths below are relative to `tinyexp.examples`.

Default run directory names are unchanged. `mnist_exp` and `pi_exp` stay at the top level. The [0.3.0 notebooks](https://github.com/HKUST-SAIL/tinyexp/tree/v0.3.0/notebooks) use the new paths. For an older notebook, keep its 0.2.3 pin until you update its imports.

| Previous module | New module |
| --- | --- |
| `resnet_exp` | `image_understanding.resnet_exp` |
| `vit_tp_exp` | `image_understanding.vit_tp_exp` |
| `gaussian_splat_exp` | `vision_3d.gaussian_splat_exp` |
| `mesh_fit_exp` | `vision_3d.mesh_fit_exp` |
| `ddpm_exp` | `image_generation.ddpm_exp` |
| `flow_matching_exp` | `image_generation.flow_matching_exp` |
| `meanflow.meanflow_exp` | `image_generation.meanflow.meanflow_exp` |
| `meanflow.dit` | `image_generation.meanflow.dit` |
| `pix2pix_exp` | `image_generation.pix2pix_exp` |
| `wan21_lora_exp` | `video_generation.wan21_lora_exp` |
| `instruct_pix2pix_lora_exp` | `vision_language.instruct_pix2pix_lora_exp` |
| `minimind.*` | `language_models.minimind.*` |

If you used the development branch, also update `clip_exp` to `vision_language.clip_exp`, `unet_seg_exp`
to `image_understanding.unet_seg_exp` and `tiny_gpt_exp` to `language_models.tiny_gpt_exp`.

## [0.2.3] - 2026-12-09

### Added

- Reconstruct a toy duck on CPU with 3D Gaussian Splatting. The wheel includes all 24 training images, four held-out views and their camera poses, and the example exports a comparison image and a splat PLY.
- Run the pix2pix, InstructPix2Pix LoRA and DINOv1 recipes from the package.

### Changed

- Group the CPU duck and MNIST quickstarts together in both GitHub READMEs, with one task table for choosing a recipe and its hardware.
- Check the CPU duck from the installed wheel and verify its comparison image and splat PLY before upload.
- Compare DDPM and Flow Matching samples side by side with the same CIFAR-10 U-Net and training budget.

### Fixed

- Locate the bundled duck camera poses from the installed package when rendering from outside the checkout. Keep MNIST on a single CPU training process when following the batch-size walkthrough.

## [0.2.2] - 2026-12-07

### Added

- Train and sample class-conditional DDPM, Flow Matching and Improved MeanFlow models on CIFAR-10, or run the bundled shapes examples on CPU.
- Fit a mesh to multiple views with PyTorch3D and compare the reconstructed geometry and vertex colors with the reference.

### Changed

- Added a [Simplified Chinese README](README.zh-CN.md), updated both READMEs with matching taglines and language links, and documented how to keep the two versions in sync.
- Migrated the documentation to Zensical and grouped experiment guides by task, including a guide to MiniMind fine-tuning and alignment (#38).

### Fixed

- Updated the PyPI project and documentation links, added an installable CPU example to the package description, and checked both DDPM and Flow Matching from the built wheel before upload (#39).
- Enabled GitHub Pages deployments from the `docs` branch and after successful releases.

## [0.2.1] - 2026-12-05

### Added

- Added mixed-precision training across accelerators, FSDP support for the ResNet recipe, and a tensor-parallel DeiT-S recipe (#30).
- Added MiniMind recipes for SFT, LoRA, DPO, PPO, and GRPO, plus a Wan 2.1 LoRA video training recipe (#36).
- Added Trackio and SwanLab experiment tracking and SOCKS proxy support for the SwanLab extra (#33).
- Bundled a synthetic ImageNet dataset for CPU smoke runs.
- Added Redis authentication and bound the Ray dashboard to the loopback interface by default (#34).

### Changed

- Reorganized the README around training tasks and expanded the experiment, launcher, and accelerator documentation (#35).

### Fixed

- Bound NCCL collectives to rank devices and applied autocast in `prepare_model` for mixed-precision runs.
- Hardened config, checkpoint, and launcher handling and restored Python 3.9 configuration support for the tensor-parallel ViT example.
- Logged tracker metrics at `global_step`, named tracker runs after `exp_name`, and flattened nested SwanLab settings for the local dashboard.

## [0.1.4] - 2026-09-05


### Added

- harden distributed execution and add Python 3.14 support (#29)


### Changed

- ✏️ update usage docs and demo assets


### Fixed

- 🐛 avoid Python 3.14 Ray shutdown tracker errors

- 🐛 preserve final Ray run output


## [0.1.3] - 2026-08-25


### Fixed

- harden distributed execution and expand run-mode coverage (#27)

- 🐛 fix Ray topology before actor creation (#28)

- 🐛 avoid duplicated help configuration output


## [0.1.2] - 2026-08-08


### Fixed

- run_with_redis: single-node local Redis no longer fails with "--node-rank must be < --node-count" when a multi-machine launcher exports NODE_RANK>=1; the rank guard now only applies to multi-node cluster mode


## [0.1.1] - 2026-08-08


### Changed

- simplify experiment configs and expose Ray orchestration  (#26)


## [0.1.0] - 2026-07-15


### Added

- 🎸 update readme

- add Ray and Redis distributed launch support (#25)


### Changed

- Support continue train, support ckpt saving and loading (#24)


## [0.0.5] - 2026-03-06


### Added

- 🎸 update readme, add more introduction and gif


### Changed

- 🤖 update readme


### Fixed

- 🐛 warning of ray resource_tracker and gloo_socket_ifname


## [0.0.4] - 2026-02-26


### Added

- 🎸 integrate git-cliff changelog automation


## [0.0.3] - 2026-02-26

### Added
- Automatically derive experiment name from the entrypoint script. (#23)

## [0.0.2] - 2026-01-19

### Added
- Automatically acquire `exp_class`. (#21)
- Add template for experiment launch. (#20)

### Fixed
- Minor fixes. (#22)
- Fix redis utils and improve coverage. (#19)

## [0.0.1] - 2025-12-24

### Added
- Initial release.
