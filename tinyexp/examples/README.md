# TinyExp examples

Each example is one runnable file. Its module docstring starts with a run header — `Modes`, `Run`, `Env`,
`Needs`, `Out` — which is the single source of commands for that example (kept valid by
`tests/examples/test_examples_help_smoke.py`). Read the header, not the code, to run an example:

```bash
python -c "import tinyexp.examples.mnist_exp as m; print(m.__doc__)"
python -c "import tinyexp.examples.resnet_exp as m; print(m.__doc__)"
```

For help installing the dependencies listed under `Needs`, see [environment setup](../../docs/running-modes.md#common-requirements).

| You want to... | Start from | Data | Hardware |
| --- | --- | --- | --- |
| Train an MNIST baseline or use it as a template; checkpoints, resume, W&B/Trackio logging | [`mnist_exp.py`](mnist_exp.py) | auto-download | CPU, or GPUs with DDP |
| Start a self-supervised learning experiment: DINOv1 pretraining and frozen-teacher linear evaluation | [`self_supervised/dinov1_exp.py`](self_supervised/dinov1_exp.py) ([recipe](../../docs/dinov1.md)) | unlabeled images for pretraining; labeled splits for the probe; bundled shapes for both | CPU smoke or CUDA DDP |
| Train a class-conditional DDPM from scratch and sample images from an EMA checkpoint | [`ddpm_exp.py`](ddpm_exp.py) ([upstream comparison](../../docs/ddpm.md)) | five bundled shape images or 32×32 CIFAR-10 | CPU smoke or one CUDA GPU |
| Learn a class-conditional velocity field and generate images with fixed-step Euler integration | [`flow_matching_exp.py`](flow_matching_exp.py) ([upstream comparison](../../docs/flow_matching.md#upstream-numerical-comparison)) | five bundled shape images or 32×32 CIFAR-10 | CPU smoke or one CUDA GPU |
| Generate class-conditional images in one or five steps with Improved MeanFlow | [`meanflow/meanflow_exp.py`](meanflow/meanflow_exp.py) ([upstream comparison](../../docs/meanflow.md#upstream-numerical-comparison)) | five bundled shape images or 32×32 CIFAR-10 | CPU smoke or one CUDA GPU |
| Translate facade labels to photos with pix2pix; train, resume, or edit with published weights | [`pix2pix_exp.py`](pix2pix_exp.py) ([quickstart](../../docs/pix2pix.md)) | four generated pairs or 256×256 Facades | CPU smoke and pretrained editing; one GPU recommended for full training |
| Edit images with a sentence; compare InstructPix2Pix before and after LoRA fine-tuning | [`instruct_pix2pix_lora_exp.py`](instruct_pix2pix_lora_exp.py) ([quickstart](../../docs/instruct_pix2pix.md)) | four bundled photo edits or a local CSV | one CUDA GPU |
| Fine-tune the bundled MiniMind-3 Dense model | [`minimind/minimind_sft_exp.py`](minimind/minimind_sft_exp.py) | four built-in chats or SFT JSONL | one BF16-capable CUDA GPU |
| Fine-tune MiniMind with LoRA and merge the adapter | [`minimind/minimind_lora_exp.py`](minimind/minimind_lora_exp.py) | four built-in chats or SFT JSONL | one BF16-capable CUDA GPU for training, CPU for merge |
| Continue MiniMind SFT with DPO | [`minimind/minimind_dpo_exp.py`](minimind/minimind_dpo_exp.py) | four built-in preference pairs or DPO JSONL | one BF16-capable CUDA GPU |
| Continue MiniMind SFT with GRPO | [`minimind/minimind_grpo_exp.py`](minimind/minimind_grpo_exp.py) | four built-in chats or RLAIF JSONL | one BF16-capable CUDA GPU |
| Continue MiniMind SFT with PPO | [`minimind/minimind_ppo_exp.py`](minimind/minimind_ppo_exp.py) | four built-in chats or RLAIF JSONL | one BF16-capable CUDA GPU |
| Fine-tune Wan 2.1 T2V 1.3B with LoRA and compare generated videos | [`wan21_lora_exp.py`](wan21_lora_exp.py) | four generated clips or a `video,prompt` CSV | one BF16-capable CUDA GPU |
| Train 3D Gaussian splats from scratch, render new views and export a splat PLY | [`gaussian_splat_exp.py`](gaussian_splat_exp.py) ([results and gsplat comparison](../../docs/gaussian_splat.md)) | bundled 48px duck, offline-generated 256px duck, or local NeRF Synthetic scene | CPU smoke or one CUDA GPU; no native renderer |
| Fit a sphere to multi-view silhouettes and RGB images, then export the colored mesh | [`mesh_fit_exp.py`](mesh_fit_exp.py) ([results and commands](../../docs/mesh_fit.md)) | tutorial cow, auto-download or local files | CPU or one CUDA GPU with PyTorch3D |
| Estimate π with distributed Monte Carlo (`mode=run`); fastest smoke test, no neural network | [`pi_exp.py`](pi_exp.py) | none | CPU |
| Train ResNet-50 on ImageNet (about 76% top-1 after 90 epochs with DDP); FSDP, HF Accelerate, Redis byte cache, W&B/Trackio logging | [`resnet_exp.py`](resnet_exp.py) | `IMAGENET_HOME` | GPUs (CPU smoke available) |
| Use tensor parallelism; reproduce DeiT-S; benchmark TP vs DDP; W&B/Trackio logging | [`vit_tp_exp.py`](vit_tp_exp.py) ([results and commands](../../docs/vit_tp.md)) | `IMAGENET_HOME` | 2+ GPUs (CPU smoke available) |

Keep each component's configurable fields and its `build_*` method in the same `XXXCfg` class.
`run()` dispatches on `mode`. Check any override with `mode=help` before running. Outputs go to
`<output_root>/<exp_name>/`.

Small files needed at runtime ship under [`assets/`](assets/), grouped by example or dataset.
The [four MiniMind SFT chats](assets/minimind/sft_smoke.jsonl) include the training pair **“Name a color.” → “Blue.”**

The ResNet and ViT TP CPU demos share [`imagenet_smoke`](assets/imagenet_smoke/), a synthetic ImageFolder dataset
with five shape classes and one JPEG per class in each split. Use `dataloader_cfg.demo_data=true` with the other
settings in each example's run header. Image generation demos can reuse the same 32×32 RGB files with their own
pixel transforms. The directory names provide labels for class-conditioned sampling. Use this tiny set to check
loading, training and sampling, or to overfit a few examples as a sanity check.

Sample training images: ![Circle](assets/imagenet_smoke/train/circle/circle.jpg) ![Cross](assets/imagenet_smoke/train/cross/cross.jpg) ![Triangle](assets/imagenet_smoke/train/triangle/triangle.jpg)
