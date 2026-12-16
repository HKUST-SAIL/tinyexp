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
| Recognize handwritten digits and inspect predictions; checkpoints, resume, W&B/Trackio logging | [`mnist_exp.py`](mnist_exp.py) · [results and zero-learning-rate comparison](../../docs/getting-started.md#read-the-results) | MNIST, auto-download | Default: two Ray workers, 8 logical CPUs, 1 min 57 s including download. Single-process CPU and GPU DDP also supported. |
| Start a self-supervised learning experiment: DINOv1 pretraining and frozen-teacher linear evaluation | [`self_supervised/dinov1_exp.py`](self_supervised/dinov1_exp.py) ([recipe](../../docs/dinov1.md)) | unlabeled images for pretraining; labeled splits for the probe; bundled shapes for both | CPU smoke or CUDA DDP |
| Retrieve unseen color–shape combinations with CLIP | [`clip_exp.py`](clip_exp.py) · [rankings and results](../../docs/clip.md) | Generated offline, no downloads | 400 FP32 steps, batch 24. Two CPU threads took 8.47 s with 868 MiB peak RSS. One RTX 4080 took 6.99 s with 24.0 MiB peak CUDA tensor allocation. |
| Segment shapes and facades with U-Net | [`unet_seg_exp.py`](unet_seg_exp.py) · [skip connection comparison](../../docs/unet_seg.md) | Offline shapes or pix2pix Facades (30 MB) | FP32, batch 8. Shapes on two CPU threads took 17.06 s for 300 steps (948 MiB peak RSS). Facades on one RTX 4080 took 28.81 s for 1,500 steps (512 MiB sampled peak process VRAM). |
| Train a class-conditional DDPM from scratch and sample images from an EMA checkpoint | [`ddpm_exp.py`](ddpm_exp.py) ([results](../../docs/ddpm.md)) | five bundled shape images or 32×32 CIFAR-10 | CPU smoke; CIFAR-10 training on RTX 4080: 40 min 32 s, 1,092.3 MiB peak CUDA allocation |
| Learn a class-conditional velocity field and generate images with fixed-step Euler integration | [`flow_matching_exp.py`](flow_matching_exp.py) ([compare with DDPM](../../docs/flow_matching.md#cifar-10-results)) | five bundled shape images or 32×32 CIFAR-10 | CPU smoke; CIFAR-10 training on RTX 4080: 40 min 42 s, 1,092.8 MiB peak CUDA allocation |
| Generate class-conditional images in one or five steps with Improved MeanFlow | [`meanflow/meanflow_exp.py`](meanflow/meanflow_exp.py) ([results](../../docs/meanflow.md)) | five bundled shape images or 32×32 CIFAR-10 | CPU smoke; CIFAR-10 training on RTX 4080: 72 min 37 s, 1,008.5 MiB peak CUDA allocation |
| Translate facade labels to photos with pix2pix; train, resume, or edit with published weights | [`pix2pix_exp.py`](pix2pix_exp.py) ([quickstart](../../docs/pix2pix.md)) | four generated pairs or 256×256 Facades | CPU smoke and pretrained editing; one GPU recommended for full training |
| Edit images with a sentence; compare InstructPix2Pix before and after LoRA fine-tuning | [`instruct_pix2pix_lora_exp.py`](instruct_pix2pix_lora_exp.py) ([quickstart](../../docs/instruct_pix2pix.md)) | four bundled photo edits or a local CSV | one CUDA GPU |
| Pretrain a character GPT and compare 8 vs 64 characters of context | [`tiny_gpt_exp.py`](tiny_gpt_exp.py) · [results and samples](../../docs/tiny_gpt.md) | [Alice's Adventures in Wonderland](assets/tiny_gpt/alice.txt), bundled | Offline. Two CPU threads took 35.06 s with 901 MiB peak RSS. One RTX 4080 took 21.75 s with 53.4 MiB peak CUDA allocation. |
| Fine-tune the bundled MiniMind-3 Dense model | [`minimind/minimind_sft_exp.py`](minimind/minimind_sft_exp.py) | four built-in chats or SFT JSONL | one BF16-capable CUDA GPU |
| Fine-tune MiniMind with LoRA and merge the adapter | [`minimind/minimind_lora_exp.py`](minimind/minimind_lora_exp.py) | four built-in chats or SFT JSONL | one BF16-capable CUDA GPU for training, CPU for merge |
| Continue MiniMind SFT with DPO | [`minimind/minimind_dpo_exp.py`](minimind/minimind_dpo_exp.py) | four built-in preference pairs or DPO JSONL | one BF16-capable CUDA GPU |
| Continue MiniMind SFT with GRPO | [`minimind/minimind_grpo_exp.py`](minimind/minimind_grpo_exp.py) | four built-in chats or RLAIF JSONL | one BF16-capable CUDA GPU |
| Continue MiniMind SFT with PPO | [`minimind/minimind_ppo_exp.py`](minimind/minimind_ppo_exp.py) | four built-in chats or RLAIF JSONL | one BF16-capable CUDA GPU |
| Fine-tune Wan 2.1 T2V 1.3B with LoRA and compare generated videos | [`wan21_lora_exp.py`](wan21_lora_exp.py) · [base vs. 30 and 300 updates](../../docs/wan21.md) | four generated clips or a `video,prompt` CSV | one BF16-capable CUDA GPU; RTX 4080: 1.94 s/update, 10.78 GiB peak reserved during sampling |
| Train 3D Gaussian splats from scratch, render new views and export a splat PLY | [`gaussian_splat_exp.py`](gaussian_splat_exp.py) · [Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/gaussian_splat.ipynb) · [results](../../docs/gaussian_splat.md) | bundled 48px duck, offline-generated 256px duck, or local NeRF Synthetic scene | 48px CPU: 9.65 s including startup; 256px H100: 68 s excluding startup, 231 MiB peak CUDA allocation. No native renderer needed. |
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
