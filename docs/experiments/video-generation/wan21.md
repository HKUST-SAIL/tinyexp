# Fine-tune a video model with Wan 2.1

Can a text-to-video model learn one motion from four short clips? This [single-file experiment](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/video_generation/wan21_lora_exp.py) trains a small set of extra weights (a LoRA adapter) while keeping the original Wan 2.1 T2V 1.3B weights frozen.

![Only the training example moves to the right. The base model and both LoRA outputs show a nearly stationary disc.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/wan-lora-comparison.webp)

**The disc got smaller, but it did not slide.** Top left is one of four synthetic training clips; the other three panels are model outputs. The preview plays at half speed and pauses on the last frame. All clips share the caption “A flat mint-green disc slides from left to right over a dark navy background, fixed camera.”

The training disc travels about 499 pixels to the right. In all three generated videos the disc center moved less than one pixel horizontally from first to last frame. We measured the mean x-coordinate of pixels with green above 120 (out of 255) in the original 832 × 480 videos, each 17 frames at 16 fps. This tests one prompt and one seed, not motion learning in general.

## Run on one GPU

Use a BF16-capable CUDA GPU and a [compatible PyTorch build](../../running-modes.md#common-requirements). Use a separate environment from the local MiniMind recipes: recent Diffusers and Transformers 4.57.6 require incompatible Hub versions. The first run downloads [Wan weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers). Start with 30 training updates to check the workflow:

```bash
python -m pip install "tinyexp[video]==0.3.0"
python -m tinyexp.examples.video_generation.wan21_lora_exp train_cfg.steps=30
python -m tinyexp.examples.video_generation.wan21_lora_exp mode=sample
```

Open `output/wan21_lora_exp/base.mp4` and `output/wan21_lora_exp/lora.mp4` side by side. Both use the same prompt and seed. Only the second uses the adapter. Does the disc move to the right? Do its color and shape stay consistent? A short run does not guarantee an improvement.

## Compare 30 and 300 updates

Resume the 30-step checkpoint in a separate directory. `train_cfg.steps=300` means **270 more updates**. Keep the sampling budget fixed at 40 steps for each video.

```bash
python -m tinyexp.examples.video_generation.wan21_lora_exp exp_name=wan300 resume_from=./output/wan21_lora_exp/last.ckpt train_cfg.steps=300
python -m tinyexp.examples.video_generation.wan21_lora_exp mode=sample exp_name=wan300
```

Compare `output/wan300/lora.mp4` with the two clips from the first run. Both runs use seed 42. The two `base.mp4` files were byte-identical. Watch the disc’s position, not just its color.

On one 16 GiB RTX 4080 (PyTorch 2.11.0, Diffusers 0.43.0), the training loop averaged 1.94 s per update, about 9 min 42 s for 300 updates excluding startup, input preparation and model loading. Sampling both videos took about 5 min 29 s including local weight loading. Peak CUDA memory was 10.71 GiB **allocated** during input encoding, 5.16 GiB **reserved** during training and 10.78 GiB **reserved** during sampling. These are observations, not minimum hardware requirements.

## Try your own clips

Make a CSV with `video,prompt` columns. Paths are relative to the CSV. By default each clip must cover 17 frames at 16 fps and is resized to 832 × 480.

```csv
video,prompt
clips/slide.mp4,A mint disc slides to the right.
```

Use a new run name to keep the first adapter and videos. Set the sampling prompt to match the new clips.

```bash
python -m tinyexp.examples.video_generation.wan21_lora_exp exp_name=my_video video_cfg.manifest=clips.csv
python -m tinyexp.examples.video_generation.wan21_lora_exp mode=sample exp_name=my_video 'sample_cfg.prompt="A mint disc slides to the right."'
```
