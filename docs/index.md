---
title: Single-file PyTorch experiments on CPU
image: assets/tinyexp.png
---

# TinyExp

**One file. One CPU. One minute.** · [简体中文](index.zh-CN.md)

Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.

**Try a model in your browser.** No install needed.<br>
[Tiny GPT: Predict the next word in *Alice* →](https://hkust-sail.github.io/tinyexp/play/tiny-gpt/)<br>
[TinyVLM: Hide one more column of pixels →](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/)

**[Reconstruct a 3D duck from 24 photos](experiments/3d-vision/gaussian_splat.md#run-offline-on-cpu).** After installation, one default run took [**10 seconds**](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md#cpu-experiments) on one Intel Xeon Silver 4314 thread.

[![Four training photos on the left. On the right, the model learns to draw the duck from four new angles.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-training.webp)](experiments/3d-vision/gaussian_splat.md#run-offline-on-cpu)

You can reuse PyTorch and TorchVision. On a fresh Linux or Windows setup, [install CPU builds first](getting-started.md#cpu-only-pytorch) to skip GPU downloads.

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png`. Look at the second column. Which puts the beak closer to the target in the top row: the training photo in the middle or the reconstruction below?

**What if you stop early?** Append `train_cfg.steps=120 exp_name=duck120` to the training command. Open `output/duck120/comparison.png` and [compare the beak after 120 and 720 steps](experiments/3d-vision/gaussian_splat.md#compare-120-and-720-steps).

[Read the Python file](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py) · [Installation guide](getting-started.md#from-pypi) · [Browse by topic](#browse-by-topic) · [All experiments by hardware](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md)

<a id="try-an-offline-cpu-experiment"></a>

## One-minute CPU lab

### Playground

Try a trained model in your browser. Both run on your device without installation.

<div class="grid cards" markdown>

-   **[Tiny GPT · Complete a word →](https://hkust-sail.github.io/tinyexp/play/tiny-gpt/)**

    Give it half a line from *Alice in Wonderland*. What did it learn in 750 more steps?

-   **[TinyVLM · Ask about a picture →](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/)**

    Hide one more column of pixels. Does it still see an orange diamond?

</div>

### Six experiments to train on CPU

The cards show results from seed 42. Open a tutorial to change one condition and check whether the result holds.

All six train and evaluate offline after installation. [Timings](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md#cpu-experiments) cover one default run per experiment on one or two Intel Xeon Silver 4314 threads. Times and scores can vary across machines and PyTorch versions.

<div class="grid cards" markdown>

-   **[CLIP](experiments/vision-language/clip.md)** · 8 s

    [![CLIP ranks the blue triangle first, ahead of a green triangle and a blue circle.](assets/preview-clip.png)](experiments/vision-language/clip.md)

    On unseen color–shape pairs, text-to-image top-1 accuracy rose from **53.6% to 97.9%** between 50 and 400 steps.

-   **[Gaussian splatting](experiments/3d-vision/gaussian_splat.md)** · 10 s

    [![Four new views rendered by the trained model.](assets/preview-duck.png)](experiments/3d-vision/gaussian_splat.md)

    On four new views, 96 splats beat the nearest training photo: **22.46 vs. 18.64 dB** PSNR.

-   **[U-Net](experiments/image-understanding/unet_seg.md)** · 17 s

    [![Input, truth, predictions without and with skips, and remaining errors in red.](assets/preview-unet.png)](experiments/image-understanding/unet_seg.md)

    Skip connections cut boundary error from **14.64% to 5.10%**. Did thin bars benefit as much?

-   **[Tiny GPT](experiments/language-models/tiny_gpt.md)** · 35 s

    [![The model assigns 96.38% probability to e after Alic with 64 characters of context.](assets/preview-tiny-gpt.svg)](experiments/language-models/tiny_gpt.md)

    Longer context helped across the chapter, but the probability of `e` after `Alic` fell from **98.26% to 96.38%**.

-   **[TinyVLM](experiments/vision-language/tiny_vlm.md)** · 25 s

    [![Questions and predictions before and after swapping images](assets/tiny-vlm.png)](experiments/vision-language/tiny_vlm.md)

    Shuffling the images cut caption accuracy on unseen pairs from **86.5% to 4.2%**.

-   **[DQN on CartPole](experiments/reinforcement-learning/dqn.md)** · 18 s

    [![CartPole scores with and without replay over five seeds](assets/dqn-replay.png)](experiments/reinforcement-learning/dqn.md)

    Without experience replay, the score fell from **141.4 to 25.5** in the last 900 updates. What if you stopped early?

    Install `tinyexp[rl]` for DQN.

</div>

**In Colab:** [Train TinyVLM](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb) or [orbit the duck](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb).

## Browse by topic

- **Image Understanding** — Can a model recognize an object and trace its outline? Classify [digits](getting-started.md#read-the-results) or [shapes](getting-started.md#try-resnet-50-without-imagenet), then [label every pixel](experiments/image-understanding/unet_seg.md). Explore [DINOv1 without labels](experiments/image-understanding/dinov1.md) or [DeiT-S on ImageNet](experiments/image-understanding/vit_tp.md).
- **Image Generation** — [Compare three ways to turn noise into images](experiments/image-generation/sampling.md) or [turn a label map into a facade photo](experiments/image-generation/pix2pix.md).
- **Video Generation** — Can a model learn a motion from four short clips? [Fine-tune Wan 2.1](experiments/video-generation/wan21.md) and compare the videos before and after training.
- **3D Vision** — Can you reconstruct an object from photos taken at different angles? Represent it with [Gaussian splats](experiments/3d-vision/gaussian_splat.md) or a [triangle mesh](experiments/3d-vision/mesh_fit.md), then view it from a new angle.
- **Language Models** — How does a model go from finishing a sentence to answering a question? [Predict the next character with Tiny GPT](experiments/language-models/tiny_gpt.md). Then [train MiniMind to continue text](experiments/language-models/minimind_pretrain.md) and [teach it to follow instructions](experiments/language-models/minimind.md). Try [rewarding correct sums](experiments/language-models/minimind_arithmetic.md) or [teaching it to add two products using tools](experiments/language-models/minimind_agent.md).
- **Vision and Language** — [Find an image with CLIP](experiments/vision-language/clip.md), [ask TinyVLM about it](experiments/vision-language/tiny_vlm.md), or [edit a photo with InstructPix2Pix](experiments/vision-language/instruct_pix2pix.md).
- **Audio** — [Spot a keyword (KWS)](experiments/audio/speech_commands.md) over the sound of washing dishes. [Transcribe repeated words (ASR)](experiments/audio/asr.md), then [turn the transcript back into speech (TTS)](experiments/audio/tts.md).
- **Reinforcement Learning** — [Train a cart to balance a pole with DQN](experiments/reinforcement-learning/dqn.md). How long can it balance if it learns only from the last 32 steps?

<a id="what-you-get"></a><a id="running-experiments"></a><a id="features"></a>

## Run and write experiments

- [Change one line in the duck experiment](experiments/3d-vision/gaussian_splat.md#try-your-own-idea) or [inspect settings and reload a checkpoint](getting-started.md#run-and-inspect-an-experiment).
- [Read the MNIST training loop](getting-started.md#how-it-works), [explore the design](philosophy.md) or [look up an interface](modules.md).
- [Compare training costs on an RTX 4080](experiments/image-generation/sampling.md#training-cost-and-limits), [check memory use for MiniMind](experiments/language-models/minimind.md#what-did-the-runs-cost) or [choose a launcher for multiple GPUs or machines](running-modes.md#mode-matrix).

<a id="design-philosophy"></a><a id="install-the-codex-skill"></a><a id="use-the-tinyexp-agent-skill"></a><a id="documentation-for-coding-agents"></a>

[Set up the TinyExp agent skill](coding-agents.md#use-the-tinyexp-agent-skill) · [Documentation checks](coding-agents.md#documentation-checks-and-invariants)
