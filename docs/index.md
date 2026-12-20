---
title: Single-file PyTorch experiments on CPU
---

# TinyExp

[简体中文](index.zh-CN.md)

**One file. One CPU. One minute.**

Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.

**[Reconstruct a duck on CPU](experiments/3d-vision/gaussian_splat.md#run-offline-on-cpu)** from 24 images. Our default run took **10 seconds** on one CPU thread after installation. Open [the Python file](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/vision_3d/gaussian_splat_exp.py) and [halve the initial splat size](experiments/3d-vision/gaussian_splat.md#try-your-own-idea). Does the beak look sharper from a new angle?

[Browse by topic](#browse-by-topic) · [All experiments by hardware](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/README.md)

<a id="try-an-offline-cpu-experiment"></a>

## One-minute CPU lab

[Install TinyExp 0.3.0 from PyPI](getting-started.md#from-pypi) to train and evaluate all six models offline. DQN needs the `rl` extra. [Timings](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/README.md#cpu-experiments) cover one default run per experiment after installation on one or two Intel Xeon Silver 4314 threads. Your times will vary.

**[Try a trained TinyVLM in your browser](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?color=orange&shape=diamond&cover=12&lang=en)** without installing anything. Hide one more column of pixels. Does the caption still match the color and shape answers?

In Colab, [train TinyVLM](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/tiny_vlm.ipynb) or [orbit a 3D duck](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/gaussian_splat.ipynb).

<div class="grid cards" markdown>

-   **[CLIP](experiments/vision-language/clip.md)** · 8 s

    [![CLIP ranks the blue triangle first, ahead of a green triangle and a blue circle.](assets/preview-clip.png)](experiments/vision-language/clip.md)

    Can it find a blue triangle after seeing blue circles and red triangles?

-   **[Gaussian splatting](experiments/3d-vision/gaussian_splat.md)** · 10 s

    [![Four new views rendered by the trained model.](assets/preview-duck.png)](experiments/3d-vision/gaussian_splat.md)

    Can 96 colored blobs render a duck from four new angles?

-   **[U-Net](experiments/image-understanding/unet_seg.md)** · 17 s

    [![Input, truth, predictions without and with skips, and remaining errors in red.](assets/preview-unet.png)](experiments/image-understanding/unet_seg.md)

    Can U-Net trace a three-pixel-wide bar without skip connections?

-   **[Tiny GPT](experiments/language-models/tiny_gpt.md)** · 35 s

    [![The model assigns 96.38% probability to e after Alic with 64 characters of context.](assets/preview-tiny-gpt.svg)](experiments/language-models/tiny_gpt.md)

    Does a longer context help predict the next letter in *Alice*?

-   **[TinyVLM](experiments/vision-language/tiny_vlm.md)** · 25 s

    [![Questions and predictions before and after swapping images](assets/tiny-vlm.png)](experiments/vision-language/tiny_vlm.md)

    Does the answer change when you swap the image but keep the question?

-   **[DQN on CartPole](experiments/reinforcement-learning/dqn.md)** · 18 s

    [![CartPole scores with and without replay over five seeds](assets/dqn-replay.png)](experiments/reinforcement-learning/dqn.md)

    Can the cart balance if it learns only from its last 32 steps?

</div>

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

- **One GPU?** [Compare training costs on an RTX 4080](experiments/image-generation/sampling.md#training-cost-and-limits) or [check memory use for MiniMind](experiments/language-models/minimind.md#what-did-the-runs-cost).
- [Inspect settings and reload a checkpoint](getting-started.md#run-and-inspect-an-experiment) or [choose a launcher for multiple GPUs or machines](running-modes.md#mode-matrix).
- [Read the MNIST training loop](getting-started.md#how-it-works), [explore the design](philosophy.md) or [look up an interface](modules.md).

<a id="design-philosophy"></a><a id="install-the-codex-skill"></a><a id="use-the-tinyexp-agent-skill"></a><a id="documentation-for-coding-agents"></a>

[Set up the TinyExp agent skill](coding-agents.md#use-the-tinyexp-agent-skill) · [Documentation checks](coding-agents.md#documentation-checks-and-invariants)
