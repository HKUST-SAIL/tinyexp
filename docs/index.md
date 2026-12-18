# TinyExp

[简体中文](index.zh-CN.md)

Train a PyTorch model, change one setting and compare the results. Each experiment keeps its commands, configuration and training loop in one Python file.

**[Start with MNIST](getting-started.md#install-and-run-mnist)** · [Browse by topic](#browse-by-topic) · [All experiments by hardware](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/README.md)

## Try an offline CPU experiment

[Install from source](getting-started.md#from-source) for all four, or [try the duck from PyPI](experiments/3d-vision/gaussian_splat.md#run-offline-on-cpu). Times are for one measured run after installation.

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
