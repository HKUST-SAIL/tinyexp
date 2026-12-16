# TinyExp

[简体中文](index.zh-CN.md)

Train a PyTorch model, change one setting and compare the results. Each experiment keeps its commands, configuration and training loop in one Python file.

**[Start with MNIST](getting-started.md#install-and-run-mnist)** · [Browse by topic](#browse-by-topic) · [All experiments by hardware](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/README.md)

## Try an offline CPU experiment

[Install from source](getting-started.md#from-source) for all four, or [try the duck from PyPI](gaussian_splat.md#run-offline-on-cpu). Times are for one measured run after installation.

<div class="grid cards" markdown>

-   **[CLIP](clip.md)** · 8 s

    [![CLIP ranks the blue triangle first, ahead of a green triangle and a blue circle.](assets/preview-clip.png)](clip.md)

    Can it find a blue triangle after seeing blue circles and red triangles?

-   **[Gaussian splatting](gaussian_splat.md)** · 10 s

    [![Four new views rendered by the trained model.](assets/preview-duck.png)](gaussian_splat.md)

    Can 96 colored blobs render a duck from four new angles?

-   **[U-Net](unet_seg.md)** · 17 s

    [![Input, truth, predictions without and with skips, and remaining errors in red.](assets/preview-unet.png)](unet_seg.md)

    Can U-Net trace a three-pixel-wide bar without skip connections?

-   **[Tiny GPT](tiny_gpt.md)** · 35 s

    [![The model assigns 96.38% probability to e after Alic with 64 characters of context.](assets/preview-tiny-gpt.svg)](tiny_gpt.md)

    Does a longer context help predict the next letter in *Alice*?

</div>

## Browse by topic

- **Image Understanding** — Can a model recognize an object and trace its outline? Classify [digits](getting-started.md#read-the-results) or [shapes](getting-started.md#try-resnet-50-without-imagenet), then [label every pixel](unet_seg.md). Explore [DINOv1 without labels](dinov1.md) or [DeiT-S on ImageNet](vit_tp.md).
- **Image and Video Generation** — How can a model turn noise into a picture or make a scene move? [Compare three methods for generating images](sampling.md), [turn a label map into a facade photo](pix2pix.md) or [teach Wan a motion](wan21.md).
- **3D Vision** — Can you reconstruct an object from photos taken at different angles? Represent it with [Gaussian splats](gaussian_splat.md) or a [triangle mesh](mesh_fit.md), then view it from a new angle.
- **Language Models** — How does a model go from finishing a sentence to answering a question? [Predict the next character with Tiny GPT](tiny_gpt.md). Then [train MiniMind, a small language model, to continue text](minimind_pretrain.md), [teach it to follow instructions](minimind.md) and [reward correct answers to addition problems](minimind_arithmetic.md).
- **Vision and Language** — Can a model use a sentence to find or change a picture? [Retrieve an image with CLIP](clip.md) or [edit one with InstructPix2Pix](instruct_pix2pix.md).

<a id="what-you-get"></a><a id="running-experiments"></a><a id="features"></a>

## Run and write experiments

- **One GPU?** [Compare training costs on an RTX 4080](sampling.md#training-cost-and-limits) or [check memory use for MiniMind](minimind.md#what-did-the-runs-cost).
- [Inspect settings and reload a checkpoint](getting-started.md#run-and-inspect-an-experiment) or [choose a launcher for multiple GPUs or machines](running-modes.md#mode-matrix).
- [Read the MNIST training loop](getting-started.md#how-it-works), [explore the design](philosophy.md) or [look up an interface](modules.md).

<a id="design-philosophy"></a><a id="install-the-codex-skill"></a><a id="use-the-tinyexp-agent-skill"></a><a id="documentation-for-coding-agents"></a>

[Set up the TinyExp agent skill](coding-agents.md#use-the-tinyexp-agent-skill) · [Documentation checks](coding-agents.md#documentation-checks-and-invariants)
