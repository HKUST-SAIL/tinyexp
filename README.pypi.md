# TinyExp: Single-File PyTorch Experiments

> **Our goal is to make TinyExp an encyclopedia of runnable, single-file experiments in modern deep learning.**

Each PyTorch recipe keeps its run commands, configuration and training loop in one file. Start with [handwritten digits on CPU](https://hkust-sail.github.io/tinyexp/getting-started/#install-and-run-mnist), then [see what happens when the learning rate is zero](https://hkust-sail.github.io/tinyexp/getting-started/#read-the-results).

[Try 3D on CPU](https://hkust-sail.github.io/tinyexp/gaussian_splat/#run-offline-on-cpu) · [Compare DDPM and Flow Matching](https://hkust-sail.github.io/tinyexp/flow_matching/#cifar-10-results) · [Fine-tune a 64M language model](https://hkust-sail.github.io/tinyexp/minimind/#train-and-merge-a-lora-adapter) · [Launch a multi-node run](https://hkust-sail.github.io/tinyexp/running-modes/#static-ray-cluster)

![TinyExp experiments in image classification, self-supervised learning, generation and editing, language model fine-tuning, video and 3D reconstruction.](https://hkust-sail.github.io/tinyexp/assets/task-gallery.svg)

## Reconstruct a 3D duck on your CPU

Train 96 Gaussian splats on 24 images and render four unseen views. TinyExp 0.2.3 includes the images and camera poses; no extra datasets or pretrained weights are needed. In your active Python environment:

```bash
python -m pip install "tinyexp[pytorch]>=0.2.3"
python -m tinyexp.examples.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png` to see the results. The same directory contains `scene.ply` for a Gaussian splat viewer. [See the CPU result](https://hkust-sail.github.io/tinyexp/assets/gaussian-splat-duck.png) · [Read the trainer](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/gaussian_splat_exp.py) · [Try other camera angles](https://hkust-sail.github.io/tinyexp/gaussian_splat/#your-own-cameras-or-images)

## Try image generation

With the same installation, preview either image generation recipe on CPU. For these two recipes alone, `python -m pip install "tinyexp[pytorch]>=0.2.2"` is sufficient.

```bash
python -m tinyexp.examples.ddpm_exp mode=help
python -m tinyexp.examples.flow_matching_exp mode=help
```

Each preview prints the resolved settings without downloading training data. To train on the five bundled shapes and generate an image grid on CPU, run the following in the same directory.

```bash
OMP_NUM_THREADS=1 python -m tinyexp.examples.ddpm_exp device=cpu dataloader_cfg.demo_data=true model_cfg.base_channels=8 diffusion_cfg.noise_steps=8 train_cfg.epochs=1
OMP_NUM_THREADS=1 python -m tinyexp.examples.ddpm_exp device=cpu mode=sample 'sample_cfg.classes=[circle,triangle]'
```

Open `output/ddpm_exp/samples.png` to inspect the output. This small run checks the training and sampling workflow. For samples from models trained on 50,000 images, see the [DDPM results](https://hkust-sail.github.io/tinyexp/ddpm/) and the [Flow Matching comparison](https://hkust-sail.github.io/tinyexp/flow_matching/).

To edit an image on CPU, [reproduce the pix2pix gallery result](https://hkust-sail.github.io/tinyexp/pix2pix/#reproduce-the-published-generator-output) using a facade label map and the published generator weights.

[Getting started](https://hkust-sail.github.io/tinyexp/getting-started/) · [Documentation](https://hkust-sail.github.io/tinyexp/) · [Source and runnable examples](https://github.com/HKUST-SAIL/tinyexp)
