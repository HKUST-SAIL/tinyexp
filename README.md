<a name="tinyexp"></a>

<h1 align="center"><img src="docs/assets/terminal-duck.svg" width="40" height="40" align="top" alt=""> TinyExp</h1>

<h3 align="center">One file. One CPU. One minute.</h3>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.
</p>

<p align="center">
  <a href="#one-minute-cpu-lab">6 CPU experiments</a> ·
  <a href="https://hkust-sail.github.io/tinyexp/#one-minute-cpu-lab">Playground</a>: <a href="https://hkust-sail.github.io/tinyexp/play/tiny-gpt/">Tiny GPT</a> / <a href="https://hkust-sail.github.io/tinyexp/play/tiny-vlm/">TinyVLM</a> ·
  <a href="https://hkust-sail.github.io/tinyexp/">Docs</a>
</p>

<a name="run-locally"></a><a name="get-started-with-two-cpu-examples"></a><a name="reconstruct-a-3d-duck-on-cpu"></a><a name="reconstruct-a-3d-duck-on-your-cpu"></a><a name="3d-reconstruction"></a><a name="can-a-model-draw-a-duck-from-an-angle-it-has-never-seen"></a>

**Reconstruct a 3D duck on CPU.** After installation, one default run took [10 seconds](tinyexp/examples/README.md#cpu-experiments) on a single Intel Xeon Silver 4314 thread.<br>
Use your existing PyTorch and TorchVision. On a fresh Linux or Windows setup, [install CPU builds first](docs/getting-started.md#cpu-only-pytorch) to skip GPU downloads.

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

<p align="center">
  <a href="docs/experiments/3d-vision/gaussian_splat.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-training.webp" width="604" alt="Four of 24 training images on the left. On the right, 96 Gaussian splats learn to render four unseen views."></a><br>
  Left: four of the 24 training photos bundled with their camera poses. Right: 96 Gaussian splats learn to draw the duck from four new angles.<br>
  <a href="https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py">Read the Python file</a> · <a href="https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb">Orbit the duck in Colab</a>
</p>

Open `output/gaussian_splat_exp/comparison.png`. Look at the beak in the second column. Which is closer to the target, the nearest training photo or the model's rendering?

**What if you stop early?** Append `train_cfg.steps=120 exp_name=duck120` to the training command. Open `output/duck120/comparison.png` and [compare the beak after 120 and 720 steps](docs/experiments/3d-vision/gaussian_splat.md#compare-120-and-720-steps).

## One-minute CPU lab

Open any experiment in the first column. One Python file holds the run commands, settings and training loop. Some experiments share model or data code.

| Python file | What we found (seed 42) | CPU time |
| --- | --- | ---: |
| [CLIP](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/clip_exp.py) | [For unseen color–shape pairs, text searches ranked the right image first 97.9% of the time.](docs/experiments/vision-language/clip.md) | 8 s |
| [3D Gaussian splatting](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py) | [On four new views, 96 splats beat the nearest training photo: 22.46 vs. 18.64 dB PSNR.](docs/experiments/3d-vision/gaussian_splat.md) | 10 s |
| [U-Net](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/image_understanding/unet_seg_exp.py) | [Skip connections cut boundary error from 14.64% to 5.10%.](docs/experiments/image-understanding/unet_seg.md) | 17 s |
| [DQN](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/reinforcement_learning/dqn_exp.py) | [Without replay, the score fell from 141.4 to 25.5 in the last 900 updates.](docs/experiments/reinforcement-learning/dqn.md) Requires `tinyexp[rl]`. | 18 s |
| [TinyVLM](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py) | [Shuffling images cut caption accuracy on unseen pairs from 86.5% to 4.2%.](docs/experiments/vision-language/tiny_vlm.md) | 25 s |
| [Tiny GPT](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/language_models/tiny_gpt_exp.py) | [More context helped across a chapter, but lowered the probability of `e` after `Alic`.](docs/experiments/language-models/tiny_gpt.md) | 35 s |

All six train and evaluate offline after installation. [Times](tinyexp/examples/README.md#cpu-experiments) cover one default run on an Intel Xeon Silver 4314, not both sides of a comparison. Your times will vary.

### Can Tiny GPT write the next word?

**[Watch Tiny GPT finish `…when suddenly a White ___`](https://hkust-sail.github.io/tinyexp/play/tiny-gpt/).** It trained on the first 11 chapters of *Alice in Wonderland*. Try three lines from chapter one and see what changes between steps 750 and 1,500. Both playgrounds run on your device without a login or installation.

<p align="center">
  <a href="https://hkust-sail.github.io/tinyexp/play/tiny-gpt/"><img src="docs/assets/tiny-gpt-lab.png" width="520" alt="After ‘when suddenly a White’, Tiny GPT writes ‘was’ at step 750 and ‘Rabbit’ at step 1,500."></a>
</p>

### Does TinyVLM look at the image?

**[Cover one more column of pixels](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/).** TinyVLM still answers `orange` and `diamond` separately. What does it say when you ask it to describe the whole picture?

<p align="center">
  <a href="https://hkust-sail.github.io/tinyexp/play/tiny-vlm/"><img src="docs/assets/tiny-vlm-lab.png" width="520" alt="With 13 columns hidden, TinyVLM answers orange and diamond separately but describes an orange circle."></a>
</p>

**On CPU:** Train from scratch with the same installation. TinyVLM draws its own training images.

```bash
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

Compare `held out | matched` and `held out | shuffled` in the terminal. In [one run](docs/experiments/vision-language/tiny_vlm.md), shuffling the images but keeping the original answers cut caption accuracy from **86.5% to 4.2%** on 192 images of unseen color–shape pairs.

Open `output/tiny_vlm_exp/predictions.png` to see which answers changed, or [train in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb).

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="cpu-quickstart"></a><a name="try-mnist-on-cpu"></a><a name="classify-handwritten-digits-with-mnist"></a><a name="first-experiment-recognize-handwritten-digits"></a><a name="change-one-setting"></a><a name="change-one-setting-on-mnist"></a>

## Can a model learn to read digits with a zero learning rate?

Train on MNIST twice on CPU, first with the default learning rate and then with zero. Allow several minutes and a first-run download. `exp_name=mnist_frozen` keeps the second run separate.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

<p align="center">
  <a href="docs/getting-started.md#read-the-results"><img src="docs/assets/mnist-before-after.png" width="520" alt="After three epochs, the model with zero learning rate guesses 0 for all five digits. With the default learning rate it recognizes 7, 2, 1, 0 and 4."></a>
</p>

Compare the last `eval_metric` in `output/mnist_exp/log.txt` and `output/mnist_frozen/log.txt`. After three passes, our model recognized **98.83%** of 10,000 test digits. At zero learning rate it stayed at **8.42%**. [See both runs](docs/getting-started.md#read-the-results) or [read the training loop](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/mnist_exp.py).

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="which-recipe-should-i-try"></a><a name="recipes-by-task"></a><a name="three-experiments-to-explore"></a>

## Choose a learning path

<a name="option-b-run-the-bundled-example-from-source-for-development"></a>

<p align="center">
  <a href="docs/experiments/language-models/tiny_gpt.md"><img src="docs/assets/readme-gpt.png" width="23%" alt="With 64 characters of context, Tiny GPT gives the e in Alice a 96.38% probability"></a>
  <a href="docs/experiments/vision-language/clip.md"><img src="docs/assets/readme-clip.png" width="23%" alt="CLIP retrieves a blue triangle from a text query"></a>
  <a href="docs/experiments/image-understanding/unet_seg.md"><img src="docs/assets/readme-unet.png" width="23%" alt="U-Net segmentation of a CMP facade photo (Tyleček and Šára, CC BY-SA 3.0)"></a>
  <a href="docs/experiments/image-generation/sampling.md"><img src="docs/assets/readme-ddpm.png" width="23%" alt="A car and a dog generated by DDPM on CIFAR-10"></a>
</p>

Tiny GPT and CLIP (left) train on CPU. The facade and car examples (right) used a GPU.

| Topic | Start here → Try next |
| --- | --- |
| <a name="image-classification"></a><a name="self-supervised-learning"></a>Vision | [Classify shapes with ResNet](docs/getting-started.md#try-resnet-50-without-imagenet) → [Trace edges with U-Net](docs/experiments/image-understanding/unet_seg.md) |
| <a name="image-editing"></a>Vision + text | [Find a shape with CLIP](docs/experiments/vision-language/clip.md) → [Describe it with TinyVLM](docs/experiments/vision-language/tiny_vlm.md) · [Edit a photo with text](docs/experiments/vision-language/instruct_pix2pix.md) (GPU) |
| 3D | [Reconstruct a duck](docs/experiments/3d-vision/gaussian_splat.md) → [Fit a mesh to 12 views](docs/experiments/3d-vision/mesh_fit.md) (PyTorch3D) |
| <a name="language-model-pretraining"></a>Language | [Predict letters with Tiny GPT](docs/experiments/language-models/tiny_gpt.md) → [Pretrain MiniMind](docs/experiments/language-models/minimind_pretrain.md) (GPU) · [Teach it to follow instructions](docs/experiments/language-models/minimind.md) |
| <a name="language-model-fine-tuning-and-alignment"></a>Arithmetic | [Test MiniMind on 128 sums](docs/experiments/language-models/minimind_arithmetic.md#arithmetic-benchmark) → [Change the reward in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/minimind_arithmetic.ipynb) · [Give it a calculator](docs/experiments/language-models/minimind_agent.md) |
| Speech | [Spot keywords in noise](docs/experiments/audio/speech_commands.md) → [Transcribe speech](docs/experiments/audio/asr.md) · [Read it aloud](docs/experiments/audio/tts.md) |
| RL | [Balance a pole with DQN](docs/experiments/reinforcement-learning/dqn.md) → [Turn off replay](docs/experiments/reinforcement-learning/dqn.md#turn-off-experience-replay) · [Watch both carts](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/readme-dqn.webp) |
| <a name="image-generation"></a>Image generation | [Compare DDPM, Flow Matching and MeanFlow](docs/experiments/image-generation/sampling.md) → [See the cars](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/cifar10-cars.png) · [Generate in Colab](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb) |
| <a name="video-generation"></a>Video | [Fine-tune Wan 2.1](docs/experiments/video-generation/wan21.md) (GPU) → [Does the disc move after 30 or 300 steps?](docs/experiments/video-generation/wan21.md#compare-30-and-300-updates) |

[Browse by topic](docs/index.md#browse-by-topic) · [Choose by hardware and training time](tinyexp/examples/README.md)

## From CPU to multiple GPUs

With two CUDA GPUs and a CUDA build of PyTorch, run the [same MNIST file](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/mnist_exp.py) with one process per GPU:

```bash
torchrun --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp accelerator_cfg.accelerator=ddp exp_name=mnist_torchrun_ddp
```

<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[Evaluate a checkpoint](docs/getting-started.md#run-and-inspect-an-experiment) · [Choose a launcher](docs/running-modes.md#mode-matrix) · [Launch across machines](docs/running-modes.md#static-ray-cluster)

## Documentation

- **Experiments:** [Edit locally](docs/getting-started.md#from-source) · [Try smaller splats](docs/experiments/3d-vision/gaussian_splat.md#try-your-own-idea) · <a name="how-it-works"></a>[Write your own](docs/getting-started.md#how-it-works)
- <a name="why-tinyexp"></a><a name="design-philosophy"></a>**Framework:** [Design](docs/philosophy.md) · [API reference](docs/modules.md) · <a name="codex-skill"></a>[Coding agents](docs/coding-agents.md#use-the-tinyexp-agent-skill)
- <a name="choose-how-workers-are-created"></a>**Setup:** [Requirements](docs/running-modes.md#common-requirements) · [Redis and tracking](docs/running-modes.md#optional-services) · [Upgrade from 0.2.3](CHANGELOG.md#breaking-changes)
- <a name="development"></a><a name="contributing"></a>**Project:** [Contributing](CONTRIBUTING.md) · [Build and release](CONTRIBUTING.md#build-and-release) · <a name="license"></a>[MIT License](LICENSE)

[MiniMind](https://github.com/jingyaogong/minimind) is by Jingyao Gong and contributors. The bundled [model code, tokenizer and data processing](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98) are covered by the [Apache License 2.0](tinyexp/examples/language_models/minimind/LICENSE).

<p align="center">
  <a href="https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml"><img src="https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml/badge.svg?branch=main" alt="Main branch CI"></a>
  <a href="https://codecov.io/gh/HKUST-SAIL/tinyexp"><img src="https://codecov.io/gh/HKUST-SAIL/tinyexp/branch/main/graph/badge.svg" alt="Main branch coverage"></a>
</p>
