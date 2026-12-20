<a name="tinyexp"></a>

<h1 align="center">TinyExp</h1>

<h3 align="center">One file. One CPU. One minute.</h3>

<p align="center">
  <b>Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.</b>
</p>

<p align="center">
  Reconstruct a 3D duck in <b>10 s</b>, train TinyVLM in <b>25 s</b> or train Tiny GPT in <b>35 s</b>.<br>
  <a href="tinyexp/examples/README.md#cpu-experiments">Our measurements</a> use one or two CPU threads per default run after installation.
</p>

<p align="center">
  <a href="#run-locally"><b>Train on CPU</b></a> ·
  <a href="#one-minute-cpu-lab">Six offline experiments</a> ·
  <a href="https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?lang=en">Try TinyVLM in your browser</a> ·
  <a href="https://hkust-sail.github.io/tinyexp/">Docs</a> ·
  <a href="README.zh-CN.md"><b>中文</b></a>
</p>

<p align="center">
  <a href="docs/experiments/3d-vision/gaussian_splat.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-training.webp" width="604" alt="Four of 24 training images on the left. On the right, 96 Gaussian splats learn to render four unseen views."></a><br>
  Left: four training photos. Right: 96 Gaussian splats learn to draw the duck from four new angles.<br>
  <a href="tinyexp/examples/vision_3d/gaussian_splat_exp.py">Read the Python file</a> · <a href="https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/gaussian_splat.ipynb">Orbit the duck in Colab</a>
</p>

## One-minute CPU lab

Open any experiment in the first column. One Python file holds the run commands, settings and training loop. Some experiments share model or data code.

| Python file | What to try | CPU time |
| --- | --- | ---: |
| [CLIP](tinyexp/examples/vision_language/clip_exp.py) | [Find a blue triangle the model never saw in training.](docs/experiments/vision-language/clip.md) | 8 s |
| [3D Gaussian splatting](tinyexp/examples/vision_3d/gaussian_splat_exp.py) | [Compare the duck’s beak after 120 and 720 updates.](docs/experiments/3d-vision/gaussian_splat.md) | 10 s |
| [U-Net](tinyexp/examples/image_understanding/unet_seg_exp.py) | [Remove skip connections. Can it still trace a three-pixel bar?](docs/experiments/image-understanding/unet_seg.md) | 17 s |
| [DQN](tinyexp/examples/reinforcement_learning/dqn_exp.py) | [Turn off experience replay. How long can the cart balance the pole?](docs/experiments/reinforcement-learning/dqn.md) | 18 s |
| [TinyVLM](tinyexp/examples/vision_language/tiny_vlm_exp.py) | [Shuffle the images. Do the answers change?](docs/experiments/vision-language/tiny_vlm.md) | 25 s |
| [Tiny GPT](tinyexp/examples/language_models/tiny_gpt_exp.py) | [Predict the letter after `Alic` with 8 or 64 characters of context.](docs/experiments/language-models/tiny_gpt.md) | 35 s |

All six train and evaluate offline after installation from PyPI. For DQN, replace `tinyexp[pytorch]` with `tinyexp[rl]` in the command below. [Times](tinyexp/examples/README.md#cpu-experiments) cover one default run on an Intel Xeon Silver 4314, not both sides of a comparison. Your times will vary.

<a name="get-started-with-two-cpu-examples"></a>

## Run locally

<a name="reconstruct-a-3d-duck-on-your-cpu"></a><a name="3d-reconstruction"></a><a name="can-a-model-draw-a-duck-from-an-angle-it-has-never-seen"></a>

### Reconstruct a 3D duck on CPU

Use a fresh Python environment (tested on 3.12). On Linux or Windows, the first command installs CPU-only PyTorch to avoid downloading GPU libraries. **Skip it on macOS or if you already have compatible PyTorch and TorchVision builds.** The package includes all 24 training photos and camera poses.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install "tinyexp[pytorch]==0.3.0"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png`. Look at the beak in the second column. Which is closer to the target, the nearest training photo or the model's rendering? [Compare 120 and 720 steps](docs/experiments/3d-vision/gaussian_splat.md#compare-120-and-720-steps).

**Try your own idea.** Would smaller splats sharpen the beak? [Halve their initial size](docs/experiments/3d-vision/gaussian_splat.md#try-your-own-idea), train again and compare the same four views.

### Does TinyVLM look at the image?

**Can a model get both the color and shape right, yet describe the picture wrong?** [Try the one-column challenge](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?color=orange&shape=diamond&cover=12&lang=en). Cover one more column of pixels. Your browser runs a trained 131K-parameter model. No login or installation needed.

Use the same installation to train TinyVLM from scratch. It draws its own images.

```bash
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

Compare `held out | matched` with `held out | shuffled` in the terminal. In [one run](docs/experiments/vision-language/tiny_vlm.md), caption accuracy on 192 pictures of unseen combinations fell from 86.5% to 4.2% when we shuffled images but kept the answer key. Open `output/tiny_vlm_exp/predictions.png` or [train in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/tiny_vlm.ipynb).

<a name="quick-start-1-minute"></a><a name="option-a-install-with-pip-and-run-the-bundled-example"></a><a name="cpu-quickstart"></a><a name="try-mnist-on-cpu"></a><a name="classify-handwritten-digits-with-mnist"></a><a name="first-experiment-recognize-handwritten-digits"></a><a name="change-one-setting"></a>

### Change one setting on MNIST

**What happens if the learning rate is zero?** With the same installation, train a digit classifier twice in one CPU process. The first run downloads MNIST. The second saves its results separately under `exp_name=mnist_frozen`.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

<p align="center">
  <a href="docs/getting-started.md#read-the-results"><img src="docs/assets/mnist-before-after.png" width="520" alt="After three epochs, the model with zero learning rate guesses 0 for all five digits. With the default learning rate it recognizes 7, 2, 1, 0 and 4."></a>
</p>

Compare the last `eval_metric` in `output/mnist_exp/log.txt` and `output/mnist_frozen/log.txt`. After three passes, our model recognized **98.83%** of 10,000 test digits. At zero learning rate it stayed at **8.42%**. [See both runs](docs/getting-started.md#read-the-results) or [read the training loop](tinyexp/examples/mnist_exp.py).

<a name="pick-a-task"></a><a name="example-experiments"></a><a name="run-a-recipe"></a><a name="which-recipe-should-i-try"></a><a name="recipes-by-task"></a><a name="three-experiments-to-explore"></a>

## Choose a learning path

<a name="option-b-run-the-bundled-example-from-source-for-development"></a>

<p align="center">
  <a href="docs/experiments/language-models/tiny_gpt.md"><img src="docs/assets/readme-gpt.png" width="23%" alt="With 64 characters of context, Tiny GPT gives the e in Alice a 96.38% probability"></a>
  <a href="docs/experiments/vision-language/clip.md"><img src="docs/assets/readme-clip.png" width="23%" alt="CLIP retrieves a blue triangle from a text query"></a>
  <a href="docs/experiments/image-understanding/unet_seg.md"><img src="docs/assets/readme-unet.png" width="23%" alt="U-Net segmentation of a CMP facade photo (Tyleček and Šára, CC BY-SA 3.0)"></a>
  <a href="docs/experiments/image-generation/sampling.md"><img src="docs/assets/readme-ddpm.png" width="23%" alt="A car and a dog generated by DDPM on CIFAR-10"></a>
</p>

Try Tiny GPT and CLIP on CPU. The facade segmentation and CIFAR-10 generation shown on the right used a GPU. Upgrading from 0.2.3? See the [module migration table](CHANGELOG.md#breaking-changes).

- <a name="image-classification"></a><a name="self-supervised-learning"></a>**From images to pixels.** After MNIST, [classify shapes with ResNet](docs/getting-started.md#try-resnet-50-without-imagenet), then [remove U-Net's skip connections](docs/experiments/image-understanding/unet_seg.md). Can it still trace a three-pixel-wide bar?
- <a name="image-editing"></a>**Vision and language.** Hold back blue triangles during training. Can [CLIP find one](docs/experiments/vision-language/clip.md)? Can [TinyVLM describe it](docs/experiments/vision-language/tiny_vlm.md)? Then [edit a photo with a sentence](docs/experiments/vision-language/instruct_pix2pix.md).
- <a name="language-model-pretraining"></a><a name="language-model-fine-tuning-and-alignment"></a>**From finishing a sentence to answering a question.** On a CPU, [teach Tiny GPT to predict the next letter in *Alice*](docs/experiments/language-models/tiny_gpt.md). On one GPU, try [MiniMind](https://github.com/jingyaogong/minimind), a small language model by Jingyao Gong and contributors. [Train the base model to continue text](docs/experiments/language-models/minimind_pretrain.md), then [teach it to follow instructions with example conversations](docs/experiments/language-models/minimind.md).

  Can a model learn to reply with just a number before it learns to add? In [our arithmetic experiment](docs/experiments/language-models/minimind_arithmetic.md#arithmetic-benchmark), MiniMind replied with a single integer every time but got only 20 of 128 sums right. After training with rewards, it got 33 right. [Change the reward in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/minimind_arithmetic.ipynb). Give it a calculator and [see when it calls another tool and when it stops](docs/experiments/language-models/minimind_agent.md).

<p align="center">
  <a href="docs/experiments/language-models/minimind_arithmetic.md#arithmetic-benchmark"><img src="docs/assets/minimind-arithmetic.png" width="520" alt="MiniMind improved mostly on additions without a carry. PPO and GRPO each solved 33 of 128 sums."></a>
</p>

- **From sounds to commands.** The model heard `yes` until we mixed in the sound of washing dishes. Then it heard `go`. [Try keyword spotting (KWS) on CPU with 50 recordings](docs/experiments/audio/speech_commands.md). The demo downloads 1.2 MiB once. Use the optional larger dataset to measure how much training with noise helps.
- **From speech to text and back.** How does a model tell one long `no` from three in a row? [Train a speech recognizer (ASR) on CPU](docs/experiments/audio/asr.md), then [synthesize the same sentence with text-to-speech (TTS)](docs/experiments/audio/tts.md). Can you hear a difference that the recognizer misses?
- **From rewards to actions.** [Train a cart to balance a pole with DQN](docs/experiments/reinforcement-learning/dqn.md) in about 18 seconds on CPU. From the same start, the cart below lasted 26 steps without experience replay and 144 with it. Replay improved the average score for four of five training seeds.

<p align="center">
  <a href="docs/experiments/reinforcement-learning/dqn.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/readme-dqn.webp" width="520" alt="Two trained carts start together. Without replay the pole tips at step 26. With replay the cart reaches the left boundary at step 144."></a>
</p>

- <a name="image-generation"></a>**From noise to images.** [Compare DDPM, Flow Matching and MeanFlow](docs/experiments/image-generation/sampling.md) at 1,000, 32, five and one sampling steps. [Try the pretrained models in Colab](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb).

<p align="center">
  <a href="docs/experiments/image-generation/sampling.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/cifar10-cars.png" width="520" alt="CIFAR-10 cars generated from the same starting noise with DDPM in 1,000 steps, Flow Matching in 32 steps and Improved MeanFlow in 5 steps and 1 step."></a>
</p>

- <a name="video-generation"></a>**From images to motion.** [Fine-tune Wan 2.1 on four short clips](docs/experiments/video-generation/wan21.md). Watch the disc in the training clip (top left). In this run, the generated disc got smaller after fine-tuning but barely moved to the right.

<p align="center">
  <a href="docs/experiments/video-generation/wan21.md"><img src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/wan-lora-comparison.webp" width="520" alt="The training disc slides right. The discs generated by the base model and after 30 and 300 LoRA steps stay nearly still."></a>
</p>

[Browse by topic](docs/index.md#browse-by-topic) · [Choose by hardware and training time](tinyexp/examples/README.md)

## From CPU to multiple GPUs

Inspect settings with `python -m tinyexp.examples.mnist_exp mode=help`. The default launcher uses two Ray workers. For two CUDA GPUs, choose either Ray or torchrun. Both commands use the [same training file](tinyexp/examples/mnist_exp.py).

**Installing from `dev`?** The [source install](docs/getting-started.md#from-source) now skips Ray, Redis, W&B and Trackio for the CPU lab. Use `python -m pip install -e ".[pytorch,ray]"` for the Ray command below. PyPI 0.3.0 already includes Ray.

```bash
# Ray assigns one GPU to each worker.
python -m tinyexp.examples.mnist_exp accelerator_cfg.accelerator=ddp ray_cfg.ray_num_gpus_per_worker=1 exp_name=mnist_ray_ddp

# torchrun starts both processes. launcher=mp runs the loop directly in each one.
torchrun --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp accelerator_cfg.accelerator=ddp exp_name=mnist_torchrun_ddp
```

<a name="common-commands"></a><a name="run-and-inspect-an-experiment"></a>[Evaluate a checkpoint](docs/getting-started.md#run-and-inspect-an-experiment) · [Choose a launcher](docs/running-modes.md#mode-matrix) · [Launch across machines](docs/running-modes.md#static-ray-cluster)

## Documentation

- <a name="why-tinyexp"></a><a name="how-it-works"></a>[Write an experiment](docs/getting-started.md#how-it-works) · <a name="design-philosophy"></a>[Design](docs/philosophy.md) · [API reference](docs/modules.md)
- <a name="choose-how-workers-are-created"></a>[Environment setup](docs/running-modes.md#common-requirements) · [Redis and tracking](docs/running-modes.md#optional-services) · <a name="codex-skill"></a>[Coding agents](docs/coding-agents.md#use-the-tinyexp-agent-skill)
- <a name="development"></a><a name="contributing"></a>[Contributing](CONTRIBUTING.md) · [Build and release](CONTRIBUTING.md#build-and-release) · <a name="license"></a>[MIT License](LICENSE)
- The bundled [MiniMind model code, tokenizer and data processing](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98) are covered by the [Apache License 2.0](tinyexp/examples/language_models/minimind/LICENSE).

<p align="center">
  <a href="https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml"><img src="https://github.com/HKUST-SAIL/tinyexp/actions/workflows/main.yml/badge.svg?branch=main" alt="Main branch CI"></a>
  <a href="https://codecov.io/gh/HKUST-SAIL/tinyexp"><img src="https://codecov.io/gh/HKUST-SAIL/tinyexp/branch/main/graph/badge.svg" alt="Main branch coverage"></a>
</p>
