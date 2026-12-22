# TinyExp

**One file. One CPU. One minute.**

Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.

Train 96 Gaussian splats to draw a duck from four new angles. [One default run](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/#run-offline-on-cpu) took **10 seconds** on one CPU thread after installation.

## Reconstruct a duck on CPU

Use your existing PyTorch and TorchVision (CPU or GPU).<br>
On a fresh Linux or Windows setup, [install CPU builds first](https://hkust-sail.github.io/tinyexp/getting-started/#cpu-only-pytorch) to skip GPU downloads. [Installation guide](https://hkust-sail.github.io/tinyexp/getting-started/#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png`. In the second column, which gets the beak closer to the target: the nearest training photo or the model's rendering?

[![Training views on the left and four new views learned by 96 Gaussian splats on the right.](https://hkust-sail.github.io/tinyexp/assets/gaussian-splat-training.gif)](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/)

**What if you stop early?** Append `train_cfg.steps=120 exp_name=duck120` to the training command. Open `output/duck120/comparison.png` and [compare the beak after 120 and 720 steps](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/#compare-120-and-720-steps).

The package includes all 24 training images and camera poses, so training runs offline. [Open the Python entry file](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py) to see the commands, settings and training loop together. Some experiments share model or data code.

## Try a controlled comparison

**Can a model learn with a learning rate of zero?** Train a digit classifier twice on CPU. Allow several minutes and a first-run download of MNIST. The second run sets the learning rate to zero and writes to a separate directory.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

Compare the last `eval_metric` in `output/mnist_exp/log.txt` and `output/mnist_frozen/log.txt`. In [our comparison](https://hkust-sail.github.io/tinyexp/getting-started/#read-the-results), accuracy reached **98.83%** with the default learning rate and stayed at **8.42%** with zero.

## More experiments

- [Can Tiny GPT write the next word?](https://hkust-sail.github.io/tinyexp/play/tiny-gpt/) Watch it finish three lines from *Alice in Wonderland* one letter at a time.
- [Try TinyVLM in your browser](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/), [train it in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb) or run `python -m tinyexp.examples.vision_language.tiny_vlm_exp` locally.
- For all [six offline CPU experiments](https://hkust-sail.github.io/tinyexp/#one-minute-cpu-lab), install `tinyexp[rl]` instead of `tinyexp[pytorch]` to include Gymnasium for DQN.
- [Compare three ways to generate CIFAR-10 images](https://hkust-sail.github.io/tinyexp/experiments/image-generation/sampling/)
- [Turn a facade label map into a photo on CPU](https://hkust-sail.github.io/tinyexp/experiments/image-generation/pix2pix/#reproduce-the-published-generator-output)
- [Fine-tune MiniMind on one GPU](https://hkust-sail.github.io/tinyexp/experiments/language-models/minimind/#train-and-merge-a-lora-adapter)

[Documentation](https://hkust-sail.github.io/tinyexp/) · [Example catalog](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/README.md) · [Module migration table](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.0/CHANGELOG.md#breaking-changes) · [Edit the experiments locally](https://hkust-sail.github.io/tinyexp/getting-started/#from-source)
