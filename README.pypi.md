# TinyExp

**One file. One CPU. One minute.**

Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.

Train 96 Gaussian splats to draw a duck from four new angles. [One default run](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/#run-offline-on-cpu) took **10 seconds** on one CPU thread after installation. [Open the Python entry file](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.0/tinyexp/examples/vision_3d/gaussian_splat_exp.py) to see the commands, settings and training loop together. Some experiments share model or data code.

## Reconstruct a duck on CPU

[![Training views on the left and four new views learned by 96 Gaussian splats on the right.](https://hkust-sail.github.io/tinyexp/assets/gaussian-splat-training.gif)](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/)

Use a fresh Python environment in a writable directory. The package includes all 24 training images and camera poses, so training runs offline. On Linux or Windows, the first command installs CPU-only PyTorch. **Skip it on macOS or if you already have compatible PyTorch and TorchVision builds.**

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install "tinyexp[pytorch]==0.3.0"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png` to compare the model's four new views with the nearest training photos. [Compare 120 and 720 steps](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/#compare-120-and-720-steps), then [try a smaller initial splat size](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/#try-your-own-idea). Does the beak look sharper?

## Try a controlled comparison

With the same installation, train a digit classifier twice in one CPU process. The first command downloads MNIST. The second run sets the learning rate to zero and writes to a separate directory.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

Compare `eval_metric` in `output/mnist_exp/log.txt` and `output/mnist_frozen/log.txt`. [See measured accuracy after each epoch](https://hkust-sail.github.io/tinyexp/getting-started/#read-the-results).

## More experiments

- [Try TinyVLM in your browser](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?lang=en), [train it in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.0/notebooks/tiny_vlm.ipynb) or run `python -m tinyexp.examples.vision_language.tiny_vlm_exp` locally.
- For all [six offline CPU experiments](https://hkust-sail.github.io/tinyexp/#one-minute-cpu-lab), install `tinyexp[rl]==0.3.0` instead of `tinyexp[pytorch]==0.3.0` to include Gymnasium for DQN.
- [Compare three ways to generate CIFAR-10 images](https://hkust-sail.github.io/tinyexp/experiments/image-generation/sampling/)
- [Turn a facade label map into a photo on CPU](https://hkust-sail.github.io/tinyexp/experiments/image-generation/pix2pix/#reproduce-the-published-generator-output)
- [Fine-tune MiniMind on one GPU](https://hkust-sail.github.io/tinyexp/experiments/language-models/minimind/#train-and-merge-a-lora-adapter)

[Documentation](https://hkust-sail.github.io/tinyexp/) · [Example catalog](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.0/tinyexp/examples/README.md) · [Module migration table](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.0/CHANGELOG.md#breaking-changes) · [Edit the experiments locally](https://hkust-sail.github.io/tinyexp/getting-started/#from-source)
