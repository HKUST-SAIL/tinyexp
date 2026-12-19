# TinyExp · Single-file PyTorch experiments

**Train a model, change one thing, and see what it learned.** From CPU demos to multi-GPU training, start with one Python file for the commands, settings and training loop. Some experiments share model or data code.

[Try TinyVLM in your browser](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?lang=en) without installing anything, [train it in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/tiny_vlm.ipynb) or [pick a CPU experiment](https://hkust-sail.github.io/tinyexp/#one-minute-cpu-lab).

## Reconstruct a duck on CPU

[![Training views on the left and four new views learned by 96 Gaussian splats on the right.](https://hkust-sail.github.io/tinyexp/assets/gaussian-splat-training.gif)](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/)

Use a fresh Python environment in a writable directory. The package includes all 24 training images and camera poses. After installation the experiment runs offline and took about 10 seconds on one CPU thread in our test.

```bash
python -m pip install -U "tinyexp[pytorch]>=0.2.3"
```

For the 0.2.3 release, run `python -m tinyexp.examples.gaussian_splat_exp`. For newer releases, run:

```bash
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png` to compare the model's four new views with the nearest training photos. [See what changes between 120 and 720 steps](https://hkust-sail.github.io/tinyexp/experiments/3d-vision/gaussian_splat/#compare-120-and-720-steps).

## Try a controlled comparison

With the same installation, train a digit classifier twice in one CPU process. The first command downloads MNIST. The second run sets the learning rate to zero and writes to a separate directory.

```bash
python -m tinyexp.examples.mnist_exp launcher=mp
python -m tinyexp.examples.mnist_exp launcher=mp optimizer_cfg.lr_per_img=0.0 exp_name=mnist_frozen
```

Compare `eval_metric` in `output/mnist_exp/log.txt` and `output/mnist_frozen/log.txt`. [See measured accuracy after each epoch](https://hkust-sail.github.io/tinyexp/getting-started/#read-the-results).

## More experiments

- [Compare three ways to generate CIFAR-10 images](https://hkust-sail.github.io/tinyexp/experiments/image-generation/sampling/)
- [Turn a facade label map into a photo on CPU](https://hkust-sail.github.io/tinyexp/experiments/image-generation/pix2pix/#reproduce-the-published-generator-output)
- [Fine-tune MiniMind on one GPU](https://hkust-sail.github.io/tinyexp/experiments/language-models/minimind/#train-and-merge-a-lora-adapter)

[Documentation](https://hkust-sail.github.io/tinyexp/) · [Example catalog](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/README.md) · [Module migration table](https://github.com/HKUST-SAIL/tinyexp/blob/dev/CHANGELOG.md#breaking-changes) · [Install the latest examples from source](https://hkust-sail.github.io/tinyexp/getting-started/#from-source)
