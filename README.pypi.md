# TinyExp

![TinyExp examples for image classification, generation and editing (facade labels to photos and instruction-based photo editing), language model fine-tuning, video generation, and 3D reconstruction](https://hkust-sail.github.io/tinyexp/assets/task-gallery.svg)

Run a PyTorch experiment from the same file that defines its model, data and training loop. Install the training dependencies in an active Python environment and preview an image generation recipe on CPU.

```bash
python -m pip install "tinyexp[pytorch]"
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
