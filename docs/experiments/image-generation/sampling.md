# From 1,000 steps to one: what changes on CIFAR-10?

[Generate images in Colab](https://colab.research.google.com/#fileId=https://huggingface.co/zengarden/tinyexp-cifar10/blob/main/cifar10.ipynb) · [Hugging Face weights](https://huggingface.co/zengarden/tinyexp-cifar10)

In Colab, select **Runtime > Run all**. Keep the seed fixed and change the number of steps in **Generate images**. The CPU demo downloads the pretrained models, not the dataset. Enable `include_ddpm` to add the slower 1,000-step sampler.

**The cleanest comparison is on the right.** Both columns use the same Improved MeanFlow (iMF) weights and starting noise. In one step, the airplanes have recognizable silhouettes but speckled backgrounds. In five, the wings and sky separate more clearly. On the left, DDPM and Flow Matching use the same U-Net architecture but learn different targets.

![All 40 samples per setting: DDPM, Flow Matching, then five-step and one-step Improved MeanFlow.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/cifar10-sampling.png)

Each row shows four 32×32 samples per setting for one class, enlarged without smoothing. We retrained all three models and included every sample from each 40-image batch. All four samplers started from the same noise tensor. DDPM also draws noise during the reverse process.

![The same starting noise evolves into an airplane, car, dog, ship and truck under the four sampling schedules.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/b154d9aec235c0433dbc40deba5e5acf733bab21/docs/cifar10-trajectory.webp)

The animation aligns **fraction of steps completed**, not wall time. Each column shows the first sample from that class. We captured actual sampler states in a separate run, without interpolation. One-step iMF jumps directly from noise to its final prediction. The PNG above preserves the full colors; the animation uses a limited palette.

## Count calls as well as steps

| Method | Steps | Guidance | Calls | Median per 40 images | Peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DDPM](ddpm.md#reproduce-training-and-sampling) | 1,000 | 3 | 2,000 | 5,010 ms | 115.5 MiB |
| [Flow Matching](flow_matching.md#reproduce-the-full-run) | 32 | 3 | 64 | 159.74 ms | 115.1 MiB |
| [Improved MeanFlow](meanflow.md#reproduce-the-full-run) | 5 | 4.25 | 5 | 13.42 ms | 37.6 MiB |
| Improved MeanFlow | 1 | 4.25 | 1 | 2.71 ms | 36.7 MiB |

Classifier-free guidance (CFG) steers generation toward a class. At scale 3 the U-Net makes two calls per step, one with the class and one without it. iMF takes guidance as an input, so one call covers an interval. [Compare Flow Matching and iMF at scale 4.25](meanflow.md#cifar-10-results) to remove the difference in the scale setting, though the guidance mechanisms still differ.

**Flow Matching sampled this batch 31.4× faster than DDPM.** On the same iMF weights, one step was 4.9× faster than five, but left more visible noise. These ratios describe these settings, not equal-quality generation.

Each setting ran in a fresh process on one RTX 4080 (PyTorch 2.11.0+cu128). We ran two warm-up batches, then timed five calls to `sample_images` with seed 42, synchronizing CUDA before and after each call. The table reports the median and the largest peak allocation including model weights. Model loading, transfer back to CPU, frame capture and PNG encoding are excluded. Earlier recipe pages report a **first batch** including transfer, so their timings differ.

## What the networks learn

The following is shorthand for the losses, not standalone training code. `x` is a clean image and `eps` is Gaussian noise. Time runs from noise to image in the Flow Matching code and in the opposite direction in the iMF training path.

```python
# DDPM: predict the noise added at a discrete time.
z = alpha_bar.sqrt() * x + (1 - alpha_bar).sqrt() * eps
loss = mse(prediction, eps)

# Flow Matching: predict the velocity along a straight path.
z = (1 - t) * eps + t * x
loss = mse(prediction, x - eps)

# iMF: train average and instantaneous velocities against a guided target.
z = (1 - t) * x + t * eps
estimate = average + (t - r) * derivative.detach()
loss = adaptive_l2(estimate - target) + adaptive_l2(instant - target)
```

The iMF target starts from `eps - x` and adds a guidance correction. A Jacobian-vector product gives the derivative of the average velocity along the instantaneous flow. At sampling time the model predicts an average across the whole interval. That is why a single iMF step is different from taking one large Euler step with a network trained to predict a local velocity.

Read the implementations: [DDPM noise schedule](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/ddpm_exp.py#L117-L149) · [Flow Matching objective and sampler](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/flow_matching_exp.py#L33-L52) · [iMF objective](https://github.com/HKUST-SAIL/tinyexp/blob/v0.2.3/tinyexp/examples/meanflow/meanflow_exp.py#L126-L172).

## Try one controlled change

![A 32-step Flow Matching trajectory on five bundled shapes, from noise to a circle, cross, diamond, square and triangle.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/b154d9aec235c0433dbc40deba5e5acf733bab21/docs/flow-shapes-trajectory.webp)

The [CPU notebook](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/flow_matching.ipynb) trains a small U-Net for 1,200 updates on five bundled shapes. It compares **three complete runs** of 1, 5 and 32 Euler steps from the same noise. The animation instead shows **one run**: the starting noise and all 32 updates. After five updates, this run has covered only 5/32 of the time interval. A five-step sampler has already covered the entire interval. This toy experiment does not use the CIFAR-10 weights.

## Training cost and limits

All three recipes use 50,000 CIFAR-10 training images, 200 epochs, batch size 128, 78,200 updates, seed 42, 10% class dropout and final exponential moving average weights (decay 0.995). The sampling seed is 42. Equal seeds do not guarantee identical training batches across architectures.

| Training recipe | Parameters | AdamW learning rate | Time on one RTX 4080 | Peak allocated GPU memory |
| --- | ---: | ---: | ---: | ---: |
| [DDPM U-Net](ddpm.md#cifar-10-results) | 3,711,299 | 0.0003 | 41 min 48 s | 1,090.3 MiB |
| [Flow Matching U-Net](flow_matching.md#training-and-held-out-error) | 3,711,299 | 0.0003 | 43 min 10 s | 1,090.3 MiB |
| [iMF DiT](meanflow.md#training-and-held-out-error) | 1,314,400 | 0.0001 | 78 min 19 s | 1,008.5 MiB |

Times cover the training loop and checkpoint writes, excluding setup and download. Sampling from the exported EMA weights reproduced all four new PNGs byte for byte. Compared with earlier grids, both iMF images matched exactly; DDPM and Flow Matching differed slightly. A fixed seed alone does not guarantee a pixel-identical retraining run.

The U-Nets share a training loop. iMF also changes the architecture, gradient clipping and weight decay. Equal update counts do not mean equal compute. **No FID was measured here.** These timings are not a comparison at matched image quality, and losses for different targets cannot rank the generators. Follow each recipe above to train its weights and reproduce the grids.

## Sample from EMA weights

Download the three `.ckpt` files and `SHA256SUMS` from the [pinned Hugging Face revision](https://huggingface.co/zengarden/tinyexp-cifar10/tree/3fa1298ae6db4d50806bdc3a169fe697f7529c96). Run the commands below in that directory with [TinyExp installed from source](../../getting-started.md#from-source) and CUDA-enabled PyTorch. Verify the checksums before loading. The three EMA files are for sampling only, not resuming training. The original training checkpoints also work with `mode=sample`.

```bash
sha256sum -c SHA256SUMS
python -m tinyexp.examples.image_generation.ddpm_exp mode=sample device=cuda resume_from=ddpm-ema.ckpt
python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample device=cuda resume_from=flow_matching-ema.ckpt
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda resume_from=meanflow-ema.ckpt sample_cfg.steps=5 sample_cfg.filename=imf-5.png
python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda resume_from=meanflow-ema.ckpt sample_cfg.steps=1 sample_cfg.filename=imf-1.png
```

Look in `output/ddpm_exp/`, `output/flow_matching_exp/` and `output/meanflow_exp/`. These commands generate the grids, not the warm-up timings. The four PNGs from independent sampling processes matched the benchmark outputs byte for byte on the test machine.

## Optional FID-50K

Skip this section to train, sample or run the notebook. The [evaluation script](https://github.com/HKUST-SAIL/tinyexp/blob/dev/scripts/evaluate_cifar10_fid.py) uses [Clean-FID](https://github.com/GaParmar/clean-fid) in `clean` mode with its own Inception weights and **CIFAR-10 train** reference statistics (about 128 MB combined on first use). Neither is bundled with TinyExp.

From the repository root in an activated `tinyexp[pytorch]` environment with `requests`, set `WEIGHTS` to the directory containing the [verified EMA files](#sample-from-ema-weights). Only use trusted checkpoints. Install the two optional packages into a temporary directory. Clean-FID 0.1.35 calls SciPy's `sqrtm` with `disp`, so keep SciPy below 1.18. **Pick one evaluation command** after installation. Running all four generates 200,000 images.

```bash
WEIGHTS=/path/to/verified/ema/files
FID_DEPS=$(mktemp -d)
uv pip install --target "$FID_DEPS" --no-deps 'clean-fid==0.1.35' 'scipy<1.18'
PYTHONPATH="$FID_DEPS" python -m scripts.evaluate_cifar10_fid ddpm "$WEIGHTS/ddpm-ema.ckpt"
PYTHONPATH="$FID_DEPS" python -m scripts.evaluate_cifar10_fid flow_matching "$WEIGHTS/flow_matching-ema.ckpt"
PYTHONPATH="$FID_DEPS" python -m scripts.evaluate_cifar10_fid imf-5 "$WEIGHTS/meanflow-ema.ckpt"
PYTHONPATH="$FID_DEPS" python -m scripts.evaluate_cifar10_fid imf-1 "$WEIGHTS/meanflow-ema.ckpt"
```

Each evaluation generates 50,000 individual RGB images from EMA weights (seed 42, 1,000 batches of 50, five per class per batch). It passes 8-bit images directly to Clean-FID without saving PNGs. DDPM uses the checkpoint's schedule, Flow Matching uses 32 steps, and the iMF presets share a checkpoint. Guidance matches the table above. Compare scores only with the same reference split, preprocessing and sample count. Lower scores indicate closer feature distributions, not necessarily better class adherence.
