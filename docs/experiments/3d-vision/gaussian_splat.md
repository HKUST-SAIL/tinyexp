---
html_title: "3D Gaussian Splatting on CPU: Reconstruct a Duck in PyTorch"
description: >-
  Fit 96 Gaussians to 24 views. Compare the beak after 120 and 720 steps,
  then test the model against the nearest training photo on four unseen views.
---

# 3D Gaussian Splatting on CPU: reconstruct a duck from 24 views

[Run in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb) · [Read the single-file PyTorch trainer](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py)

**Can 96 soft, colored blobs predict a view the camera never captured for training?** Watch the beak as the camera moves. The left scene has random parameters. The other two show the same initialization after 120 and 720 updates. Each column uses a fixed 3D scene throughout the orbit.

![A camera orbits the same scene at initialization, 120 and 720 steps. The beak becomes distinct in the final column.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/b154d9aec235c0433dbc40deba5e5acf733bab21/docs/gaussian-duck-orbit.webp)

## Run offline on CPU

Run in a writable directory. The package includes the photos and camera poses, so training works offline without CUDA or pretrained weights.

Already installed TinyExp for the CPU lab? Skip the first line. Otherwise, see [CPU-only setup for Linux or Windows](../../getting-started.md#cpu-only-pytorch) or the [installation guide](../../getting-started.md#from-pypi).

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_3d.gaussian_splat_exp
```

Open `output/gaussian_splat_exp/comparison.png`. Look at the second column: is the beak in the right place?

![Four held-out duck views; rows show target images, nearest training images, and the fitted Gaussian scene.](../../assets/gaussian-splat-duck.png)

Each column shows the same camera. From top to bottom: the **target**, the training photo taken from the **nearest camera center**, and the **trained splats**. On the four 48×48 held-out views, the default seed-42 CPU run reached **22.46 dB RGB PSNR**, versus **18.64 dB** for the nearest photo. This is a single small synthetic scene, not a geometry benchmark.

One run took **9.65 s** with **883 MiB peak process RSS** on an Intel Xeon Silver 4314 (one CPU thread, Python 3.12.10, TinyExp 0.2.3, PyTorch 2.15.0). A second setup with PyTorch 2.11.0+cpu took **9.36 s** and **375 MiB**. Both include Python startup, 720 updates, evaluation and export, not installation. These are individual measurements, not minimum requirements.

In `output/gaussian_splat_exp/`:

- `comparison.png` shows the three rows above. `log.txt` records PSNR over all test pixels and views.
- `last.ckpt` stores the splats, optimizer, sampler state and held-out cameras. Run `python -m tinyexp.examples.vision_3d.gaussian_splat_exp mode=render` to write `render.png` in a fresh process without the original photos. To continue training, set `resume_from` to the checkpoint and increase `train_cfg.steps` (total updates).
- `scene.ply` contains positions, degree-zero spherical-harmonic colors, opacity logits, log-scales and quaternions. Open it in a Gaussian viewer such as [SuperSplat](https://superspl.at/editor). It has no triangle faces; use the [mesh-fitting example](mesh_fit.md) if you need a triangle mesh.

## What does the model learn?

The [bundled data](https://github.com/HKUST-SAIL/tinyexp/tree/dev/tinyexp/examples/assets/gaussian_duck) contains the 24 synthetic 48×48 training images below and the position and orientation of each camera. The trainer never sees the original geometry. Four other images are used only for evaluation.

![All 24 training views of the synthetic duck, including its sides, front and back.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-duck-inputs.png)

The [single-file experiment](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py) includes commands, configuration, training, evaluation and PLY export. Read these three parts first:

1. [Initialize the scene](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py#L63-L70). Each Gaussian stores 3 coordinates, 4 rotation values, 3 scales, 3 color values and 1 opacity. That is **96 × 14 = 1,344 trainable scalars**. The camera poses stay fixed.
2. [Render one view](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py#L72-L120). Project the 3D ellipsoids onto the image as soft ellipses. Blend them front to back: an opaque beak can hide the body behind it.
3. [Correct the scene](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py#L268-L280). Pick one training view and sample 512 pixel positions with replacement. Adam updates the Gaussians to reduce the absolute RGB error at those pixels.

```python
prediction = model(views[index], width, height, cameras["focal"], pixels[batch])
loss = F.l1_loss(prediction, targets[index, batch])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

![Four training images on the left, and four fixed test cameras as the scene changes on the right.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-training.webp)

Here the cameras stay still and **the model changes**. In the orbit at the top, **the camera moves** and each model stays fixed.

## Compare 120 and 720 steps

**Trace one pixel on the beak.** Suppose two overlapping splats each have opacity 0.6 at that pixel. [The front splat takes 60%](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_3d/gaussian_splat_exp.py#L110-L120). The back one gets 60% of what remains: 24%. White fills the last 16%. If you swap their depth order, which color dominates? Look for an angle where the beak overlaps the body.

After the default 720-step run, reduce the training budget while keeping the same seed. Use a new name so you can compare the two runs.

```bash
python -m tinyexp.examples.vision_3d.gaussian_splat_exp train_cfg.steps=120 exp_name=duck120
```

![The same four unseen views after 120 steps (top) and 720 steps (bottom).](../../assets/gaussian-splat-steps.png)

These are the bottom rows of the two `comparison.png` files. Look at the outline of the beak and the blue wing. Higher PSNR means lower pixel error on the same four test views. It does not measure 3D geometry directly.

| Seed 42, 48×48 test images | Initialization | Nearest training image | 120 updates | 360 updates | 720 updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB PSNR | 10.70 dB | 18.64 dB | 20.24 dB | 21.55 dB | 22.46 dB |

In [Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb), choose **Runtime > Run all**. Change `steps` to 360 and rerun the trial. Then set `angle` to 90 and rerun only the last cell. It rotates the camera around the vertical axis starting at the first test view. These extra angles do not enter the score.

## Try your own idea

**Would smaller splats sharpen the beak?** In an [editable checkout](../../getting-started.md#from-source), open `tinyexp/examples/vision_3d/gaussian_splat_exp.py`. In `GaussianScene.__init__`, change `math.log(0.12)` to `math.log(0.06)` for `self.log_scales`. This halves the starting size but still lets each splat grow. Run the CPU training command again with `exp_name=duck_small`.

With seed 42, 96 splats and 720 updates, RGB PSNR on the four new views rose from **22.46 to 22.81 dB**. That score covers the whole image. Compare the beak in the second column of both `comparison.png` files. Can you see where the improvement came from?

## Higher quality on one GPU

From the source checkout, generate native **256×256** images (2× supersampling) from 96 training cameras at four elevations. The four test cameras are exactly the ones in the 48px CPU fixture. The first command takes a new output directory; if it already contains a generated scene, skip this command. No downloads or native rasterizer builds are needed.

```bash
OPENBLAS_NUM_THREADS=1 python scripts/render_gaussian_duck.py output/duck256
python -m tinyexp.examples.vision_3d.gaussian_splat_exp device=cuda exp_name=duck256_detail \
    scene_cfg.data_root=output/duck256 scene_cfg.image_size=256 \
    train_cfg.num_gaussians=1536 train_cfg.steps=12000 train_cfg.pixels_per_step=1024
python -m tinyexp.examples.vision_3d.gaussian_splat_exp mode=render device=cuda exp_name=duck256_detail
```

The high-resolution photos are generated from the scene, not enlarged from the CPU inputs. `scene_cfg.image_size` is a downsampling limit; changing it alone on the bundled dataset cannot add detail. Open `output/duck256_detail/comparison.png` for target, nearest training photo and fitted views, or load `scene.ply` in a splat viewer.

![Four 256px held-out views of the duck: targets, the original CPU fit re-rendered at 256px, and the single-GPU fit.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/gaussian-splat-duck-gpu.png)

The middle row re-renders the original 96-Gaussian CPU checkpoint at 256px. It is not an enlarged PNG. All rows share the same cameras. The foreground column below scores target pixels with alpha above 0.5, so matching the white background cannot hide missing detail on the duck.

| Fit (seed 42) | Input views | Gaussians / updates | RGB PSNR at 256px | Foreground PSNR | Run time |
| --- | --- | --- | ---: | ---: | ---: |
| CPU, 48px training | 24 × 48px | 96 / 720 | 22.41 dB | 16.57 dB | — |
| Single H100, short run | 96 × 256px | 768 / 4,400 | 28.24 dB | 23.64 dB | 30 s |
| **Single H100, full run** | **96 × 256px** | **1,536 / 12,000** | **29.65 dB** | **24.94 dB** | **68 s** |

Times include training, checkpoint and PLY export, and held-out evaluation, excluding input generation and job startup. Peak CUDA tensor allocation was 183 MiB and 231 MiB respectively (PyTorch 2.7.1+cu126). Copying the nearest of the 96 training photos gives 22.51 dB. On the 12,000-step checkpoint, the CUDA renderer differed from the pinned gsplat CPU reference below by at most `9.54e-7` in RGB on 192 seeded pixels (40 foreground and 8 background per test view). The GPU-exported PLY had the same header and at most `4.77e-7` difference per float versus the gsplat CPU exporter.

## Your own cameras or images

From the directory where you trained the CPU duck, render the 24 training views instead of the four held-out views. Look up the camera file in the installed package so the command also works outside a source checkout:

```bash
duck_assets=$(python -c 'from importlib.resources import files; print(files("tinyexp.examples") / "assets/gaussian_duck")')
python -m tinyexp.examples.vision_3d.gaussian_splat_exp mode=render "render_cfg.camera_path='$duck_assets/transforms_train.json'"
```

Open `output/gaussian_splat_exp/render.png` for the new grid. To use your own camera trajectory, replace the JSON path with yours. It needs `camera_angle_x` and a `frames` list with a `transform_matrix` per frame. Rendering uses the test image dimensions stored in the checkpoint; `file_path` is unnecessary.

To train from your own images, set `scene_cfg.data_root` to a local directory with `transforms_train.json` and `transforms_test.json` in the same format. Each frame also needs a `file_path` relative to that directory (extensionless paths use `.png`). Use disjoint train/test photos and poses. Cameras are centered, square-pixel pinholes: horizontal FOV in radians, rigid OpenGL **camera-to-world** matrices, +X right, +Y up, −Z forward. Use consistent image dimensions within a split. RGBA inputs are composited over white; `scene_cfg.image_size` limits the longest edge. Center the object near the world origin at roughly unit scale: initialization is uniform in `[-0.6, 0.6]³`. Uncalibrated phone photos need poses first.

## What matches upstream?

This is a fixed-count, view-independent version of [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/): it learns centers, anisotropic scales, rotations, RGB and opacity from sampled pixels. It does not implement densification, high-order spherical harmonics, or the tiled CUDA renderer. The comparison below checks the numerical building blocks, not the full original training recipe.

The [CPU test](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tests/examples/test_gaussian_splat_exp.py) runs the same seven anisotropic Gaussians, three cameras, RGB targets and three Adam updates on both sides. It uses the unmodified [gsplat v1.5.3 projection functions](https://github.com/nerfstudio-project/gsplat/blob/937e29912570c372bed6747a5c9bf85fed877bae/gsplat/cuda/_torch_impl.py) and [gsplat v0.1.11 scalar rasterizer](https://github.com/nerfstudio-project/gsplat/blob/2ddee2a7d62d079dc2e169b5aca86c795db9753e/gsplat/_torch_impl.py). The latter runs entirely on CPU; its centers are shifted by half a pixel to match the newer coordinate convention. No TinyExp rendering code is used to compute the reference image.

| Compared across the three steps (float32) | Maximum absolute difference observed |
| --- | ---: |
| Projected center / inverse covariance | `4.77e-7` / `3.58e-7` |
| Rendered RGB / L1 loss | `2.98e-7` / `5.96e-8` |
| Gradient over all five parameter tensors / parameter after Adam | `2.98e-8` / `1.19e-7` |

As a separate end-to-end check, we loaded the **trained 96-Gaussian checkpoint** and rendered all four 48×48 held-out cameras through both implementations. The largest absolute RGB difference over all pixels and channels was **`1.67e-6`** on a `[0, 1]` scale.

The default offline test uses recorded **upstream** tensors. To rerun the comparison against upstream source, fetch these three files; the test verifies their SHA-256 hashes before running the functions. The trained duck PLY also matched the [gsplat v1.5.3 exporter](https://github.com/nerfstudio-project/gsplat/blob/937e29912570c372bed6747a5c9bf85fed877bae/gsplat/exporter.py) byte for byte, and PlayCanvas SplatTransform 3.13.1 imported all 96 splats.

```bash
export GSPLAT_REFERENCE_DIR="$(mktemp -d)"
base=https://raw.githubusercontent.com/nerfstudio-project/gsplat
v153=937e29912570c372bed6747a5c9bf85fed877bae
v0111=2ddee2a7d62d079dc2e169b5aca86c795db9753e
curl -fsSL "$base/$v153/gsplat/cuda/_torch_impl.py" -o "$GSPLAT_REFERENCE_DIR/projection.py"
curl -fsSL "$base/$v0111/gsplat/_torch_impl.py" -o "$GSPLAT_REFERENCE_DIR/legacy_raster.py"
curl -fsSL "$base/$v153/gsplat/exporter.py" -o "$GSPLAT_REFERENCE_DIR/exporter.py"
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q -rP tests/examples/test_gaussian_splat_exp.py
```
