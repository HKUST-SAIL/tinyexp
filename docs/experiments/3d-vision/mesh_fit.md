# Fit a 3D mesh from images

Fit a sphere to 12 views of a cow, then inspect the colored mesh from a new angle.

## Run on CPU

Activate the [TinyExp source environment](../../getting-started.md#from-source). This example needs one extra package, PyTorch3D. On Linux with a C++ compiler, build it once against the installed PyTorch:

```bash
uv pip install setuptools wheel
PYTORCH3D_FORCE_NO_CUDA=1 uv pip install --no-build-isolation-package pytorch3d \
  'git+https://github.com/facebookresearch/pytorch3d.git@590f1630a5c83e053d7f34af2b2c0b4cb3794282'
```

If you already have a matching PyTorch3D build, go straight to the run command. For other platforms, see the [PyTorch3D installation guide](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).

```bash
OMP_NUM_THREADS=2 python -m tinyexp.examples.vision_3d.mesh_fit_exp
```

The first run downloads the cow. Open **`output/mesh_fit_exp/comparison.png`** to see the target, starting sphere, fitted shape and final colors. Open `fitted.ply` in the same directory to rotate the mesh.

![The four stages viewed from a camera held out of training.](../../assets/mesh-fit-cow.png)

## Full tutorial comparison

![Two views, each showing the target cow, default CPU fit and full 20-view TinyExp fit from left to right.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/mesh-fit-full-comparison.png)

From left to right, each row shows the target, the CPU result above and a 20-view fit following the [PyTorch3D tutorial](https://pytorch3d.org/tutorials/fit_textured_mesh).

On an RTX 4080, TinyExp and the upstream notebook each ran 2,000 steps per stage. The final textured meshes had squared Chamfer distances to the cow of **0.002405** (TinyExp) and **0.002335** (upstream). Lower is better.

To reproduce with a CUDA build of PyTorch3D, reuse the cow downloaded by the CPU run:

```bash
curl -fLO https://raw.githubusercontent.com/facebookresearch/pytorch3d/590f1630a5c83e053d7f34af2b2c0b4cb3794282/docs/tutorials/fit_textured_mesh.ipynb
TINYEXP_MESH_NOTEBOOK=fit_textured_mesh.ipynb TINYEXP_COW_DIR=./output/mesh_fit_exp/cow_mesh \
  python -m pytest -qs tests/examples/test_mesh_fit_exp.py::test_full_tutorial_parity
```
