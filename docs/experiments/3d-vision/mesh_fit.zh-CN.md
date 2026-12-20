# 从多张图片拟合三维网格

从一个球开始，怎样把它变成一头奶牛？这个实验用 12 个角度的图片作为参照，逐步调整球面上三角网格的形状和颜色。最后换到训练时没见过的角度，看看牛角和四条腿是什么样子。

## 用 CPU 运行

先激活 [TinyExp 源码环境](../../getting-started.zh-CN.md#from-source)。实验还需要 PyTorch3D。在装有 C++ 编译器的 Linux 机器上，可以针对当前 PyTorch 编译一次 CPU 版本。

```bash
uv pip install setuptools wheel
PYTORCH3D_FORCE_NO_CUDA=1 uv pip install --no-build-isolation-package pytorch3d \
  'git+https://github.com/facebookresearch/pytorch3d.git@590f1630a5c83e053d7f34af2b2c0b4cb3794282'
```

如果已有匹配的 PyTorch3D，可以直接运行下面的命令。其他平台请参考 [PyTorch3D 安装指南](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md)。

```bash
OMP_NUM_THREADS=2 python -m tinyexp.examples.vision_3d.mesh_fit_exp
```

首次运行会下载奶牛模型。打开 **`output/mesh_fit_exp/comparison.png`**，依次查看目标、初始球体、拟合出的形状和上色后的结果。用三维查看器打开同目录的 `fitted.ply`，可以旋转网格。

![从训练时未使用的相机角度观察奶牛、初始球体、拟合出的形状和最终颜色](../../assets/mesh-fit-cow.png)

## 和完整的 PyTorch3D 教程对比

![两个视角下的真实模型、默认 CPU 结果和使用 20 个视角的完整实验结果](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/mesh-fit-full-comparison.png)

每行从左到右依次是目标、上面的 CPU 实验结果，以及按 [PyTorch3D 教程](https://pytorch3d.org/tutorials/fit_textured_mesh)使用 20 个视角的 TinyExp 结果。

在 RTX 4080 上，TinyExp 和原教程的 Notebook 每个阶段都运行了 2,000 步。用平方 Chamfer 距离衡量最终彩色网格与原模型的形状差异，越低表示越接近。TinyExp 测得 **0.002405**，原教程测得 **0.002335**。

复现这组对比需要 CUDA 版 PyTorch3D。下面的命令复用 CPU 实验下载的奶牛模型。

```bash
curl -fLO https://raw.githubusercontent.com/facebookresearch/pytorch3d/590f1630a5c83e053d7f34af2b2c0b4cb3794282/docs/tutorials/fit_textured_mesh.ipynb
TINYEXP_MESH_NOTEBOOK=fit_textured_mesh.ipynb TINYEXP_COW_DIR=./output/mesh_fit_exp/cow_mesh \
  python -m pytest -qs tests/examples/test_mesh_fit_exp.py::test_full_tutorial_parity
```
