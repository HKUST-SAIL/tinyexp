"""Offline CPU regressions. GSPLAT_REFERENCE_DIR also runs the pinned upstream functions live."""

import __future__

import ast
import hashlib
import json
import math
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from tinyexp.examples.vision_3d.gaussian_splat_exp import Exp, GaussianScene, pixel_centers


@pytest.fixture(autouse=True)
def cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


def reference_scene():
    model = GaussianScene(7)
    with torch.no_grad():
        model.means.copy_(
            torch.tensor(
                [
                    [0, 0, 0.3],
                    [-0.3, 0.25, 0],
                    [0.45, -0.22, 0.6],
                    [0.04, 0.03, 0.9],
                    [-0.14, 0.07, 0.55],
                    [0, 0, -5],
                    [16, 0, 0],
                ]
            )
        )
        model.log_scales.copy_(torch.linspace(-2.1, -0.4, 21).reshape(7, 3))
        model.quats.copy_(torch.sin(torch.arange(28).reshape(7, 4) * 0.7 + 1))
        model.opacity.copy_(torch.linspace(-0.5, 3, 7))
        model.color.copy_(torch.cos(torch.arange(21).reshape(7, 3) * 0.8))
    return model


def upstream_render(upstream, model, view, width, height, focal):
    cov, _ = upstream["_quat_scale_to_covar_preci"](model.quats, model.log_scales.exp(), compute_preci=False)
    k = torch.tensor([[[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]])
    view4 = torch.cat((view, torch.tensor([[0, 0, 0, 1]])))
    radii, centers, z, conic, _ = upstream["_fully_fused_projection"](model.means, cov, view4[None], k, width, height)
    live = torch.where((radii[0] > 0).all(dim=1))[0]
    ids = live[z[0, live].argsort()]
    # A single tile covers the test image. v0.1.11 samples integer centers; v1.5.3 projects to half-integers.
    image, _, _ = upstream["rasterize_forward"](
        (1, 1),
        (height, width),
        (width, height),
        ids,
        torch.tensor([[0, len(ids)]]),
        centers[0] - 0.5,
        conic[0],
        model.color.sigmoid(),
        model.opacity.sigmoid(),
        torch.ones(3),
    )
    return ids, centers[0, ids], conic[0, ids], image


def reference_case(upstream=None):
    """Identical inputs, target, sample order and three Adam updates for both renderers."""
    model = reference_scene()
    optimizer = Exp.TrainCfg().build_optimizer(model)
    width, height, focal = 9, 7, 12.0
    pixels = pixel_centers(width, height, torch.device("cpu"))
    target = torch.stack((pixels[:, 0] / width, pixels[:, 1] / height, pixels[:, 0] * 0.08 + 0.1), dim=1)
    records = {}
    for step, theta in enumerate((0.2, -0.35, 0.1)):
        c, s = math.cos(theta), math.sin(theta)
        view = torch.tensor([[c, 0, s, -0.05], [0, 1, 0, 0.08], [-s, 0, c, 2.5]])
        if upstream is None:
            ids, uv, conics = model.project(view, width, height, focal)
            rgb = model(view, width, height, focal, pixels)
        else:
            ids, uv, conics, image = upstream_render(upstream, model, view, width, height, focal)
            rgb = image.reshape(-1, 3)
        loss = F.l1_loss(rgb, target)
        optimizer.zero_grad()
        loss.backward()
        records.update(
            {
                f"{name}_{step}": value.detach().clone()
                for name, value in (("ids", ids), ("uv", uv), ("conics", conics), ("rgb", rgb), ("loss", loss))
            }
        )
        for name, param in model.named_parameters():
            records[f"grad_{name}_{step}"] = param.grad.clone()
        optimizer.step()
        for name, param in model.named_parameters():
            records[f"adam_{name}_{step}"] = param.detach().clone()
    return records


def load_upstream(directory):
    # Hash the complete upstream sources before extracting unchanged function bodies. This avoids
    # importing CUDA and jaxtyping, dependencies of unrelated functions in the same modules.
    sources = {
        "projection.py": (
            "bb0a7d1a9bbabb9d6e610883cc1af63065898924df1d64d6cf72fcabd2f1cd19",
            {
                "_quat_to_rotmat",
                "_quat_scale_to_covar_preci",
                "_world_to_cam",
                "_persp_proj",
                "_fully_fused_projection",
            },
        ),
        "legacy_raster.py": ("780222cd5db00b89c9a048fb50fc071a9f86bc349841e1d17c77c945dcbccbd9", {"rasterize_forward"}),
        "exporter.py": ("f0154e4f2e0276921cfdd1c028c9e5557a2afbfe511a6f5d3f280f275948f5e1", {"splat2ply_bytes"}),
    }
    symbols = {"torch": torch, "np": np, "F": F, "BytesIO": BytesIO}
    for name, (digest, names) in sources.items():
        raw = (Path(directory) / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, name
        tree = ast.parse(raw)
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in tree.body} == names
        exec(compile(tree, name, "exec", flags=__future__.annotations.compiler_flag), symbols)  # noqa: S102
    return symbols


def assert_reference(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        torch.testing.assert_close(value, expected[key], atol=3e-6, rtol=2e-5, msg=lambda m, k=key: f"{k}: {m}")


def test_gsplat_numerical_reference():
    with np.load(Path(__file__).with_name("gsplat_reference.npz")) as data:
        assert_reference(reference_case(), {key: torch.from_numpy(data[key]) for key in data.files})


@pytest.mark.skipif(not os.getenv("GSPLAT_REFERENCE_DIR"), reason="requires three pinned upstream source files")
def test_live_gsplat_projection_raster_gradients_adam_and_ply(tmp_path):
    upstream = load_upstream(os.environ["GSPLAT_REFERENCE_DIR"])
    ref = reference_case(upstream)
    actual = reference_case()
    assert_reference(actual, ref)
    for prefix in ("uv", "conics", "rgb", "loss", "grad", "adam"):
        print(prefix, max((v - ref[k]).abs().max().item() for k, v in actual.items() if k.startswith(prefix + "_")))
    model = reference_scene()
    model.export_ply(tmp_path / "scene.ply")
    expected = upstream["splat2ply_bytes"](
        model.means,
        model.log_scales,
        F.normalize(model.quats),
        model.opacity,
        (model.color.sigmoid() - 0.5) / 0.28209479177387814,
        torch.empty(len(model.means), 0),
    )
    assert (tmp_path / "scene.ply").read_bytes() == expected


def test_empty_view_and_transmittance_cutoff():
    model = GaussianScene(6)
    view = torch.eye(4)[:3]
    pixels = torch.tensor([[0.5, 0.5]])
    with torch.no_grad():
        model.means.zero_()
    background = model(view, 1, 1, 4, pixels)
    torch.testing.assert_close(background, torch.ones_like(background))
    background.sum().backward()
    assert model.means.grad.isfinite().all()
    with torch.no_grad():
        model.means[:, 2] = torch.arange(6) * 0.01 + 2
        model.opacity.fill_(100)
        model.color[0] = torch.tensor([100, -100, -100])
        model.color[1:] = -model.color[0]
    torch.testing.assert_close(model(view, 1, 1, 4, pixels), torch.tensor([[1, 0.001, 0.001]]))


def test_learned_duck_on_held_out_cameras(tmp_path):
    exp = Exp(output_root=str(tmp_path), exp_name="duck")
    exp.run()
    grid = torch.tensor(np.array(Image.open(tmp_path / "duck/comparison.png"))).float() / 255
    target, nearest, fitted = grid.chunk(3)
    assert F.mse_loss(fitted, target) < 0.65 * F.mse_loss(nearest, target)
    if directory := os.getenv("GSPLAT_REFERENCE_DIR"):
        upstream = load_upstream(directory)
        ckpt = exp.checkpoint_cfg.load_checkpoint(str(tmp_path / "duck/last.ckpt"), map_location="cpu")
        cameras = ckpt["extra_state"]["render_cameras"]
        width, height = cameras["size"]
        model = GaussianScene(exp.train_cfg.num_gaussians)
        model.load_state_dict(ckpt["model_state_dict"])
        with torch.no_grad():
            errors = []
            for view in cameras["views"]:
                _, _, _, ref = upstream_render(upstream, model, view, width, height, cameras["focal"])
                pixels = pixel_centers(width, height, torch.device("cpu"))
                actual = model(view, width, height, cameras["focal"], pixels).reshape_as(ref)
                torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-5)
                errors.append((ref - actual).abs().max().item())
            print(f"Trained checkpoint: max RGB delta over {len(errors)} full held-out views: {max(errors):.3g}")


def test_resume_and_standalone_render(tmp_path):
    exp = Exp(output_root=str(tmp_path), exp_name="full")
    exp.train_cfg.steps = 6
    exp.train_cfg.num_gaussians = 12
    exp.scene_cfg.image_size = 16
    exp.run()
    exp.exp_name = "split"
    exp.train_cfg.steps = 3
    exp.run()
    path = tmp_path / "split/last.ckpt"
    exp.resume_from = str(path)
    exp.train_cfg.steps = 6
    exp.run()
    full = exp.checkpoint_cfg.load_checkpoint(str(tmp_path / "full/last.ckpt"))
    split = exp.checkpoint_cfg.load_checkpoint(str(path))
    for key in ("model_state_dict", "optimizer_state_dict"):
        torch.testing.assert_close(full[key], split[key], rtol=0, atol=0)
    assert (tmp_path / "split/scene.ply").read_bytes() == (tmp_path / "full/scene.ply").read_bytes()
    exp.exp_name = "reloaded"
    exp.mode = "render"
    exp.scene_cfg.data_root = str(tmp_path / "no-source-photos")
    exp.run()
    actual = np.array(Image.open(tmp_path / "reloaded/render.png"))
    np.testing.assert_array_equal(actual, np.array(Image.open(tmp_path / "split/comparison.png"))[-16:])
    custom = tmp_path / "camera.json"
    custom.write_text(json.dumps({"camera_angle_x": 0.5, "frames": [{"transform_matrix": torch.eye(4).tolist()}]}))
    exp.render_cfg.camera_path = str(custom)
    exp.run()
    assert Image.open(tmp_path / "reloaded/render.png").size == (16, 16)


def test_local_nerf_camera_and_rgba_conventions(tmp_path):
    Image.new("RGBA", (18, 12), (20, 40, 80, 0)).save(tmp_path / "view.png")
    pose = torch.eye(4)
    pose[:3, 3] = torch.tensor([1, 2, 3])
    frame = {"file_path": "view", "transform_matrix": pose.tolist()}
    (tmp_path / "transforms_train.json").write_text(json.dumps({"camera_angle_x": math.pi / 2, "frames": [frame]}))
    images, cameras, _ = Exp.SceneCfg(data_root=str(tmp_path), image_size=9).load_split("train")
    assert images.shape == (1, 6, 9, 3) and (images == 255).all()
    assert cameras["focal"] == pytest.approx(4.5)
    # One unit right, one unit up, two units in front of this OpenGL camera.
    model = GaussianScene(1)
    with torch.no_grad():
        model.means[0] = torch.tensor([2, 3, 1])
    _, uv, _ = model.project(cameras["views"][0], *cameras["size"], cameras["focal"])
    torch.testing.assert_close(uv, torch.tensor([[6.75, 0.75]]))
