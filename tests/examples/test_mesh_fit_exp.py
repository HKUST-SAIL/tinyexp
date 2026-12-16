import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_cpu_fit_exports_learned_geometry_and_colors(tmp_path: Path) -> None:
    import torch

    pytest.importorskip("pytorch3d")
    from PIL import Image
    from pytorch3d.io import IO, load_obj

    from tinyexp.examples.vision_3d.mesh_fit_exp import Exp

    # A textured tetrahedron exercises the tutorial's OBJ/MTL/PNG input path offline.
    (tmp_path / "cow.obj").write_text(
        "mtllib cow.mtl\nv 1 0 0\nv -1 0 0\nv 0 1 0\nv 0 0 1\n"
        "vt 0 0\nvt 1 0\nvt 0 1\nusemtl red\nf 1/1 2/2 3/3\nf 1/1 4/2 2/3\nf 2/1 4/2 3/3\nf 3/1 4/2 1/3\n"
    )
    (tmp_path / "cow.mtl").write_text("newmtl red\nmap_Kd cow_texture.png\n")
    Image.new("RGB", (2, 2), "red").save(tmp_path / "cow_texture.png")
    exp = Exp(output_root=str(tmp_path), exp_name="fit")
    exp.fit_cfg = Exp.FitCfg(
        cow_dir=str(tmp_path), image_size=16, num_views=3, sphere_level=1, shape_steps=2, color_steps=2
    )
    exp.run()

    output = Path(exp.get_run_dir())
    verts, faces, _ = load_obj(output / "fitted.obj", load_textures=False)
    colored = IO().load_mesh(output / "fitted.ply")
    torch.testing.assert_close(verts, colored.verts_packed())
    assert torch.equal(faces.verts_idx, colored.faces_packed())
    assert torch.isfinite(verts).all()
    assert colored.textures.verts_features_packed().std() > 0
    with Image.open(output / "comparison.png") as image:
        assert image.width > 3 * image.height


@pytest.mark.parametrize("fit_color", [False, True], ids=["silhouette", "textured"])
def test_two_view_loss_matches_tutorial(fit_color: bool) -> None:
    import torch

    pytest.importorskip("pytorch3d")
    from pytorch3d.loss import mesh_edge_loss, mesh_laplacian_smoothing, mesh_normal_consistency
    from pytorch3d.renderer import (
        FoVPerspectiveCameras,
        MeshRasterizer,
        MeshRenderer,
        RasterizationSettings,
        SoftPhongShader,
        SoftSilhouetteShader,
        TexturesVertex,
        look_at_view_transform,
    )
    from pytorch3d.utils import ico_sphere

    from tinyexp.examples.vision_3d.mesh_fit_exp import Exp, mesh_fit_loss

    # Compare the production batch with the two single-camera renders in fit_textured_mesh.ipynb.
    cfg = Exp.FitCfg(image_size=24)
    actual_renderer = cfg.build_renderer()
    reference_renderer = MeshRenderer(
        MeshRasterizer(
            raster_settings=RasterizationSettings(
                image_size=24, blur_radius=math.log(9999) * 1e-4, faces_per_pixel=16, bin_size=0
            )
        ),
        SoftPhongShader(device="cpu") if fit_color else SoftSilhouetteShader(),
    )
    rotation, translation = look_at_view_transform(2.7, [17, -23], [71, -36])
    cameras = FoVPerspectiveCameras(R=rotation, T=translation)
    sphere = ico_sphere(1)
    verts = sphere.verts_packed()
    target_mesh = sphere.offset_verts(verts * torch.tensor([-0.3, 0.12, -0.18]))
    target_mesh.textures = TexturesVertex(verts_features=[(verts + 1) / 2])
    targets = torch.cat([reference_renderer(target_mesh, cameras=cameras[i]) for i in range(2)])
    gradients = []
    losses = []
    updates = []
    renders = []
    actual_renderer.register_forward_hook(lambda _, args, output: renders.append(output.detach()))
    for reference in (False, True):
        offsets = (verts.sin() * 0.05).requires_grad_()
        colors = (0.5 + verts * 0.2).requires_grad_()
        mesh = sphere.offset_verts(offsets)
        mesh.textures = TexturesVertex(verts_features=[colors])
        optimizer = torch.optim.Adam([offsets, colors], lr=cfg.lr)
        if reference:
            # As in the upstream loop, apply each shape prior once and average image losses by view.
            loss = 0.1 * mesh_edge_loss(mesh) + 0.01 * mesh_normal_consistency(mesh)
            loss += 0.1 * mesh_laplacian_smoothing(mesh, method="uniform")
            for i in range(2):
                image = reference_renderer(mesh, cameras=cameras[i])[0]
                channels = slice(None) if fit_color else slice(3, 4)
                torch.testing.assert_close(renders[0][i, ..., channels], image[..., channels], atol=2e-6, rtol=0)
                loss += torch.nn.functional.mse_loss(image[..., 3], targets[i, ..., 3]) / 2
                if fit_color:
                    loss += torch.nn.functional.mse_loss(image[..., :3], targets[i, ..., :3]) / 2
        else:
            loss = mesh_fit_loss(mesh, actual_renderer, cameras, targets, fit_color=fit_color)
        losses.append(loss.detach())
        loss.backward()
        color_grad = colors.grad if colors.grad is not None else torch.zeros_like(colors)
        assert (color_grad.abs().max() > 0) == fit_color
        gradients.append(torch.cat([offsets.grad, color_grad]))
        optimizer.step()
        updates.append(torch.cat([offsets, colors]).detach())
    for pair, atol in ((losses, 1e-6), (gradients, 1e-5), (updates, 1e-5)):
        torch.testing.assert_close(*pair, atol=atol, rtol=0)
    print(
        f"fit_color={fit_color}, loss delta={abs(losses[0] - losses[1]):.3g}, "
        f"max gradient delta={(gradients[0] - gradients[1]).abs().max():.3g}, "
        f"max Adam delta={(updates[0] - updates[1]).abs().max():.3g}"
    )


@pytest.mark.skipif(not os.getenv("TINYEXP_COW_DIR"), reason="Full CPU fit requires local tutorial cow assets")
def test_tutorial_cow_reconstruction(tmp_path: Path) -> None:
    import torch
    from pytorch3d.io import IO, load_objs_as_meshes
    from pytorch3d.loss import chamfer_distance
    from pytorch3d.ops import sample_points_from_meshes
    from pytorch3d.utils import ico_sphere

    from tinyexp.examples.vision_3d.mesh_fit_exp import Exp

    exp = Exp(output_root=str(tmp_path), exp_name="cow")
    exp.fit_cfg.cow_dir = os.environ["TINYEXP_COW_DIR"]
    exp.run()
    run_dir = Path(exp.get_run_dir())
    metrics = re.findall(
        r"(initial|shape|color): held-out silhouette MSE=([\d.]+), RGB MSE=([\d.]+)", (run_dir / "log.txt").read_text()
    )
    errors = {stage: (float(alpha), float(rgb)) for stage, alpha, rgb in metrics}
    assert errors["shape"][0] < 0.25 * errors["initial"][0]
    assert errors["color"][1] < 0.75 * errors["shape"][1]

    # Evaluate the exported mesh in the target's frame. The optimizer never sees sampled 3D points.
    target = load_objs_as_meshes([str(Path(exp.fit_cfg.cow_dir) / "cow.obj")])
    center = target.verts_packed().mean(0)
    scale = (target.verts_packed() - center).abs().max().item()
    fitted = IO().load_mesh(run_dir / "fitted.ply")
    distances = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        target_points = (sample_points_from_meshes(target, 4096) - center) / scale
        for mesh in (ico_sphere(2), fitted):
            points = sample_points_from_meshes(mesh, 4096)
            if mesh is fitted:
                points = (points - center) / scale
            distances.append(chamfer_distance(points, target_points)[0].item())
    print(f"Normalized squared Chamfer: sphere={distances[0]:.6f}, fitted={distances[1]:.6f}")
    assert distances[1] < 0.25 * distances[0]


@pytest.mark.skipif(not os.getenv("TINYEXP_MESH_NOTEBOOK"), reason="Requires the pinned PyTorch3D notebook")
def test_full_tutorial_parity(tmp_path: Path) -> None:
    import numpy as np
    import torch
    from pytorch3d.io import IO
    from pytorch3d.loss import mesh_edge_loss, mesh_laplacian_smoothing, mesh_normal_consistency
    from pytorch3d.renderer import (
        FoVPerspectiveCameras,
        MeshRasterizer,
        MeshRenderer,
        PointLights,
        RasterizationSettings,
        SoftPhongShader,
        SoftSilhouetteShader,
        TexturesVertex,
        look_at_view_transform,
    )
    from pytorch3d.utils import ico_sphere
    from torchvision.utils import save_image
    from tqdm import tqdm

    from tinyexp.examples.vision_3d.mesh_fit_exp import Exp, mesh_fit_loss

    raw = Path(os.environ["TINYEXP_MESH_NOTEBOOK"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != "a67bcab9ac5fb6738358ca935b6f4b663b1bd4071278c3fe72005a63b552e01c":
        raise ValueError("Expected fit_textured_mesh.ipynb from PyTorch3D commit 590f1630")  # noqa: TRY003
    cells = json.loads(raw)["cells"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Exp.FitCfg(device=str(device), cow_dir=os.getenv("TINYEXP_COW_DIR", ""))
    mesh, center, scale = cfg.build_target(tmp_path)
    steps = 2000
    rotation, translation = look_at_view_transform(2.7, torch.linspace(0, 360, 20), torch.linspace(-180, 180, 20))
    cameras = FoVPerspectiveCameras(device=device, R=rotation, T=translation)
    lights = PointLights(device=device, location=[[0, 0, -3.0]])
    soft = {"image_size": 128, "blur_radius": np.log(9999) * 1e-4, "faces_per_pixel": 50}
    silhouette = MeshRenderer(MeshRasterizer(raster_settings=RasterizationSettings(**soft)), SoftSilhouetteShader())
    phong = SoftPhongShader(device=device, lights=lights)
    textured = MeshRenderer(
        MeshRasterizer(raster_settings=RasterizationSettings(**soft, perspective_correct=False)), phong
    )
    rgb = MeshRenderer(MeshRasterizer(raster_settings=RasterizationSettings(image_size=128, faces_per_pixel=1)), phong)
    # Render one target at a time to bound memory. Both implementations consume the same tensors.
    with torch.no_grad():
        targets = torch.cat(
            [
                torch.cat(
                    [rgb(mesh, cameras=cameras[i])[..., :3], silhouette(mesh, cameras=cameras[i])[..., 3:]], dim=-1
                )
                for i in range(20)
            ]
        )
    sphere = ico_sphere(4, device)
    test_r, test_t = look_at_view_transform(2.7, [15, -15, 35, -35], [45, 135, -135, -45])
    test_cams = FoVPerspectiveCameras(device=device, R=test_r, T=test_t)
    summary = {}
    for stage in ("silhouette", "textured"):
        fit_color = stage == "textured"
        renderer = textured if fit_color else silhouette
        seed = 43 if fit_color else 42
        ref = {
            "src_mesh": sphere,
            "device": device,
            "torch": torch,
            "np": SimpleNamespace(random=np.random.RandomState(seed)),
            "tqdm": tqdm,
            "num_views": 20,
            "target_rgb": targets[..., :3],
            "target_silhouette": targets[..., 3],
            "target_cameras": cameras,
            "renderer_silhouette": silhouette,
            "renderer_textured": textured,
            "lights": lights,
            "mesh_edge_loss": mesh_edge_loss,
            "mesh_laplacian_smoothing": mesh_laplacian_smoothing,
            "mesh_normal_consistency": mesh_normal_consistency,
            "TexturesVertex": TexturesVertex,
            "visualize_prediction": lambda *args, **kwargs: None,
        }

        def run_cell(index, namespace):
            # The digest above pins the executable cells. Omit only IPython's plotting magic.
            source = "".join(cells[index]["source"]).replace("%matplotlib inline", "")
            exec(compile(source, f"fit_textured_mesh.ipynb:cell{index}", "exec"), namespace)  # noqa: S102

        run_cell(27, ref)
        if fit_color:
            run_cell(34, ref)
        ref["Niter"] = steps
        run_cell(36 if fit_color else 29, ref)
        reference_curve = sum(np.asarray(term["values"]) * term["weight"] for term in ref["losses"].values())
        ref_offsets = ref["deform_verts"].detach()
        ref_colors = ref["sphere_verts_rgb"].detach()[0] if fit_color else None
        del ref

        schedule = np.random.RandomState(seed)
        offsets = torch.nn.Parameter(torch.zeros_like(ref_offsets))
        colors = torch.nn.Parameter(torch.full_like(offsets, 0.5))
        optimizer = torch.optim.SGD([offsets, colors] if fit_color else [offsets], lr=1, momentum=0.9)
        actual_curve = []
        with (tmp_path / f"{stage}.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(["step", "camera_a", "camera_b", "upstream_loss", "tinyexp_loss"])
            for i in tqdm(range(steps), desc=f"TinyExp {stage}"):
                views = schedule.permutation(20)[:2].tolist()
                fitted = sphere.offset_verts(offsets)
                if fit_color:
                    fitted.textures = TexturesVertex(verts_features=[colors])
                optimizer.zero_grad()
                loss = mesh_fit_loss(
                    fitted,
                    renderer,
                    cameras[views],
                    targets[views],
                    fit_color=fit_color,
                    edge_weight=1,
                    laplacian_weight=1,
                )
                actual_curve.append(loss.item())
                loss.backward()
                optimizer.step()
                writer.writerow([i + 1, *views, reference_curve[i], actual_curve[-1]])

        # Compare both meshes after the last update, in the same coordinate system.
        with torch.no_grad():
            predictions = []
            for name, deform, color in (("upstream", ref_offsets, ref_colors), ("tinyexp", offsets, colors)):
                fitted = sphere.offset_verts(deform)
                if fit_color:
                    fitted.textures = TexturesVertex(verts_features=[color])
                images = torch.cat([renderer(fitted, cameras=test_cams[i]) for i in range(4)])
                predictions.append(images[..., :3] if fit_color else images[..., 3:])
                save_image(predictions[-1].permute(0, 3, 1, 2), tmp_path / f"{stage}-{name}.png", nrow=4)
                exported = fitted.scale_verts(scale).offset_verts(center.expand_as(deform))
                if fit_color:
                    exported.textures = TexturesVertex(verts_features=[color.clamp(0, 1)])
                IO().save_mesh(exported, tmp_path / f"{stage}-{name}.ply")
            delta = np.abs(reference_curve - actual_curve)
            summary[stage] = {
                "steps": steps,
                "seed": seed,
                "first_loss_delta": delta[0],
                "mean_loss_delta": delta.mean(),
                "max_loss_delta": delta.max(),
                "upstream_last_loss": reference_curve[-1],
                "tinyexp_last_loss": actual_curve[-1],
                "normalized_vertex_rmse": (offsets - ref_offsets).square().mean().sqrt().item(),
                "held_out_render_rmse": (predictions[0] - predictions[1]).square().mean().sqrt().item(),
            }
        (tmp_path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        assert delta[0] < 1e-5
        assert summary[stage]["normalized_vertex_rmse"] < 0.03
        assert summary[stage]["held_out_render_rmse"] < 0.12
    print(f"Full tutorial comparison artifacts: {tmp_path}")
