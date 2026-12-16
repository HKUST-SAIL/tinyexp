"""Fit a sphere to multi-view images of the PyTorch3D tutorial cow.

Modes : train | help
Run   :
    python -m tinyexp.examples.vision_3d.mesh_fit_exp mode=help
    python -m tinyexp.examples.vision_3d.mesh_fit_exp
    python -m tinyexp.examples.vision_3d.mesh_fit_exp fit_cfg.shape_steps=2 fit_cfg.color_steps=2
Env   : none. To use local tutorial assets, set fit_cfg.cow_dir to the directory containing
        cow.obj, cow.mtl and cow_texture.png. Otherwise the first run downloads them.
Needs : tinyexp[pytorch] and a matching PyTorch3D build (https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).
        CPU by default. Set fit_cfg.device=cuda for a CUDA-enabled build.
Out   : fitted.obj (geometry), fitted.ply (vertex colors), comparison.png and log.txt in <output_root>/<exp_name>/.
        The comparison shows a held-out view: target, initial sphere, shape fit, then shape and color fit.

Adapted from https://pytorch3d.org/tutorials/fit_textured_mesh. Known camera poses and a textured cow
produce the training images. Only those images supervise the vertex offsets and per-vertex colors.
"""

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch

from tinyexp import LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError


def mesh_fit_loss(
    mesh,
    renderer,
    cameras,
    target: torch.Tensor,
    *,
    fit_color: bool,
    edge_weight: float = 0.1,
    laplacian_weight: float = 0.1,
) -> torch.Tensor:
    """Average reprojection error over the selected views and regularize the single source mesh."""
    from pytorch3d.loss import mesh_edge_loss, mesh_laplacian_smoothing, mesh_normal_consistency

    prediction = renderer(mesh.extend(len(cameras)), cameras=cameras)
    error = (prediction - target).square()
    loss = error[..., 3].mean()
    if fit_color:
        loss = loss + error[..., :3].mean()
    loss = loss + edge_weight * mesh_edge_loss(mesh) + 0.01 * mesh_normal_consistency(mesh)
    return loss + laplacian_weight * mesh_laplacian_smoothing(mesh)


@dataclass(repr=False)
class Exp(TinyExp, LoggerCfgMixin):
    @dataclass
    class FitCfg:
        cow_dir: str = ""
        device: str = "cpu"
        image_size: int = 48
        num_views: int = 12
        sphere_level: int = 2
        shape_steps: int = 100
        color_steps: int = 150
        lr: float = 0.02
        seed: int = 42

        def build_renderer(self):
            from pytorch3d.renderer import (
                BlendParams,
                MeshRasterizer,
                MeshRenderer,
                RasterizationSettings,
                SoftPhongShader,
            )

            sigma = 1e-4
            settings = RasterizationSettings(
                image_size=self.image_size, blur_radius=math.log(1 / 1e-4 - 1) * sigma, faces_per_pixel=16, bin_size=0
            )
            return MeshRenderer(
                MeshRasterizer(raster_settings=settings),
                SoftPhongShader(device=self.device, blend_params=BlendParams(sigma=sigma)),
            )

        def build_target(self, run_dir: Path):
            from pytorch3d.io import load_objs_as_meshes

            directory = Path(self.cow_dir) if self.cow_dir else run_dir / "cow_mesh"
            if not self.cow_dir:
                directory.mkdir(parents=True, exist_ok=True)
                for name, digest in (
                    ("cow.obj", "62337f06b4aa4f2eaa95f854553a02039d853365a78b0a581c26ece5691a6d99"),
                    ("cow.mtl", "ce6398d52486f81f2c329b1683ad4fedce970471aa36e589e05c5177432db6cb"),
                    ("cow_texture.png", "cddabbae52a666173e7953e238b88340d285044dc20b36f8ed3f1a41db534fa5"),
                ):
                    path = directory / name
                    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                        url = f"https://dl.fbaipublicfiles.com/pytorch3d/data/cow_mesh/{name}"
                        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
            else:
                for name in ("cow.obj", "cow.mtl", "cow_texture.png"):
                    if not (directory / name).is_file():
                        raise FileNotFoundError(directory / name)
            mesh = load_objs_as_meshes([str(directory / "cow.obj")], device=self.device)
            verts = mesh.verts_packed()
            if mesh.isempty() or mesh.textures is None:
                msg = f"Expected a textured, nonempty target mesh in {directory}"
                raise ValueError(msg)
            center = verts.mean(0)
            scale = (verts - center).abs().max().item()
            if not (math.isfinite(scale) and scale > 0):
                msg = "Target vertex coordinates must be finite and span a nonzero distance"
                raise ValueError(msg)
            return mesh.offset_verts(-center.expand_as(verts)).scale_verts(1 / scale), center, scale

    fit_cfg: FitCfg = field(default_factory=FitCfg)

    def run(self) -> None:
        if self.mode != "train":
            raise UnknownExperimentModeError(self.mode, allowed=("train", "help"))

        from pytorch3d.io import IO, save_obj
        from pytorch3d.renderer import (
            FoVPerspectiveCameras,
            HardPhongShader,
            MeshRasterizer,
            MeshRenderer,
            RasterizationSettings,
            TexturesVertex,
            look_at_view_transform,
        )
        from pytorch3d.utils import ico_sphere
        from torchvision.utils import save_image

        cfg = self.fit_cfg
        if min(cfg.num_views, cfg.shape_steps, cfg.color_steps) < 1:
            msg = "num_views, shape_steps and color_steps must be positive"
            raise ValueError(msg)
        if cfg.image_size < 1 or cfg.sphere_level < 0 or not (math.isfinite(cfg.lr) and cfg.lr > 0):
            msg = "Expected positive image_size, nonnegative sphere_level and a finite positive lr"
            raise ValueError(msg)
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        self.print_cfg(logger)
        device = torch.device(cfg.device)
        generator = torch.Generator().manual_seed(cfg.seed)
        target_mesh, center, scale = cfg.build_target(run_dir)

        # Reserve the last camera, halfway between two training azimuths, for comparison.
        azimuth = torch.arange(cfg.num_views, device=device) * (360.0 / cfg.num_views)
        held_out_angle = (cfg.num_views // 4 + 0.5) * (360.0 / cfg.num_views)
        azimuth = torch.cat([azimuth, azimuth.new_tensor([held_out_angle])])
        elevation = 15 + 25 * torch.sin(azimuth.deg2rad())
        rotation, translation = look_at_view_transform(2.7, elevation, azimuth, device=device)
        cameras = FoVPerspectiveCameras(device=device, R=rotation, T=translation)
        renderer = cfg.build_renderer()
        with torch.no_grad():
            # Hard coverage gives a binary foreground mask even for subpixel triangles on the dense target.
            reference_renderer = MeshRenderer(
                MeshRasterizer(
                    raster_settings=RasterizationSettings(image_size=cfg.image_size, faces_per_pixel=1, bin_size=0)
                ),
                HardPhongShader(device=device),
            )
            targets = torch.cat([reference_renderer(target_mesh, cameras=cameras[i]) for i in range(len(cameras))])

        sphere = ico_sphere(cfg.sphere_level, device)
        offsets = torch.nn.Parameter(torch.zeros_like(sphere.verts_packed()))
        colors = torch.nn.Parameter(torch.full_like(offsets, 0.5))
        optimizer = torch.optim.Adam([offsets, colors], lr=cfg.lr)

        def fitted_mesh():
            mesh = sphere.offset_verts(offsets)
            mesh.textures = TexturesVertex(verts_features=[colors])
            return mesh

        @torch.no_grad()
        def held_out_view(stage: str):
            predicted = renderer(fitted_mesh(), cameras=cameras[cfg.num_views])[0]
            mse = (predicted - targets[-1]).square()
            logger.info(f"{stage}: held-out silhouette MSE={mse[..., 3].mean():.6f}, RGB MSE={mse[..., :3].mean():.6f}")
            return predicted[..., :3]

        previews = [targets[-1, ..., :3], held_out_view("initial")]
        for stage, steps in (("shape", cfg.shape_steps), ("color", cfg.color_steps)):
            for _ in range(steps):
                views = torch.randperm(cfg.num_views, generator=generator)[:2].tolist()
                mesh = fitted_mesh()
                loss = mesh_fit_loss(mesh, renderer, cameras[views], targets[views], fit_color=stage == "color")
                if not torch.isfinite(loss):
                    msg = f"Non-finite mesh fitting loss during the {stage} stage"
                    raise FloatingPointError(msg)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    colors.clamp_(0, 1)
            previews.append(held_out_view(stage))

        with torch.no_grad():
            save_image(torch.stack(previews).permute(0, 3, 1, 2), run_dir / "comparison.png", nrow=4)
            mesh = fitted_mesh().scale_verts(scale)
            mesh = mesh.offset_verts(center.expand_as(mesh.verts_packed()))
            save_obj(run_dir / "fitted.obj", mesh.verts_packed(), mesh.faces_packed())
            IO().save_mesh(mesh, run_dir / "fitted.ply")


if __name__ == "__main__":
    store_and_run_exp(Exp)
