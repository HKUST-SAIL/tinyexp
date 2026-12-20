"""Learn a 3D Gaussian scene from posed RGB images and render unseen views on CPU or one GPU.

Modes : train | render | help
Run   :
    python -m tinyexp.examples.vision_3d.gaussian_splat_exp mode=help
    OMP_NUM_THREADS=1 python -m tinyexp.examples.vision_3d.gaussian_splat_exp
    OMP_NUM_THREADS=1 python -m tinyexp.examples.vision_3d.gaussian_splat_exp mode=render
    python -m tinyexp.examples.vision_3d.gaussian_splat_exp device=cuda exp_name=duck256_detail scene_cfg.data_root=output/duck256 scene_cfg.image_size=256 train_cfg.num_gaussians=1536 train_cfg.steps=12000 train_cfg.pixels_per_step=1024
Env   : none. The bundled duck has 24 training photos and 4 held-out photos. To use a local
        NeRF Synthetic scene, set scene_cfg.data_root to its train/test transforms directory.
        For the GPU command, first generate output/duck256 with scripts/render_gaussian_duck.py.
Needs : tinyexp[pytorch]; CPU by default, or one CUDA GPU. No pretrained weights, COLMAP, gsplat or custom extension.
Out   : last.ckpt, scene.ply (degree-zero 3DGS), comparison.png and log.txt. Render mode writes
        render.png from the checkpoint alone; render_cfg.camera_path can supply new camera poses.

The Gaussian count is fixed and colors are view-independent. Projection and front-to-back compositing
are cross-checked against nerfstudio-project/gsplat. See docs/experiments/3d-vision/gaussian_splat.md
for reference versions.
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.utils import optional_imports

with optional_imports("pytorch", "torch", "PIL"):
    import torch
    from PIL import Image
    from torch import Tensor, nn
    from torch.nn import functional as F


def read_cameras(path: Path) -> tuple[float, Tensor, list[dict]]:
    """Read centered pinhole cameras in NeRF Synthetic's OpenGL camera-to-world convention."""
    metadata = json.loads(path.read_text())
    angle, frames = float(metadata["camera_angle_x"]), metadata["frames"]
    if not 0 < angle < math.pi or not frames:
        raise ValueError(f"Expected a horizontal FOV in (0, pi) and at least one frame in {path}")  # noqa: TRY003
    poses = torch.tensor([frame["transform_matrix"] for frame in frames], dtype=torch.float32)
    if poses.shape != (len(frames), 4, 4) or not poses.isfinite().all():
        raise ValueError(f"Expected finite 4x4 camera-to-world matrices in {path}")  # noqa: TRY003
    # Flip the OpenGL up/back axes to image down/forward, then invert the rigid transform.
    rotation = poses[:, :3, :3].transpose(1, 2) * torch.tensor([1, -1, -1]).view(1, 3, 1)
    if not (
        torch.allclose(rotation @ rotation.mT, torch.eye(3).expand_as(rotation), atol=1e-4)
        and (rotation.det() > 0).all()
        and torch.allclose(poses[:, 3], torch.tensor([0.0, 0.0, 0.0, 1.0]).expand_as(poses[:, 3]), atol=1e-5)
    ):
        raise ValueError(f"Expected rigid camera poses in {path}")  # noqa: TRY003
    views = torch.cat([rotation, -rotation @ poses[:, :3, 3:]], dim=2)
    return angle, views, frames


class GaussianScene(nn.Module):
    def __init__(self, count: int):
        super().__init__()
        self.means = nn.Parameter(torch.rand(count, 3) * 1.2 - 0.6)
        self.quats = nn.Parameter(torch.randn(count, 4))  # w, x, y, z
        self.log_scales = nn.Parameter(torch.full((count, 3), math.log(0.12)))
        self.opacity = nn.Parameter(torch.full((count,), -0.5))
        self.color = nn.Parameter(torch.randn(count, 3) * 0.2)

    def project(self, view: Tensor, width: int, height: int, focal: float) -> tuple[Tensor, Tensor, Tensor]:
        rotation = view[:, :3]
        centers = self.means @ rotation.T + view[:, 3]
        # Discard before perspective division, including Gaussians exactly on the camera plane.
        visible = (centers[:, 2] > 0.01).nonzero().flatten()
        ids = visible[centers[visible, 2].argsort()]
        x, y, z = centers[ids].unbind(-1)
        uv = torch.stack((focal * x / z + width / 2, focal * y / z + height / 2), dim=-1)

        w, i, j, k = F.normalize(self.quats[ids], dim=-1).unbind(-1)
        orientation = torch.stack(
            (
                1 - 2 * (j * j + k * k),
                2 * (i * j - w * k),
                2 * (i * k + w * j),
                2 * (i * j + w * k),
                1 - 2 * (i * i + k * k),
                2 * (j * k - w * i),
                2 * (i * k - w * j),
                2 * (j * k + w * i),
                1 - 2 * (i * i + j * j),
            ),
            dim=-1,
        ).reshape(-1, 3, 3)
        axes = orientation * self.log_scales[ids].exp()[:, None, :]
        # J (d pixel / d camera position) maps ellipsoid axes to their screen-space ellipse.
        slope_x = (x / z).clamp(-0.65 * width / focal, 0.65 * width / focal)
        slope_y = (y / z).clamp(-0.65 * height / focal, 0.65 * height / focal)
        one, zero = torch.ones_like(z), torch.zeros_like(z)
        jacobian = torch.stack((one, zero, -slope_x, zero, one, -slope_y), -1).reshape(-1, 2, 3)
        projected = ((focal / z)[:, None, None] * jacobian) @ rotation @ axes
        covariance = projected @ projected.mT + 0.3 * torch.eye(2, device=view.device, dtype=view.dtype)
        xx, xy, yy = covariance[:, 0, 0], covariance[:, 0, 1], covariance[:, 1, 1]
        conics = torch.stack((yy, -xy, xx), dim=-1) / (xx * yy - xy.square()).clamp_min(1e-10)[:, None]
        radius = (3.33 * covariance.diagonal(dim1=-2, dim2=-1).sqrt()).ceil()
        inside = ((uv + radius > 0) & (uv - radius < uv.new_tensor([width, height]))).all(dim=-1)
        return ids[inside], uv[inside], conics[inside]

    def forward(self, view: Tensor, width: int, height: int, focal: float, pixels: Tensor) -> Tensor:
        ids, uv, conics = self.project(view, width, height, focal)
        dx, dy = (pixels[:, None, :] - uv).unbind(-1)
        xx, xy, yy = conics.unbind(-1)
        power = -0.5 * (xx * dx.square() + yy * dy.square()) - xy * dx * dy
        alpha = (power.exp() * self.opacity[ids].sigmoid()).clamp_max(0.999)
        alpha = torch.where(alpha >= 1 / 255, alpha, 0.0)
        # gsplat stops just before a splat would reduce remaining transmittance below 1e-4.
        remaining = (1 - alpha).cumprod(dim=1)
        weights = alpha * F.pad(remaining, (1, 0), value=1)[:, :-1] * (remaining > 1e-4)
        return weights @ self.color[ids].sigmoid() + (1 - weights.sum(dim=1, keepdim=True))  # white background

    @torch.no_grad()
    def export_ply(self, path: Path) -> None:
        dc = (self.color.sigmoid() - 0.5) / 0.28209479177387814  # gsplat's SH degree-zero basis
        rows = torch.cat(
            (self.means, dc, self.opacity[:, None], self.log_scales, F.normalize(self.quats, dim=-1)), dim=1
        )
        fields = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
        header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n"
        header += "".join(f"property float {name}\n" for name in fields.split()) + "end_header\n"
        path.write_bytes(header.encode("ascii") + rows.cpu().numpy().astype("<f4").tobytes())


def pixel_centers(width: int, height: int, device: torch.device) -> Tensor:
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(-1, 2).float() + 0.5


@torch.no_grad()
def render_views(model: GaussianScene, cameras: dict) -> Tensor:
    width, height = cameras["size"]
    pixels = pixel_centers(width, height, model.means.device)
    result = []
    for view in cameras["views"].to(pixels.device):
        tiles = [model(view, width, height, cameras["focal"], tile) for tile in pixels.split(1024)]
        result.append(torch.cat(tiles).reshape(height, width, 3).cpu())
    return torch.stack(result)


def save_grid(path: Path, images: Tensor, columns: int) -> None:
    with optional_imports("pytorch", "torchvision"):
        from torchvision.utils import save_image

    save_image(images.permute(0, 3, 1, 2), path, nrow=columns, padding=0)


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    device: str = "cpu"

    @dataclass
    class SceneCfg:
        data_root: str = ""
        image_size: int = 48  # maximum dimension; retain native aspect ratio

        def load_split(self, split: str) -> tuple[Tensor, dict, list[Path]]:
            root = Path(self.data_root) if self.data_root else files("tinyexp.examples") / "assets" / "gaussian_duck"
            angle, views, frames = read_cameras(root / f"transforms_{split}.json")
            images, paths = [], []
            for frame in frames:
                path = root / frame["file_path"]
                if not path.suffix:
                    path = path.with_suffix(".png")
                with Image.open(path) as source:
                    rgba = source.convert("RGBA")
                    image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
                    image.thumbnail((self.image_size, self.image_size), Image.Resampling.LANCZOS)
                    images.append(torch.from_numpy(np.array(image)))
                paths.append(path.resolve())
            if any(img.shape != images[0].shape for img in images):
                raise ValueError(f"Expected equal image dimensions in the {split} split")  # noqa: TRY003
            height, width = images[0].shape[:2]
            return (
                torch.stack(images),
                {"size": (width, height), "focal": width / (2 * math.tan(angle / 2)), "views": views},
                paths,
            )

    @dataclass
    class TrainCfg:
        num_gaussians: int = 96
        steps: int = 720
        pixels_per_step: int = 512
        seed: int = 42

        def build_optimizer(self, model: GaussianScene) -> torch.optim.Adam:
            return torch.optim.Adam(
                [
                    {"params": [model.means], "lr": 0.009},
                    {"params": [model.quats, model.log_scales], "lr": 0.018},
                    {"params": [model.color, model.opacity], "lr": 0.06},
                ]
            )

    @dataclass
    class RenderCfg:
        camera_path: str = ""  # optional NeRF camera JSON, no photos required

    scene_cfg: SceneCfg = field(default_factory=SceneCfg)
    train_cfg: TrainCfg = field(default_factory=TrainCfg)
    render_cfg: RenderCfg = field(default_factory=RenderCfg)

    def run(self) -> None:
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("Gaussian splatting uses one process with launcher=mp")  # noqa: TRY003
        if torch.device(self.device).type == "cpu" and "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(1)  # Large thread pools are much slower on these small matrices.
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        self.print_cfg(logger)
        if self.mode == "train":
            self.train(run_dir, logger)
        elif self.mode == "render":
            checkpoint = self.checkpoint_cfg.load_checkpoint(
                self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name), map_location="cpu"
            )
            cameras = checkpoint["extra_state"]["render_cameras"]
            if self.render_cfg.camera_path:
                angle, cameras["views"], _ = read_cameras(Path(self.render_cfg.camera_path))
                cameras["focal"] = cameras["size"][0] / (2 * math.tan(angle / 2))
            weights = checkpoint["model_state_dict"]
            model = GaussianScene(len(weights["means"])).to(self.device)
            model.load_state_dict(weights)
            save_grid(run_dir / "render.png", render_views(model, cameras), min(8, len(cameras["views"])))
        else:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "render", "help"))

    def train(self, run_dir: Path, logger) -> None:
        cfg = self.train_cfg
        if min(cfg.num_gaussians, cfg.steps, cfg.pixels_per_step, self.scene_cfg.image_size) < 1:
            raise ValueError("Gaussian count, steps, pixel batch and image size must be positive")  # noqa: TRY003
        train, cameras, train_paths = self.scene_cfg.load_split("train")
        test, test_cameras, test_paths = self.scene_cfg.load_split("test")
        if set(train_paths).intersection(test_paths):
            raise ValueError("Training and held-out image paths overlap")  # noqa: TRY003
        width, height = cameras["size"]
        digest = hashlib.sha256(train.numpy().tobytes())
        digest.update(cameras["views"].numpy().tobytes())
        recipe = (digest.hexdigest(), width, height, cameras["focal"], cfg.num_gaussians, cfg.pixels_per_step)
        torch.manual_seed(cfg.seed)
        model = GaussianScene(cfg.num_gaussians).to(self.device)
        optimizer = cfg.build_optimizer(model)
        generator = torch.Generator().manual_seed(cfg.seed)
        completed = 0
        if self.resume_from:
            checkpoint = self.checkpoint_cfg.load_checkpoint(self.resume_from, map_location="cpu")
            extra = checkpoint["extra_state"]
            completed = checkpoint["global_step"]
            if extra["recipe"] != recipe or completed > cfg.steps:
                msg = "Resume requires the same training data and recipe, and at least the saved steps"
                raise ValueError(msg)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            generator.set_state(extra["sampler"])

        pixels = pixel_centers(width, height, model.means.device)
        views = cameras["views"].to(self.device)
        targets = train.reshape(len(train), -1, 3).to(self.device).float() / 255
        for step in range(completed, cfg.steps):
            index = torch.randint(len(train), (), generator=generator).item()
            batch = torch.randint(len(pixels), (cfg.pixels_per_step,), generator=generator).to(self.device)
            prediction = model(views[index], width, height, cameras["focal"], pixels[batch])
            loss = F.l1_loss(prediction, targets[index, batch])
            if not loss.isfinite():
                raise FloatingPointError(f"Nonfinite Gaussian loss at step {step + 1}")  # noqa: TRY003
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step + 1 in (440, 620):
                for group in optimizer.param_groups:
                    group["lr"] *= 0.45
        self.checkpoint_cfg.save_checkpoint(
            run_dir=str(run_dir),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=model,
            optimizer=optimizer,
            global_step=cfg.steps,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
            extra_state={"recipe": recipe, "sampler": generator.get_state(), "render_cameras": test_cameras},
        )
        model.export_ply(run_dir / "scene.ply")
        fitted = render_views(model, test_cameras)
        test = test.float() / 255
        # Camera centers are -R^T t; nearest-photo is a baseline that does not learn geometry.
        train_centers = -(cameras["views"][:, :, :3].mT @ cameras["views"][:, :, 3:]).squeeze(-1)
        test_centers = -(test_cameras["views"][:, :, :3].mT @ test_cameras["views"][:, :, 3:]).squeeze(-1)
        nearest = train[torch.cdist(test_centers, train_centers).argmin(dim=1)].float() / 255
        nearest = F.interpolate(
            nearest.permute(0, 3, 1, 2), size=test.shape[1:3], mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1)
        for name, images in (("nearest photo", nearest), ("fitted", fitted)):
            psnr = -10 * (images - test).square().mean().log10().item()
            logger.info(f"{name}: held-out RGB PSNR={psnr:.3f} dB ({len(test)} views)")
        n = min(8, len(test))
        save_grid(run_dir / "comparison.png", torch.cat([test[:n], nearest[:n], fitted[:n]]), n)


if __name__ == "__main__":
    store_and_run_exp(Exp)
