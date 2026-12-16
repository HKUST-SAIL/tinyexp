"""Train a class-conditional DDPM from scratch on 32x32 RGB images.

Modes : train | sample | help
Run   :
    python -m tinyexp.examples.image_generation.ddpm_exp mode=help
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.ddpm_exp output_root=/tmp/tinyexp-ddpm-smoke dataloader_cfg.demo_data=true model_cfg.base_channels=8 diffusion_cfg.noise_steps=8 train_cfg.epochs=1
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.ddpm_exp output_root=/tmp/tinyexp-ddpm-smoke dataloader_cfg.demo_data=true model_cfg.base_channels=8 diffusion_cfg.noise_steps=8 train_cfg.epochs=2 resume_from=/tmp/tinyexp-ddpm-smoke/ddpm_exp/last.ckpt
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.ddpm_exp mode=sample output_root=/tmp/tinyexp-ddpm-smoke 'sample_cfg.classes=[circle,triangle]'
    python -m tinyexp.examples.image_generation.ddpm_exp device=cuda output_root=/tmp/tinyexp-ddpm-cifar10
    python -m tinyexp.examples.image_generation.ddpm_exp mode=sample device=cuda output_root=/tmp/tinyexp-ddpm-cifar10 'sample_cfg.classes=[frog]' sample_cfg.filename=frog-cfg.png
    python -m tinyexp.examples.image_generation.ddpm_exp mode=sample device=cuda output_root=/tmp/tinyexp-ddpm-cifar10 'sample_cfg.classes=[frog]' sample_cfg.cfg_scale=1 sample_cfg.filename=frog-conditional.png
    python -m tinyexp.examples.image_generation.ddpm_exp mode=sample device=cuda output_root=/tmp/tinyexp-ddpm-cifar10 'sample_cfg.classes=[ship]' sample_cfg.filename=ship-cfg.png
Env   : Single process with launcher=mp. CIFAR-10 downloads to dataloader_cfg.data_root on first use.
        demo_data uses five bundled geometry images. The CPU commands check the workflow in two updates.
        train_cfg.epochs is the total number of epochs, including those restored via resume_from.
        Resume at a saved epoch using the same data, model and diffusion settings. The optimizer retains its LR.
        Sample reads the saved EMA weights, class names and schedule from resume_from (default: this run's last.ckpt).
        Each row is a class. An empty sample_cfg.classes selects all classes in dataset order.
        CFG scale 0 is unconditional, 1 is ordinary class conditioning, and >1 applies guidance.
        For matched noise across runs, keep sample_cfg.seed and the number of sampled images the same.
Needs : tinyexp[pytorch]. CPU for the smoke run or one CUDA GPU for the CIFAR-10 recipe.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,samples.png}. Set sample_cfg.filename to keep multiple grids.

Algorithm reference: dome272/Diffusion-Models-pytorch, ddpm_conditional.py at
https://github.com/dome272/Diffusion-Models-pytorch/blob/3ed73b91c9542d5e85ef40a4594849553f64bca5/ddpm_conditional.py
(Apache-2.0). This example implements its own smaller U-Net and TinyExp training loop.
"""

import copy
import math
import os
from dataclasses import asdict, dataclass, field
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from typing import Callable, ClassVar

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.utils.model_utils import update_ema

IMAGE_SIZE = 32


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, embedding_dim: int) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.GroupNorm(8, in_channels), nn.SiLU(), nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        )
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(embedding_dim, out_channels))
        self.output = nn.Sequential(
            nn.GroupNorm(8, out_channels), nn.SiLU(), nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.input(x) + self.condition(embedding)[:, :, None, None]
        return self.skip(x) + self.output(hidden)


class UNet(nn.Module):
    def __init__(self, num_classes: int, width: int) -> None:
        super().__init__()
        self.null_class = num_classes
        embedding_dim = 4 * width
        frequencies = torch.exp(-math.log(10_000) * torch.arange(width // 2) / (width // 2))
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.time_embedding = nn.Sequential(
            nn.Linear(width, embedding_dim), nn.SiLU(), nn.Linear(embedding_dim, embedding_dim)
        )
        self.class_embedding = nn.Embedding(num_classes + 1, embedding_dim)

        self.input = nn.Conv2d(3, width, 3, 1, 1)
        self.enc1 = ResBlock(width, width, embedding_dim)
        self.down1 = nn.Conv2d(width, 2 * width, 4, 2, 1)
        self.enc2 = ResBlock(2 * width, 2 * width, embedding_dim)
        self.down2 = nn.Conv2d(2 * width, 4 * width, 4, 2, 1)
        self.middle = ResBlock(4 * width, 4 * width, embedding_dim)
        self.up2 = nn.ConvTranspose2d(4 * width, 2 * width, 4, 2, 1)
        self.dec2 = ResBlock(4 * width, 2 * width, embedding_dim)
        self.up1 = nn.ConvTranspose2d(2 * width, width, 4, 2, 1)
        self.dec1 = ResBlock(2 * width, width, embedding_dim)
        self.output = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 3, 3, 1, 1))

    def forward(self, images: torch.Tensor, timesteps: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        angles = timesteps[:, None] * self.frequencies
        time_embedding = self.time_embedding(torch.cat((angles.sin(), angles.cos()), dim=1))
        embedding = time_embedding + self.class_embedding(labels)

        skip1 = self.enc1(self.input(images), embedding)
        skip2 = self.enc2(self.down1(skip1), embedding)
        hidden = self.middle(self.down2(skip2), embedding)
        hidden = self.dec2(torch.cat((self.up2(hidden), skip2), dim=1), embedding)
        hidden = self.dec1(torch.cat((self.up1(hidden), skip1), dim=1), embedding)
        return self.output(hidden)


def guided_prediction(
    model: UNet, images: torch.Tensor, times: torch.Tensor, labels: torch.Tensor, cfg_scale: float
) -> torch.Tensor:
    if cfg_scale == 0:
        return model(images, times, torch.full_like(labels, model.null_class))
    prediction = model(images, times, labels)
    if cfg_scale == 1:
        return prediction
    unconditional = model(images, times, torch.full_like(labels, model.null_class))
    return torch.lerp(unconditional, prediction, cfg_scale)


class Diffusion:
    def __init__(self, noise_steps: int, beta_start: float, beta_end: float, device: torch.device) -> None:
        self.beta = torch.linspace(beta_start, beta_end, noise_steps, device=device)
        self.alpha = 1 - self.beta
        self.alpha_bar = self.alpha.cumprod(dim=0)

    def add_noise(self, images: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        alpha_bar = self.alpha_bar[timesteps, None, None, None]
        return alpha_bar.sqrt() * images + (1 - alpha_bar).sqrt() * noise

    def training_batch(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        times = torch.randint(len(self.beta), (len(images),), device=images.device)
        noise = torch.randn_like(images)
        return self.add_noise(images, times, noise), times, noise

    @torch.no_grad()
    def sample(self, model: UNet, labels: torch.Tensor, cfg_scale: float, generator: torch.Generator) -> torch.Tensor:
        device = labels.device
        images = torch.randn((len(labels), 3, IMAGE_SIZE, IMAGE_SIZE), device=device, generator=generator)
        for step in reversed(range(len(self.beta))):
            timesteps = torch.full_like(labels, step)
            predicted_noise = guided_prediction(model, images, timesteps, labels, cfg_scale)

            # DDPM reverse mean in epsilon parameterization, with fixed variance beta_t.
            alpha = self.alpha[step]
            beta = self.beta[step]
            sigma = (1 - self.alpha_bar[step]).sqrt()
            images = (1 / alpha.sqrt()) * (images - (1 - alpha) / sigma * predicted_noise)
            if step > 0:
                noise = torch.randn(images.shape, device=device, generator=generator)
                images = images + beta.sqrt() * noise

        return images.clamp(-1, 1).add(1).mul(0.5)


@dataclass(repr=False)
class ImageGenerationExp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    """Shared single-device training, checkpointing and EMA image output."""

    method: ClassVar[str]
    device: str = "cpu"

    @dataclass
    class DataloaderCfg:
        data_root: str = "./data/"
        demo_data: bool = False
        batch_size: int = 128
        num_workers: int = 2

        def build_train_dataloader(self, device: torch.device) -> DataLoader:
            normalize = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
            if self.demo_data:
                root = files("tinyexp.examples") / "assets" / "imagenet_smoke" / "train"
                dataset = datasets.ImageFolder(root, transform=transforms.Compose(normalize))
            else:
                transform = transforms.Compose([transforms.RandomHorizontalFlip(), *normalize])
                dataset = datasets.CIFAR10(self.data_root, train=True, download=True, transform=transform)
            return DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=device.type == "cuda",
            )

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class ModelCfg:
        base_channels: int = 64

        def build_model(self, num_classes: int, device: torch.device) -> UNet:
            if self.base_channels < 8 or self.base_channels % 8:
                raise ValueError("model_cfg.base_channels must be a positive multiple of 8")  # noqa: TRY003
            return UNet(num_classes, self.base_channels).to(device)

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class TrainCfg:
        epochs: int = 200
        lr: float = 3e-4
        class_dropout: float = 0.1
        ema_decay: float = 0.995
        save_every: int = 5
        seed: int = 42
        grad_clip: float = 0.0

        def build_optimizer(self, model: UNet) -> torch.optim.Optimizer:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

        def validate(self) -> None:
            if not math.isfinite(self.grad_clip) or self.grad_clip < 0:
                raise ValueError("grad_clip must be finite and nonnegative")  # noqa: TRY003
            if min(self.epochs, self.save_every) < 1:
                raise ValueError("train_cfg.epochs and train_cfg.save_every must be positive")  # noqa: TRY003
            if not 0 <= self.class_dropout <= 1 or not 0 <= self.ema_decay < 1:
                raise ValueError("class_dropout must be in [0, 1] and ema_decay in [0, 1)")  # noqa: TRY003

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    @dataclass
    class SampleCfg:
        classes: list[str] = field(default_factory=list)
        samples_per_class: int = 4
        cfg_scale: float = 3.0
        seed: int = 42
        filename: str = "samples.png"

    sample_cfg: SampleCfg = field(default_factory=SampleCfg)

    def run(self) -> None:
        if self.mode not in {"train", "sample"}:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "sample", "help"))
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("Image generation uses one process with launcher=mp")  # noqa: TRY003
        device = torch.device(self.device)
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        self.print_cfg(logger)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if self.mode == "train":
            self.train(device, run_dir, logger)
        elif self.mode == "sample":
            self.sample(device, run_dir, logger)
        if device.type == "cuda":
            logger.info(f"Peak CUDA memory allocated: {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB")

    def _load_image_checkpoint(self, path: str) -> dict:
        checkpoint = self.checkpoint_cfg.load_checkpoint(path, map_location="cpu")
        if self.method not in (checkpoint.get("extra_state") or {}):
            raise ValueError(f"Checkpoint at {path} does not contain {self.method} training state")  # noqa: TRY003
        return checkpoint

    def train_model(
        self,
        device: torch.device,
        run_dir: Path,
        logger,
        training_batch: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        **method_cfg,
    ) -> None:
        def prediction_loss(model, images, labels):
            inputs, timesteps, targets = training_batch(images)
            drop = torch.rand(labels.shape, device=device) < self.train_cfg.class_dropout
            labels = labels.masked_fill(drop, model.null_class)
            return F.mse_loss(model(inputs, timesteps, labels), targets)

        self.train_with_loss(device, run_dir, logger, prediction_loss, "MSE", **method_cfg)

    def train_with_loss(
        self,
        device: torch.device,
        run_dir: Path,
        logger,
        batch_loss: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor],
        metric: str,
        **method_cfg,
    ) -> None:
        cfg = self.train_cfg
        cfg.validate()
        torch.manual_seed(cfg.seed)
        loader = self.dataloader_cfg.build_train_dataloader(device)
        recipe = {
            "dataset": "imagenet_smoke" if self.dataloader_cfg.demo_data else "cifar10",
            "class_names": loader.dataset.classes,
            "model_cfg": asdict(self.model_cfg),
            **method_cfg,
        }
        model = self.model_cfg.build_model(len(recipe["class_names"]), device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer = cfg.build_optimizer(model)
        start_epoch, global_step = 0, 0
        if self.resume_from:
            checkpoint = self._load_image_checkpoint(self.resume_from)
            extra = checkpoint["extra_state"]
            if extra[self.method] != recipe:
                message = "Resume requires the checkpoint's dataset, model and training method configuration"
                raise ValueError(message)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            ema.load_state_dict(extra["ema_state_dict"])
            self.checkpoint_cfg.restore_rng_state(extra["rng_state"])
            start_epoch, global_step = checkpoint["epoch"] + 1, checkpoint["global_step"]
            logger.info(f"Resumed at epoch {start_epoch}, step {global_step}")

        started = perf_counter()
        for epoch in range(start_epoch, cfg.epochs):
            epoch_loss = torch.zeros((), device=device)
            for images, labels in loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                loss = batch_loss(model, images, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.grad_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                update_ema(ema, model, cfg.ema_decay)
                global_step += 1
                epoch_loss += loss.detach() * len(images)

            logger.info(
                f"Epoch {epoch + 1}/{cfg.epochs}, step {global_step}, {metric} {epoch_loss.item() / len(loader.dataset):.5f}"
            )
            if (epoch + 1) % cfg.save_every == 0 or epoch + 1 == cfg.epochs:
                self.checkpoint_cfg.save_checkpoint(
                    run_dir=str(run_dir),
                    name=self.checkpoint_cfg.last_ckpt_name,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    exp_name=self.exp_name,
                    exp_class=self.exp_class,
                    extra_state={
                        self.method: recipe,
                        "ema_state_dict": ema.state_dict(),
                        "rng_state": self.checkpoint_cfg.capture_rng_state(),
                    },
                )
        logger.info(f"Training finished at step {global_step} in {perf_counter() - started:.2f}s")

    def sample_state(self, run_dir: Path):
        path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
        extra = self._load_image_checkpoint(path)["extra_state"]
        return extra[self.method], extra["ema_state_dict"], f"EMA from {path}"

    def sample(self, device: torch.device, run_dir: Path, logger) -> None:
        cfg = self.sample_cfg
        if cfg.samples_per_class < 1 or not math.isfinite(cfg.cfg_scale) or cfg.cfg_scale < 0:
            raise ValueError("samples_per_class must be positive and cfg_scale finite and non-negative")  # noqa: TRY003
        filename = Path(cfg.filename)
        if filename.name != cfg.filename or filename.suffix.lower() != ".png":
            raise ValueError("sample_cfg.filename must be a PNG filename within the run directory")  # noqa: TRY003

        recipe, weights, source = self.sample_state(run_dir)
        class_names = recipe["class_names"]
        classes = cfg.classes or class_names
        unknown_classes = set(classes) - set(class_names)
        if unknown_classes:
            message = f"Unknown classes {sorted(unknown_classes)}. Available classes: {class_names}"
            raise ValueError(message)

        model = self.ModelCfg(**recipe["model_cfg"]).build_model(len(class_names), device).eval()
        model.load_state_dict(weights)
        labels = torch.tensor([class_names.index(name) for name in classes], device=device)
        labels = labels.repeat_interleave(cfg.samples_per_class)
        generator = torch.Generator(device=device).manual_seed(cfg.seed)
        logger.info(f"Sampling {source} at CFG scale {cfg.cfg_scale}")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forwards = 0

        def count_forward(_model, _args, _output):
            nonlocal forwards
            forwards += 1

        started = perf_counter()
        with model.register_forward_hook(count_forward):
            images = self.sample_images(model, labels, generator, recipe, logger).cpu()
        elapsed = perf_counter() - started
        save_image(images, run_dir / filename, nrow=cfg.samples_per_class)
        logger.info(
            f"Sampled {len(images)} images for {list(classes)} in {elapsed:.2f}s ({forwards} model forwards). Wrote {run_dir / filename}"
        )


@dataclass(repr=False)
class Exp(ImageGenerationExp):
    method = "ddpm"

    @dataclass
    class DiffusionCfg:
        noise_steps: int = 1000
        beta_start: float = 1e-4
        beta_end: float = 0.02

        def build_diffusion(self, device: torch.device) -> Diffusion:
            if self.noise_steps < 2 or not 0 < self.beta_start <= self.beta_end < 1:
                raise ValueError("DDPM requires noise_steps >= 2 and 0 < beta_start <= beta_end < 1")  # noqa: TRY003
            return Diffusion(self.noise_steps, self.beta_start, self.beta_end, device)

    diffusion_cfg: DiffusionCfg = field(default_factory=DiffusionCfg)

    def train(self, device: torch.device, run_dir: Path, logger) -> None:
        diffusion = self.diffusion_cfg.build_diffusion(device)
        self.train_model(device, run_dir, logger, diffusion.training_batch, diffusion_cfg=asdict(self.diffusion_cfg))

    def sample_images(self, model, labels, generator, recipe, logger) -> torch.Tensor:
        diffusion = self.DiffusionCfg(**recipe["diffusion_cfg"]).build_diffusion(labels.device)
        logger.info(f"Sampling with {len(diffusion.beta)} denoising steps")
        return diffusion.sample(model, labels, self.sample_cfg.cfg_scale, generator)


if __name__ == "__main__":
    store_and_run_exp(Exp)
