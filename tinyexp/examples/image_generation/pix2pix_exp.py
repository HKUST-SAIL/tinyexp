"""Translate RGB facade labels to photos with the pix2pix U-Net and 70x70 PatchGAN.

Modes : train | edit | help
Run   :
    python -m tinyexp.examples.image_generation.pix2pix_exp mode=help
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.pix2pix_exp output_root=/tmp/tinyexp-pix2pix
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.pix2pix_exp output_root=/tmp/tinyexp-pix2pix train_cfg.epochs=2 resume_from=/tmp/tinyexp-pix2pix/pix2pix_exp/last.ckpt
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.pix2pix_exp mode=edit output_root=/tmp/tinyexp-pix2pix
    python -m tinyexp.examples.image_generation.pix2pix_exp device=cuda dataloader_cfg.data_root=/path/to/facades model_cfg.base_channels=64 train_cfg.epochs=200
    python -m tinyexp.examples.image_generation.pix2pix_exp mode=edit dataloader_cfg.data_root=/path/to/facades edit_cfg.generator_path=/path/to/facades_label2photo.pth
    python -m tinyexp.examples.image_generation.pix2pix_exp mode=edit edit_cfg.label_path=/path/to/label.png edit_cfg.generator_path=/path/to/facades_label2photo.pth
Env   : Single process, launcher=mp. By default train on four synthetic paired facades offline, width 8.
        For the full recipe extract the Facades archive and point data_root at the directory containing train/ and
        test/. Each file has the photo on the left and its RGB label on the right (B to A). Epochs include resumed
        epochs. Use the same data and training recipe to resume; extending the run before LR decay is supported.
        Edit uses the first sorted test pair (or a standalone label_path). Weights default to this run's last.ckpt;
        resume_from selects another TinyExp checkpoint, generator_path selects a raw upstream generator instead.
Needs : tinyexp[pytorch]. CPU for smoke and pretrained editing, one CUDA GPU recommended for full Facades training.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,edited.png,comparison.png}. Comparison: label | output | photo
        (last column omitted for standalone labels).

Reference: junyanz/pytorch-CycleGAN-and-pix2pix at 2a7afba, BSD license (assets/pix2pix/LICENSE).
"""

import math
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError


class UnetBlock(nn.Module):
    """One down/up pair. Keep the upstream module names so official weights load strictly."""

    def __init__(
        self,
        outer: int,
        inner: int,
        child: Optional[nn.Module] = None,
        *,
        outermost: bool = False,
        dropout: bool = False,
    ):
        super().__init__()
        self.outermost = outermost
        down = nn.Conv2d(outer, inner, 4, 2, 1, bias=False)
        relu = nn.ReLU(inplace=True)
        if outermost:
            layers = [down, child, relu, nn.ConvTranspose2d(2 * inner, outer, 4, 2, 1), nn.Tanh()]
        elif child is None:
            layers = [
                nn.LeakyReLU(0.2, inplace=True),
                down,
                relu,
                nn.ConvTranspose2d(inner, outer, 4, 2, 1, bias=False),
                nn.BatchNorm2d(outer),
            ]
        else:
            layers = [
                nn.LeakyReLU(0.2, inplace=True),
                down,
                nn.BatchNorm2d(inner),
                child,
                relu,
                nn.ConvTranspose2d(2 * inner, outer, 4, 2, 1, bias=False),
                nn.BatchNorm2d(outer),
            ]
            if dropout:
                layers.append(nn.Dropout(0.5))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.model(x)
        return result if self.outermost else torch.cat((x, result), dim=1)


class Generator(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        block = UnetBlock(8 * width, 8 * width)
        for _ in range(3):
            block = UnetBlock(8 * width, 8 * width, block, dropout=True)
        for channels in (4 * width, 2 * width, width):
            block = UnetBlock(channels, 2 * channels, block)
        self.model = UnetBlock(3, width, block, outermost=True)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return self.model(labels)


class Discriminator(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        layers = [nn.Conv2d(6, width, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
        for channels, stride in ((2 * width, 2), (4 * width, 2), (8 * width, 1)):
            layers.extend(
                (
                    nn.Conv2d(channels // 2, channels, 4, stride, 1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
        layers.append(nn.Conv2d(8 * width, 1, 4, 1, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return self.model(pair)


def init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
        nn.init.normal_(module.weight, 1.0 if isinstance(module, nn.BatchNorm2d) else 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def transform_image(image: Image.Image, training: bool, x: int = 0, y: int = 0, flip: bool = False) -> torch.Tensor:
    size = 286 if training else 256
    image = TF.resize(image, [size, size], InterpolationMode.BICUBIC)
    if training:
        image = TF.crop(image, y, x, 256, 256)
        if flip:
            image = TF.hflip(image)
    return TF.normalize(TF.to_tensor(image), [0.5] * 3, [0.5] * 3)


class Facades(Dataset):
    def __init__(self, root: str, training: bool):
        self.training = training
        self.paths = []
        if root:
            directory = Path(root) / ("train" if training else "test")
            extensions = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".tif", ".tiff"}
            self.paths = sorted(
                (p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in extensions), key=str
            )
            if not self.paths:
                raise ValueError(f"No paired facade images in {directory}")  # noqa: TRY003

    def __len__(self) -> int:
        return len(self.paths) if self.paths else 4

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.paths:
            with Image.open(self.paths[index]) as image:
                pair = image.convert("RGB")
            half = pair.width // 2
            photo = pair.crop((0, 0, half, pair.height))
            label = pair.crop((half, 0, pair.width, pair.height))
        else:
            if not 0 <= index < len(self):
                raise IndexError(index)
            label = Image.new("RGB", (256, 256), (0, 0, 220))
            photo = Image.new("RGB", (256, 256), (156 + 8 * index, 135, 110))
            for top in range(12, 230, 56):
                for left in range(8 + 5 * index, 225, 52):
                    box = (left, top, left + 27, top + 34)
                    label.paste((220, 30, 30), box)
                    photo.paste((60, 80, 95), box)
        x, y, flip = 0, 0, False
        if self.training:
            x, y = random.randint(0, 30), random.randint(0, 30)  # noqa: S311
            flip = random.random() > 0.5  # noqa: S311
        return transform_image(label, self.training, x, y, flip), transform_image(photo, self.training, x, y, flip)


def train_step(
    generator: Generator,
    discriminator: Discriminator,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    labels: torch.Tensor,
    photos: torch.Tensor,
    lambda_l1: float,
) -> torch.Tensor:
    generated = generator(labels)
    fake_pair = torch.cat((labels, generated), dim=1)

    discriminator.requires_grad_(True)
    optimizer_d.zero_grad()
    fake = discriminator(fake_pair.detach())
    real = discriminator(torch.cat((labels, photos), dim=1))
    d_fake = F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
    d_real = F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
    ((d_fake + d_real) * 0.5).backward()
    optimizer_d.step()

    # Re-evaluate the updated D without detaching G or freezing D's BatchNorm statistics.
    discriminator.requires_grad_(False)
    optimizer_g.zero_grad()
    prediction = discriminator(fake_pair)
    g_gan = F.binary_cross_entropy_with_logits(prediction, torch.ones_like(prediction))
    g_l1 = F.l1_loss(generated, photos) * lambda_l1
    (g_gan + g_l1).backward()
    optimizer_g.step()
    return torch.stack((g_gan, g_l1, d_real, d_fake)).detach()


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    device: str = "cpu"

    @dataclass
    class DataloaderCfg:
        data_root: str = ""
        batch_size: int = 1

        def build_train_dataloader(self) -> DataLoader:
            return DataLoader(Facades(self.data_root, training=True), batch_size=self.batch_size, shuffle=True)

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class ModelCfg:
        base_channels: int = 8

        def build_models(self, device: torch.device) -> tuple[Generator, Discriminator]:
            # Upstream constructs both networks before initializing either; this order matters for seeded runs.
            generator = Generator(self.base_channels).to(device)
            discriminator = Discriminator(self.base_channels).to(device)
            generator.apply(init_weights)
            discriminator.apply(init_weights)
            return generator, discriminator

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class TrainCfg:
        epochs: int = 1
        constant_epochs: int = 100
        lr: float = 0.0002
        lambda_l1: float = 100.0
        seed: int = 42

        def build_optimizer(self, model: nn.Module) -> torch.optim.Adam:
            return torch.optim.Adam(model.parameters(), lr=self.lr, betas=(0.5, 0.999))

        def learning_rate(self, epoch: int) -> float:
            decay_epochs = max(0, self.epochs - self.constant_epochs)
            return self.lr * (1 - max(0, epoch + 1 - self.constant_epochs) / (decay_epochs + 1))

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    @dataclass
    class EditCfg:
        label_path: str = ""
        generator_path: str = ""

    edit_cfg: EditCfg = field(default_factory=EditCfg)

    def run(self) -> None:
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("pix2pix uses one process with launcher=mp")  # noqa: TRY003
        device = torch.device(self.device)
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        self.print_cfg(logger)
        if self.mode == "train":
            self.train(device, run_dir, logger)
        elif self.mode == "edit":
            self.edit(device, run_dir, logger)
        else:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "edit", "help"))

    def train(self, device: torch.device, run_dir: Path, logger) -> None:
        cfg = self.train_cfg
        if min(cfg.epochs, cfg.constant_epochs, self.model_cfg.base_channels) < 1:
            raise ValueError("epochs, constant_epochs and base_channels must be positive")  # noqa: TRY003
        if not all(math.isfinite(value) and value >= 0 for value in (cfg.lr, cfg.lambda_l1)):
            raise ValueError("lr and lambda_l1 must be finite and nonnegative")  # noqa: TRY003
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        loader = self.dataloader_cfg.build_train_dataloader()
        train_files = [path.relative_to(self.dataloader_cfg.data_root).as_posix() for path in loader.dataset.paths]
        generator, discriminator = self.model_cfg.build_models(device)
        optimizer_g, optimizer_d = cfg.build_optimizer(generator), cfg.build_optimizer(discriminator)
        recipe = {
            **asdict(self.dataloader_cfg),
            **asdict(self.model_cfg),
            "lr": cfg.lr,
            "lambda_l1": cfg.lambda_l1,
            "constant_epochs": cfg.constant_epochs,
        }
        start_epoch, step = 0, 0
        if self.resume_from:
            checkpoint = self.checkpoint_cfg.load_checkpoint(self.resume_from, map_location="cpu")
            extra = checkpoint["extra_state"]
            start_epoch, step = checkpoint["epoch"] + 1, checkpoint["global_step"]
            if cfg.epochs < start_epoch:
                message = f"Checkpoint has completed {start_epoch} epochs; requested {cfg.epochs}"
                raise ValueError(message)
            if extra["pix2pix"] != recipe or (start_epoch > cfg.constant_epochs and extra["epochs"] != cfg.epochs):
                message = "Resume requires the same pix2pix recipe and the same schedule after decay starts"
                raise ValueError(message)
            # Older checkpoints predate the file list and only trained on flat JPEG/PNG pairs.
            legacy_files = [
                name
                for name in train_files
                if Path(name).parent == Path("train") and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]
            if step != start_epoch * len(loader) or extra.get("train_files", legacy_files) != train_files:
                raise ValueError("Training file list or number of batches changed since checkpoint")  # noqa: TRY003
            generator.load_state_dict(checkpoint["model_state_dict"])
            discriminator.load_state_dict(extra["discriminator"])
            optimizer_g.load_state_dict(checkpoint["optimizer_state_dict"])
            optimizer_d.load_state_dict(extra["optimizer_d"])
            self.checkpoint_cfg.restore_rng_state(extra["rng_state"])
            del checkpoint, extra
            logger.info(f"Resumed after epoch {start_epoch}, step {step}")

        for epoch in range(start_epoch, cfg.epochs):
            lr = cfg.learning_rate(epoch)
            for optimizer in (optimizer_g, optimizer_d):
                optimizer.param_groups[0]["lr"] = lr
            totals = torch.zeros(4, device=device)
            for labels, photos in loader:
                totals += len(labels) * train_step(
                    generator,
                    discriminator,
                    optimizer_g,
                    optimizer_d,
                    labels.to(device),
                    photos.to(device),
                    cfg.lambda_l1,
                )
                step += 1
            losses = (totals / len(loader.dataset)).tolist()
            logger.info(
                f"Epoch {epoch + 1}/{cfg.epochs}, step {step}, lr {lr:.6g}, "
                f"G_GAN {losses[0]:.5f} G_L1 {losses[1]:.5f} D_real {losses[2]:.5f} D_fake {losses[3]:.5f}"
            )
            self.checkpoint_cfg.save_checkpoint(
                run_dir=str(run_dir),
                name=self.checkpoint_cfg.last_ckpt_name,
                model=generator,
                optimizer=optimizer_g,
                epoch=epoch,
                global_step=step,
                exp_name=self.exp_name,
                exp_class=self.exp_class,
                extra_state={
                    "pix2pix": recipe,
                    "train_files": train_files,
                    "epochs": cfg.epochs,
                    "discriminator": discriminator.state_dict(),
                    "optimizer_d": optimizer_d.state_dict(),
                    "rng_state": self.checkpoint_cfg.capture_rng_state(),
                },
            )

    @torch.inference_mode()
    def edit(self, device: torch.device, run_dir: Path, logger) -> None:
        cfg = self.edit_cfg
        if cfg.generator_path:
            if self.resume_from:
                raise ValueError("Select either generator_path or resume_from for editing")  # noqa: TRY003
            path = cfg.generator_path
            weights = torch.load(path, map_location="cpu", weights_only=True)
        else:
            path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
            # Map the local training checkpoint lazily: edit only needs the generator tensors.
            weights = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["model_state_dict"]
        generator = Generator(weights["model.model.0.weight"].shape[0])
        generator.load_state_dict(weights)
        generator.to(device).eval()

        if cfg.label_path:
            with Image.open(cfg.label_path) as image:
                label = transform_image(image.convert("RGB"), training=False)
            targets = []
        else:
            label, photo = Facades(self.dataloader_cfg.data_root, training=False)[0]
            targets = [photo]
        output = generator(label[None].to(device))[0].cpu()
        for name, tensor in (("edited.png", output), ("comparison.png", torch.cat([label, output, *targets], dim=2))):
            pixels = ((tensor + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
            TF.to_pil_image(pixels).save(run_dir / name)
        logger.info(f"Edited with generator from {path}; saved edited.png and comparison.png in {run_dir}")


if __name__ == "__main__":
    store_and_run_exp(Exp)
