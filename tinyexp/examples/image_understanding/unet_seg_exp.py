"""Do U-Net skip connections help preserve thin objects and their boundaries?

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.image_understanding.unet_seg_exp mode=help
    python -m tinyexp.examples.image_understanding.unet_seg_exp
    python -m tinyexp.examples.image_understanding.unet_seg_exp model_cfg.skip=false exp_name=no_skip
    python -m tinyexp.examples.image_understanding.unet_seg_exp mode=eval
    python -m tinyexp.examples.image_understanding.unet_seg_exp accelerator_cfg.accelerator=ddp dataloader_cfg.data_root=/path/to/facades train_cfg.steps=1500 exp_name=facades
Env   : Offline synthetic shapes by default. For pix2pix Facades, point data_root at the extracted train/ and test/ parent.
Needs : tinyexp[pytorch], one process (launcher=mp) on CPU or one CUDA GPU.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,comparison.png}. Eval reads last.ckpt or resume_from.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownAcceleratorTypeError, UnknownExperimentModeError
from tinyexp.utils import optional_imports

with optional_imports("pytorch", "torch", "PIL"):
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw
    from torch import nn

    from tinyexp.tiny_engine import accelerator as backends
    from tinyexp.tiny_engine.accelerator import AcceleratorProtocol

SHAPES = {"background": (22, 35, 56), "disk": (61, 183, 200), "bar": (255, 196, 67)}
# RGB centers in pix2pix's JPEGs, in CMP label ID order.
FACADES = {
    "background": (0, 0, 223),
    "facade": (0, 48, 255),
    "window": (0, 128, 255),
    "door": (0, 207, 255),
    "cornice": (32, 255, 223),
    "sill": (112, 255, 143),
    "balcony": (191, 255, 64),
    "blind": (255, 239, 0),
    "deco": (255, 159, 0),
    "molding": (255, 80, 0),
    "pillar": (255, 0, 0),
    "shop": (175, 0, 0),
}


def facades(directory: Path) -> tuple[torch.Tensor, torch.Tensor]:
    paths = sorted(directory.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"Expected paired Facades JPEGs in {directory}")  # noqa: TRY003
    palette = torch.tensor(list(FACADES.values()), dtype=torch.float32)
    images, labels = [], []
    for path in paths:
        with Image.open(path) as pair:
            pair = pair.convert("RGB")
            half = pair.width // 2
            photo = pair.crop((0, 0, half, pair.height)).resize((128, 128))
            mask = pair.crop((half, 0, pair.width, pair.height)).resize((128, 128), Image.Resampling.NEAREST)
        images.append(torch.frombuffer(bytearray(photo.tobytes()), dtype=torch.uint8).view(128, 128, 3))
        # JPEG compression shifts RGB values, so exact color equality loses labels near edges.
        rgb = torch.frombuffer(bytearray(mask.tobytes()), dtype=torch.uint8).view(-1, 3).float()
        labels.append(torch.cdist(rgb, palette).argmin(1).view(128, 128))
    return torch.stack(images).permute(0, 3, 1, 2) / 255, torch.stack(labels)


def shapes(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw disks and narrow bars. The last shape covers earlier ones, including their labels."""
    rng = torch.Generator().manual_seed(seed)
    pixels = torch.arange(48)
    images = torch.rand(count, 3, 48, 48, generator=rng) * 0.15
    labels = torch.zeros(count, 48, 48, dtype=torch.long)
    for category in (1, 2, 1, 2):
        cx, cy = torch.randint(9, 39, (2, count, 1, 1), generator=rng)
        x, y = (pixels - cx).abs(), (pixels[:, None] - cy).abs()
        if category == 1:
            radius = torch.randint(5, 11, (count, 1, 1), generator=rng)
            mask = x.square() + y.square() <= radius.square()
        else:
            horizontal = torch.rand(count, 1, 1, generator=rng) < 0.5
            mask = torch.where(horizontal, (x <= 11) & (y <= 1), (x <= 1) & (y <= 11))
        color = 0.3 + 0.7 * torch.rand(count, 3, 1, 1, generator=rng)
        images = torch.where(mask[:, None], color, images)
        labels[mask] = category
    return images, labels


def conv_block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self, skip: bool, classes: int):
        super().__init__()
        self.skip = skip
        self.encoder1 = conv_block(3, 16)
        self.encoder2 = conv_block(16, 32)
        self.bridge = conv_block(32, 64)
        self.decoder2 = conv_block(64 + 32, 32)
        self.decoder1 = conv_block(32 + 16, 16)
        self.classifier = nn.Conv2d(16, classes, 1)

    def join(self, coarse: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        # Zero the skip input so both runs have the same layers and initial weights.
        up = F.interpolate(coarse, size=detail.shape[-2:], mode="nearest")
        return torch.cat((up, detail if self.skip else torch.zeros_like(detail)), dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        fine = self.encoder1(images)
        middle = self.encoder2(F.max_pool2d(fine, 2))
        coarse = self.bridge(F.max_pool2d(middle, 2))
        x = self.decoder2(self.join(coarse, middle))
        return self.classifier(self.decoder1(self.join(x, fine)))


def boundary_mask(labels: torch.Tensor) -> torch.Tensor:
    """Mark both sides of each horizontal or vertical change in the true class."""
    edges = torch.zeros_like(labels, dtype=torch.bool)
    vertical = labels[:, 1:] != labels[:, :-1]
    horizontal = labels[:, :, 1:] != labels[:, :, :-1]
    edges[:, 1:] |= vertical
    edges[:, :-1] |= vertical
    edges[:, :, 1:] |= horizontal
    edges[:, :, :-1] |= horizontal
    return edges


def class_iou(labels: torch.Tensor, prediction: torch.Tensor, classes: int) -> torch.Tensor:
    # Pool pixel counts across the entire test split before dividing.
    pairs = labels * classes + prediction
    counts = torch.bincount(pairs.flatten(), minlength=classes**2).reshape(classes, classes)
    intersection = counts.diag()
    return intersection / (counts.sum(0) + counts.sum(1) - intersection)


def save_comparison(
    path: Path, images: torch.Tensor, labels: torch.Tensor, prediction: torch.Tensor, palette: dict
) -> None:
    colors = torch.tensor(list(palette.values()), dtype=torch.uint8)
    pixels = (images.permute(0, 2, 3, 1) * 255).round().byte()
    errors = torch.where((labels != prediction)[..., None], torch.tensor([255, 51, 79]), pixels // 3).byte()
    canvas = Image.new("RGB", (820, 48 + 200 * len(images)), "white")
    draw = ImageDraw.Draw(canvas)
    columns = [
        ("Input", pixels),
        ("Ground truth", colors[labels]),
        ("Prediction", colors[prediction]),
        ("Errors", errors),
    ]
    for col, (title, batch) in enumerate(columns):
        x = 14 + col * 200
        draw.text((x, 12), title, "#19334b", font_size=20)
        for row, image in enumerate(batch):
            tile = Image.fromarray(image.numpy()).resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (x, 42 + row * 200))
    canvas.save(path)


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    seed: int = 42

    @dataclass
    class AcceleratorCfg:
        accelerator: str = "cpu"
        mixed_precision: str = "none"

        def build_accelerator(self) -> AcceleratorProtocol:
            if self.accelerator == "cpu":
                return backends.CPUAccelerator(mixed_precision=self.mixed_precision)
            if self.accelerator == "ddp":
                return backends.DDPAccelerator(mixed_precision=self.mixed_precision)
            raise UnknownAcceleratorTypeError(self.accelerator)

    accelerator_cfg: AcceleratorCfg = field(default_factory=AcceleratorCfg)

    @dataclass
    class DataloaderCfg:
        data_root: str = ""
        batch_size: int = 8

        def load_split(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
            if self.data_root:
                return facades(Path(self.data_root) / split)
            return shapes(512, 2025) if split == "train" else shapes(128, 2026)

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class ModelCfg:
        skip: bool = True

        def build_model(self, classes: int) -> UNet:
            return UNet(self.skip, classes)

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class TrainCfg:
        steps: int = 300
        lr: float = 0.003

        def build_optimizer(self, model: UNet) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("U-Net uses one process with launcher=mp")  # noqa: TRY003
        accelerator = self.accelerator_cfg.build_accelerator()
        try:
            self._run(accelerator)
        finally:
            accelerator.destroy()

    def _run(self, accelerator: AcceleratorProtocol) -> None:
        device = accelerator.device
        if "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(2)
        if device.type == "cuda":
            torch.backends.cudnn.deterministic = True
        torch.manual_seed(self.seed)
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        palette = FACADES if self.dataloader_cfg.data_root else SHAPES
        model = accelerator.prepare_model(self.model_cfg.build_model(len(palette)))
        if self.mode == "train":
            self.print_cfg(logger, show_overrided=False)
            self.train(accelerator, model, logger)
        elif self.mode == "eval":
            path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
            if not Path(path).is_file():
                message = (
                    f"No model at {path}. Train first with python -m tinyexp.examples.image_understanding.unet_seg_exp"
                )
                raise FileNotFoundError(message)
            checkpoint = self.checkpoint_cfg.load_checkpoint(path, map_location="cpu")
            if checkpoint["extra_state"]["classes"] != list(palette):
                raise ValueError("Use the same dataloader_cfg.data_root as the training run")  # noqa: TRY003
            model.skip = checkpoint["extra_state"]["skip"]
            model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded step {checkpoint['global_step']} from {path}")
        else:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))

        images, labels = self.dataloader_cfg.load_split("test")
        model.eval()
        with torch.no_grad():
            batches = images.split(self.dataloader_cfg.batch_size)
            prediction = torch.cat([model(batch.to(device)).argmax(1).cpu() for batch in batches])
        iou = class_iou(labels, prediction, len(palette))
        edges = boundary_mask(labels)
        wrong = (labels != prediction).float()
        parameters = sum(p.numel() for p in model.parameters())
        logger.info(f"{len(images)} test images | skip={model.skip} | {parameters:,} parameters")
        logger.info("IoU | " + " | ".join(f"{name} {score:.2%}" for name, score in zip(palette, iou)))
        logger.info(f"mIoU {iou.nanmean():.2%} | boundary error {wrong[edges].mean():.2%}")
        if not self.dataloader_cfg.data_root:
            logger.info(f"Thin bar boundary error {wrong[edges & (labels == 2)].mean():.2%}")
        save_comparison(run_dir / "comparison.png", images[:3], labels[:3], prediction[:3], palette)
        logger.info(f"Saved {run_dir / 'comparison.png'}")

    def train(self, accelerator: AcceleratorProtocol, model: UNet, logger) -> None:
        cfg = self.train_cfg
        if self.resume_from:
            raise ValueError("Use mode=eval to load a U-Net checkpoint")  # noqa: TRY003
        if cfg.steps < 1 or self.dataloader_cfg.batch_size < 1:
            raise ValueError("steps and batch_size must be positive")  # noqa: TRY003
        images, labels = self.dataloader_cfg.load_split("train")
        optimizer = accelerator.prepare_optimizer(cfg.build_optimizer(model))
        rng = torch.Generator().manual_seed(self.seed)
        for step in range(1, cfg.steps + 1):
            indices = torch.randint(len(images), (self.dataloader_cfg.batch_size,), generator=rng)
            logits = model(images[indices].to(accelerator.device))
            loss = F.cross_entropy(logits, labels[indices].to(accelerator.device))
            optimizer.zero_grad()
            accelerator.backward(loss)
            accelerator.optimizer_step(optimizer)
            if step == 1 or step % 100 == 0 or step == cfg.steps:
                logger.info(f"Step {step} | pixel loss {loss.item():.4f}")
        self.checkpoint_cfg.save_checkpoint(
            run_dir=self.get_run_dir(),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=accelerator.unwrap_model(model),
            global_step=cfg.steps,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
            extra_state={
                "skip": self.model_cfg.skip,
                "classes": list(FACADES if self.dataloader_cfg.data_root else SHAPES),
            },
        )


if __name__ == "__main__":
    store_and_run_exp(Exp)
