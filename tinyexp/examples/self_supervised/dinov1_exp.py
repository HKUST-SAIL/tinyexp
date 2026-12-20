"""DINOv1: learn ViT-S/16 image features without labels, then evaluate the frozen teacher with a linear probe.

Modes : train | linear_eval | knn_eval | help    (both evaluations require a pretraining checkpoint in resume_from)
Run   :
    python -m tinyexp.examples.self_supervised.dinov1_exp mode=help
    python -m tinyexp.examples.self_supervised.dinov1_exp    # default: ImageNet, Ray + DDP
    torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp
    tinyexp-run-with-redis -- torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp redis_cfg.redis_cache_enabled=true redis_cfg.redis_cache_max_memory=300
    torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp mode=linear_eval resume_from=./output/dinov1_exp/last.ckpt
    torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp mode=knn_eval resume_from=./output/dinov1_exp/last.ckpt
    OMP_NUM_THREADS=1 python -m tinyexp.examples.self_supervised.dinov1_exp output_root=/tmp/tinyexp-dino-smoke launcher=mp accelerator_cfg.accelerator=cpu dataloader_cfg.demo_data=true dataloader_cfg.num_workers=0 dataloader_cfg.batch_size_per_device=5 model_cfg.image_size=64 model_cfg.embed_dim=48 model_cfg.depth=2 model_cfg.hidden_dim=64 model_cfg.out_dim=128 dataloader_cfg.local_size=32 dataloader_cfg.local_crops=2 train_cfg.epochs=1 train_cfg.warmup_epochs=0
    OMP_NUM_THREADS=1 python -m tinyexp.examples.self_supervised.dinov1_exp output_root=/tmp/tinyexp-dino-smoke launcher=mp accelerator_cfg.accelerator=cpu dataloader_cfg.demo_data=true dataloader_cfg.num_workers=0 mode=linear_eval probe_cfg.epochs=1 resume_from=/tmp/tinyexp-dino-smoke/dinov1_exp/last.ckpt
Env   : IMAGENET_HOME or dataloader_cfg.data_root. Pretraining reads images recursively from train/;
        both evaluations use labeled ImageFolder train/ and val/ splits. demo_data=true uses bundled shapes.
Needs : tinyexp[vit] for the CPU smoke commands; tinyexp[vit,ray] and CUDA for the default ImageNet recipe.
        Optional raw-image caching requires the redis extra and redis-server; redis_cfg.redis_cache_enabled defaults to false.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt}; linear_eval writes linear_probe/best.ckpt and logs top-1/top-5.

Based on Emerging Properties in Self-Supervised Vision Transformers (Caron et al., 2021) and
facebookresearch/dino at 7c446df. See docs/experiments/image-understanding/dinov1.md for the recipe
and checkpoint contents.
"""

import io
import math
import os
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from functools import cached_property, partial
from importlib.resources import files
from pathlib import Path

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, RayCfgMixin, RedisCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownAcceleratorTypeError, UnknownExperimentModeError
from tinyexp.utils import optional_imports

with optional_imports("vit", "torch", "torchvision", "PIL", "timm"):
    import torch
    from PIL import Image, ImageFilter
    from timm.layers import PatchEmbed
    from timm.models.vision_transformer import Block
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, DistributedSampler
    from torchvision import datasets, transforms

    from tinyexp.examples.image_understanding.resnet_exp import transform_template_imagenet
    from tinyexp.tiny_engine import accelerator as backends
    from tinyexp.tiny_engine.accelerator import AcceleratorProtocol
    from tinyexp.utils.model_utils import update_ema


class UnlabeledImageFolder(datasets.ImageFolder):
    def find_classes(self, directory: str) -> tuple[list[str], dict[str, int]]:
        # One dummy class includes both loose images and nested directories. The trainer discards its target.
        return ["."], {".": 0}


class RedisImageLoader:
    """Replace only ImageFolder's file read; targets and random view transforms stay dataset-owned."""

    def __init__(self, cfg: RedisCfgMixin.RedisCfg):
        self.cfg = cfg

    @cached_property
    def client(self):
        # Each dataloader worker opens its own connections on its first read.
        from tinyexp.utils.redis_utils import RedisClientManager

        return RedisClientManager(
            self.cfg.redis_cluster_host, list(self.cfg.redis_cluster_ports), int(self.cfg.redis_rendezvous_world_size)
        )

    def __call__(self, path: str) -> Image.Image:
        # The unlabeled dataset inserts './' in paths; share the same bytes with both labeled evaluations.
        key = f"tinyexp:image:{os.path.abspath(path)}"
        data = self.client.safe_get(key)
        if data is not None:
            try:
                with Image.open(io.BytesIO(data)) as image:
                    return image.convert("RGB")
            except OSError:
                pass  # Replace a corrupt entry with the original file.
        data = Path(path).read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            result = image.convert("RGB")
        self.client.safe_set(key, data)
        return result


def _gaussian_blur(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(torch.empty(()).uniform_(0.1, 2.0).item()))


class MultiCrop:
    def __init__(self, global_size: int, local_size: int, local_crops: int):
        def view(size, scale, blur, solarize=0.0):
            return transforms.Compose(
                [
                    transforms.RandomResizedCrop(size, scale=scale, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                    transforms.RandomGrayscale(p=0.2),
                    transforms.RandomApply([_gaussian_blur], p=blur),
                    transforms.RandomSolarize(128, p=solarize),
                    transforms.ToTensor(),
                    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                ]
            )

        self.views = [view(global_size, (0.4, 1.0), 1.0), view(global_size, (0.4, 1.0), 0.1, 0.2)]
        self.views.extend([view(local_size, (0.05, 0.4), 0.5)] * local_crops)

    def __call__(self, image: Image.Image) -> list[torch.Tensor]:
        return [view(image) for view in self.views]


def _init_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class DinoBackbone(nn.Module):
    """ViT with the reference position interpolation and normalized CLS tokens from its last blocks."""

    def __init__(self, cfg: "Exp.ModelCfg"):
        super().__init__()
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed(cfg.image_size, cfg.patch_size, embed_dim=cfg.embed_dim, strict_img_size=False)
        self.cls_token = nn.Parameter(torch.empty(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(torch.empty(1, self.patch_embed.num_patches + 1, cfg.embed_dim))
        self.blocks = nn.ModuleList(
            Block(cfg.embed_dim, cfg.num_heads, qkv_bias=True, norm_layer=norm, drop_path=rate)
            for rate in torch.linspace(0, 0.1, cfg.depth).tolist()
        )
        self.norm = norm(cfg.embed_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(_init_linear)

    def forward(self, images: torch.Tensor, n_last_blocks: int = 1) -> torch.Tensor:
        patches = self.patch_embed(images)
        positions = self.pos_embed[:, 1:]
        grid = self.patch_embed.grid_size[0]
        height, width = (size // self.patch_embed.patch_size[0] for size in images.shape[-2:])
        if (height, width) != (grid, grid):
            positions = positions.transpose(1, 2).reshape(1, -1, grid, grid)
            # DINO's +0.1 scale offset is part of the local-crop interpolation, even for integral grid sizes.
            scale = ((height + 0.1) / grid, (width + 0.1) / grid)
            positions = F.interpolate(positions, scale_factor=scale, mode="bicubic", align_corners=False)
            positions = positions.flatten(2).transpose(1, 2)
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(len(images), -1, -1)
        tokens = torch.cat((cls, patches + positions), dim=1)
        features = []
        for index, block in enumerate(self.blocks):
            tokens = block(tokens)
            if index >= len(self.blocks) - n_last_blocks:
                features.append(self.norm(tokens[:, 0]))
        return torch.cat(features, dim=-1)


class DinoNetwork(nn.Module):
    def __init__(self, cfg: "Exp.ModelCfg"):
        super().__init__()
        self.backbone = cfg.build_backbone()
        self.mlp = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.bottleneck_dim),
        )
        self.mlp.apply(_init_linear)
        self.last_layer = nn.Linear(cfg.bottleneck_dim, cfg.out_dim, bias=False)

    def forward(self, crops: list[torch.Tensor]) -> torch.Tensor:
        features = self.backbone(torch.cat(crops[:2]))
        if len(crops) > 2:
            local_features = self.backbone(torch.cat(crops[2:]))
            features = torch.cat((features, local_features))
        # Weight normalization with the reference head's fixed unit gain.
        return F.linear(F.normalize(self.mlp(features), dim=-1), F.normalize(self.last_layer.weight, dim=1))


def dino_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    center: torch.Tensor,
    num_crops: int,
    student_temp: float,
    teacher_temp: float,
) -> torch.Tensor:
    predictions = (student / student_temp).log_softmax(dim=-1).chunk(num_crops)
    targets = ((teacher.detach() - center) / teacher_temp).softmax(dim=-1).chunk(2)
    terms = [
        -(target * prediction).sum(dim=-1).mean()
        for i, target in enumerate(targets)
        for j, prediction in enumerate(predictions)
        if i != j
    ]
    return torch.stack(terms).mean()


def _cosine(start: float, end: float, step: int, steps: int) -> float:
    return end + (start - end) * (1 + math.cos(math.pi * step / steps)) / 2


@dataclass(repr=False)
class Exp(TinyExp, RayCfgMixin, RedisCfgMixin, CheckpointCfgMixin, LoggerCfgMixin):
    launcher: str = "ray"
    seed: int = 0

    @dataclass
    class RayCfg(RayCfgMixin.RayCfg):
        ray_num_cpus_per_worker: int = 9

    ray_cfg: RayCfg = field(default_factory=RayCfg)

    @dataclass
    class RedisCfg(RedisCfgMixin.RedisCfg):
        redis_cache_enabled: bool = False

    redis_cfg: RedisCfg = field(default_factory=RedisCfg)

    @dataclass
    class AcceleratorCfg:
        accelerator: str = "ddp"

        def build_accelerator(self) -> AcceleratorProtocol:
            if self.accelerator == "cpu":
                return backends.CPUAccelerator()
            if self.accelerator == "ddp":
                return backends.DDPAccelerator()
            raise UnknownAcceleratorTypeError(self.accelerator)

    accelerator_cfg: AcceleratorCfg = field(default_factory=AcceleratorCfg)

    @dataclass
    class ModelCfg:
        image_size: int = 224
        patch_size: int = 16
        embed_dim: int = 384
        depth: int = 12
        num_heads: int = 6
        hidden_dim: int = 2048
        bottleneck_dim: int = 256
        out_dim: int = 65536

        def build_backbone(self) -> DinoBackbone:
            if min(self.depth, self.num_heads, self.embed_dim) < 1 or self.embed_dim % self.num_heads:
                raise ValueError("Use positive ViT dimensions with embed_dim divisible by num_heads")  # noqa: TRY003
            if min(self.image_size, self.patch_size) < 1 or self.image_size % self.patch_size:
                raise ValueError("image_size must be a positive multiple of patch_size")  # noqa: TRY003
            return DinoBackbone(self)

        def build_model(self) -> DinoNetwork:
            if min(self.hidden_dim, self.bottleneck_dim) < 1 or self.out_dim < 2:
                raise ValueError("Use positive head dimensions and at least two output prototypes")  # noqa: TRY003
            return DinoNetwork(self)

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class DataloaderCfg:
        data_root: str = field(default_factory=lambda: os.getenv("IMAGENET_HOME", "./data/imagenet"))
        demo_data: bool = False
        batch_size_per_device: int = 64
        num_workers: int = 8
        local_size: int = 96
        local_crops: int = 8

        def build_loader(
            self,
            accelerator: AcceleratorProtocol,
            model_cfg: "Exp.ModelCfg",
            split: str,
            batch_size: int,
            seed: int,
            *,
            pretrain: bool = False,
            feature_bank: bool = False,
            redis_cfg=None,
        ) -> DataLoader:
            root = files("tinyexp.examples") / "assets" / "imagenet_smoke" if self.demo_data else Path(self.data_root)
            if pretrain:
                if self.local_crops < 0 or (
                    self.local_crops and (self.local_size < 1 or self.local_size % model_cfg.patch_size)
                ):
                    message = "Use a nonnegative local_crops and a positive local_size divisible by patch_size"
                    raise ValueError(message)
                transform = MultiCrop(model_cfg.image_size, self.local_size, self.local_crops)
                dataset = UnlabeledImageFolder(str(root / split), transform=transform)
            else:
                transform = transform_template_imagenet(
                    is_train=split == "train" and not feature_bank,
                    target_size=model_cfg.image_size,
                    resize_size=round(model_cfg.image_size * 256 / 224),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                )
                dataset = datasets.ImageFolder(str(root / split), transform=transform)
            if redis_cfg is not None and redis_cfg.redis_cache_enabled:
                dataset.loader = RedisImageLoader(redis_cfg)
            if split == "train":
                sampler = DistributedSampler(
                    dataset,
                    accelerator.world_size,
                    accelerator.rank,
                    shuffle=not feature_bank,
                    seed=seed,
                    drop_last=pretrain,
                )
            else:
                # No sampler padding: every validation image counts exactly once, including uneven final batches.
                sampler = range(accelerator.rank, len(dataset), accelerator.world_size)
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=accelerator.device.type == "cuda",
                drop_last=pretrain,
            )
            if pretrain and not len(loader):
                message = "Not enough training images for one global batch; lower batch_size_per_device"
                raise ValueError(message)
            return loader

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class TrainCfg:
        epochs: int = 100
        warmup_epochs: int = 10
        lr_per_img: float = 0.0005 / 256
        min_lr: float = 1e-6
        weight_decay: float = 0.04
        final_weight_decay: float = 0.4
        teacher_momentum: float = 0.996
        center_momentum: float = 0.9
        student_temp: float = 0.1
        teacher_temp: float = 0.04
        save_every: int = 10

        def build_optimizer(self, model: DinoNetwork, base_lr: float) -> torch.optim.AdamW:
            if not 0 <= self.warmup_epochs <= self.epochs or min(self.epochs, self.save_every) < 1:
                message = "Use positive epochs/save_every and warmup_epochs between zero and epochs"
                raise ValueError(message)
            if min(self.student_temp, self.teacher_temp) <= 0 or not (
                0 <= self.teacher_momentum < 1 and 0 <= self.center_momentum < 1
            ):
                raise ValueError("Use positive temperatures and EMA momenta in [0, 1)")  # noqa: TRY003
            regularized, unregularized = [], []
            for name, param in model.named_parameters():
                if name.endswith(".bias") or param.ndim == 1:
                    unregularized.append(param)
                else:
                    regularized.append(param)
            return torch.optim.AdamW(
                [{"params": regularized}, {"params": unregularized, "weight_decay": 0.0}],
                lr=base_lr,
                weight_decay=self.weight_decay,
            )

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    @dataclass
    class ProbeCfg:
        epochs: int = 100
        batch_size_per_device: int = 128
        n_last_blocks: int = 4
        lr_per_img: float = 0.001 / 256

        def build_optimizer(self, classifier: nn.Linear, world_size: int) -> torch.optim.SGD:
            lr = self.lr_per_img * self.batch_size_per_device * world_size
            return torch.optim.SGD(classifier.parameters(), lr=lr, momentum=0.9)

    probe_cfg: ProbeCfg = field(default_factory=ProbeCfg)

    def run(self) -> None:
        accelerator = self.accelerator_cfg.build_accelerator()
        try:
            logger = self.logger_cfg.build_logger(save_dir=self.get_run_dir(), distributed_rank=accelerator.rank)
            self.print_cfg(logger)
            torch.manual_seed(self.seed)
            if self.mode == "train":
                self.train(accelerator, logger)
            elif self.mode == "linear_eval":
                self.linear_eval(accelerator, logger)
            elif self.mode == "knn_eval":
                self.knn_eval(accelerator, logger)
            else:
                raise UnknownExperimentModeError(self.mode, allowed=("train", "linear_eval", "knn_eval", "help"))
        finally:
            accelerator.destroy()

    def train(self, accelerator: AcceleratorProtocol, logger) -> None:
        cfg = self.train_cfg
        student = self.model_cfg.build_model().to(accelerator.device)
        batch_size = self.dataloader_cfg.batch_size_per_device
        loader = self.dataloader_cfg.build_loader(
            accelerator, self.model_cfg, "train", batch_size, self.seed, pretrain=True, redis_cfg=self.redis_cfg
        )
        base_lr = cfg.lr_per_img * batch_size * accelerator.world_size
        model, optimizer = accelerator.prepare(student, cfg.build_optimizer(student, base_lr))
        teacher = deepcopy(student).eval().requires_grad_(False)
        center = torch.zeros(1, self.model_cfg.out_dim, device=accelerator.device)
        start_epoch, step = 0, 0
        if self.resume_from:
            checkpoint = self.checkpoint_cfg.load_checkpoint(
                self.resume_from, model=student, optimizer=optimizer, map_location="cpu"
            )
            extra = checkpoint["extra_state"]
            if extra["model_cfg"] != asdict(self.model_cfg) or extra["steps_per_epoch"] != len(loader):
                raise ValueError("Resume requires the same model configuration and steps per epoch")  # noqa: TRY003
            teacher.load_state_dict(extra["teacher"])
            center.copy_(extra["center"])
            start_epoch, step = checkpoint["epoch"] + 1, checkpoint["global_step"]
            del checkpoint, extra

        steps, warmup = cfg.epochs * len(loader), cfg.warmup_epochs * len(loader)
        for epoch in range(start_epoch, cfg.epochs):
            loader.sampler.set_epoch(epoch)
            # Derive each rank's augmentation/drop-path RNG at epoch boundaries, including after a resume.
            torch.manual_seed(self.seed + epoch * accelerator.world_size + accelerator.rank)
            for crops, _ in loader:
                crops = [crop.to(accelerator.device, non_blocking=True) for crop in crops]
                lr = (
                    base_lr * step / max(1, warmup - 1)
                    if step < warmup
                    else _cosine(base_lr, cfg.min_lr, step - warmup, steps - warmup)
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.param_groups[0]["weight_decay"] = _cosine(
                    cfg.weight_decay, cfg.final_weight_decay, step, steps
                )
                targets = teacher(crops[:2])
                loss = dino_loss(model(crops), targets, center, len(crops), cfg.student_temp, cfg.teacher_temp)
                optimizer.zero_grad(set_to_none=True)
                accelerator.backward(loss)
                accelerator.optimizer_step(optimizer)
                update_ema(teacher, student, _cosine(cfg.teacher_momentum, 1.0, step, steps))
                center.lerp_(
                    accelerator.reduce(targets.mean(dim=0, keepdim=True), reduction="mean"), 1 - cfg.center_momentum
                )
                step += 1
                if step % 10 == 0 or step % len(loader) == 0:
                    mean_loss = accelerator.reduce(loss.detach(), reduction="mean").item()
                    if not math.isfinite(mean_loss):
                        message = f"Non-finite DINO loss at epoch {epoch + 1}, step {step}: {mean_loss}"
                        raise FloatingPointError(message)
                    logger.info(f"Epoch {epoch + 1}/{cfg.epochs}, step {step}, DINO loss {mean_loss:.5f}, lr {lr:.6g}")
            if accelerator.is_main_process and ((epoch + 1) % cfg.save_every == 0 or epoch + 1 == cfg.epochs):
                self.checkpoint_cfg.save_checkpoint(
                    run_dir=self.get_run_dir(),
                    name=self.checkpoint_cfg.last_ckpt_name,
                    model=student,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=step,
                    exp_name=self.exp_name,
                    exp_class=self.exp_class,
                    extra_state={
                        "model_cfg": asdict(self.model_cfg),
                        "steps_per_epoch": len(loader),
                        "teacher": teacher.state_dict(),
                        "center": center,
                    },
                )

    def _evaluation_inputs(self, accelerator, *, feature_bank=False):
        if not self.resume_from:
            raise ValueError(f"{self.mode} requires a pretraining checkpoint in resume_from")  # noqa: TRY003
        checkpoint = self.checkpoint_cfg.load_checkpoint(self.resume_from, map_location="cpu")
        extra = checkpoint["extra_state"]
        model_cfg = self.ModelCfg(**extra["model_cfg"])
        backbone = model_cfg.build_backbone()
        backbone.load_state_dict(
            {
                name.removeprefix("backbone."): value
                for name, value in extra["teacher"].items()
                if name.startswith("backbone.")
            }
        )
        del extra, checkpoint
        backbone.to(accelerator.device).eval().requires_grad_(False)
        batch_size = self.probe_cfg.batch_size_per_device
        train = self.dataloader_cfg.build_loader(
            accelerator, model_cfg, "train", batch_size, self.seed, feature_bank=feature_bank, redis_cfg=self.redis_cfg
        )
        val = self.dataloader_cfg.build_loader(
            accelerator, model_cfg, "val", batch_size, self.seed, redis_cfg=self.redis_cfg
        )
        if val.dataset.class_to_idx != train.dataset.class_to_idx:
            raise ValueError("Evaluation requires matching train/val class directories")  # noqa: TRY003
        return backbone, model_cfg, train, val

    @torch.no_grad()
    def knn_eval(self, accelerator, logger) -> None:
        backbone, model_cfg, train, val = self._evaluation_inputs(accelerator, feature_bank=True)
        n = len(train.dataset)
        bank = torch.empty(n, model_cfg.embed_dim, device=accelerator.device)
        labels = torch.tensor(train.dataset.targets, device=accelerator.device)
        offset = 0
        for images, _ in train:
            features = F.normalize(backbone(images.to(accelerator.device)), dim=1)
            gathered = accelerator.gather(features).reshape(accelerator.world_size, len(images), -1)
            # The non-shuffled sampler interleaves ranks and pads the tail to equal lengths.
            ordered = gathered.transpose(0, 1).reshape(-1, model_cfg.embed_dim)
            count = min(len(ordered), n - offset)
            bank[offset : offset + count].copy_(ordered[:count])
            offset += count

        k = min(20, n)
        counts = torch.zeros(2, dtype=torch.long, device=accelerator.device)
        for images, targets in val:
            features = F.normalize(backbone(images.to(accelerator.device)), dim=1)
            similarities, neighbors = (features @ bank.T).topk(k)
            votes = features.new_zeros(len(images), len(train.dataset.classes))
            votes.scatter_add_(1, labels[neighbors], (similarities / 0.07).exp())
            counts[0] += (votes.argmax(dim=1) == targets.to(accelerator.device)).sum()
            counts[1] += len(images)
        correct, seen = accelerator.reduce(counts).tolist()
        logger.info(f"Weighted {k}-NN (T=0.07): top-1 {correct / seen:.2%} ({correct}/{seen}; bank {n})")

    def linear_eval(self, accelerator: AcceleratorProtocol, logger) -> None:
        cfg = self.probe_cfg
        if min(cfg.epochs, cfg.n_last_blocks) < 1:
            raise ValueError("probe_cfg.epochs and n_last_blocks must be positive")  # noqa: TRY003
        backbone, model_cfg, train, val = self._evaluation_inputs(accelerator)
        n_blocks = min(cfg.n_last_blocks, model_cfg.depth)
        classifier = nn.Linear(n_blocks * model_cfg.embed_dim, len(train.dataset.classes)).to(accelerator.device)
        nn.init.normal_(classifier.weight, std=0.01)
        nn.init.zeros_(classifier.bias)
        model, optimizer = accelerator.prepare(classifier, cfg.build_optimizer(classifier, accelerator.world_size))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)
        best = -1.0
        for epoch in range(cfg.epochs):
            train.sampler.set_epoch(epoch)
            torch.manual_seed(self.seed + epoch * accelerator.world_size + accelerator.rank)
            for images, labels in train:
                features = backbone(images.to(accelerator.device), n_blocks)
                loss = F.cross_entropy(model(features), labels.to(accelerator.device))
                optimizer.zero_grad(set_to_none=True)
                accelerator.backward(loss)
                accelerator.optimizer_step(optimizer)
            scheduler.step()
            with torch.no_grad():
                counts = torch.zeros(3, dtype=torch.long, device=accelerator.device)
                for images, labels in val:
                    logits = classifier(backbone(images.to(accelerator.device), n_blocks))
                    matches = logits.topk(min(5, logits.shape[1])).indices == labels.to(accelerator.device)[:, None]
                    counts[0] += matches[:, 0].sum()
                    counts[1] += matches.any(dim=1).sum()
                    counts[2] += len(labels)
                top1, top5, seen = accelerator.reduce(counts).tolist()
            accuracy = top1 / seen
            logger.info(
                f"Linear probe {epoch + 1}/{cfg.epochs}: top-1 {accuracy:.2%}, top-5 {top5 / seen:.2%} ({seen} images)"
            )
            if accuracy > best and accelerator.is_main_process:
                best = accuracy
                self.checkpoint_cfg.save_checkpoint(
                    run_dir=str(Path(self.get_run_dir()) / "linear_probe"),
                    name=self.checkpoint_cfg.best_ckpt_name,
                    model=classifier,
                    epoch=epoch,
                    global_step=(epoch + 1) * len(train),
                    best_metric=best,
                    exp_name=self.exp_name,
                    exp_class=self.exp_class,
                    extra_state={
                        "pretrained_from": str(Path(self.resume_from).resolve()),
                        "classes": train.dataset.classes,
                        "n_last_blocks": n_blocks,
                    },
                )


if __name__ == "__main__":
    store_and_run_exp(Exp)
