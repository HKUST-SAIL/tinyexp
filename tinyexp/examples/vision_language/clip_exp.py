"""Can a small CLIP model retrieve a blue triangle without seeing that combination in training?

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.vision_language.clip_exp mode=help
    python -m tinyexp.examples.vision_language.clip_exp
    python -m tinyexp.examples.vision_language.clip_exp mode=eval
    python -m tinyexp.examples.vision_language.clip_exp train_cfg.steps=50 exp_name=clip_short
    python -m tinyexp.examples.vision_language.clip_exp accelerator_cfg.accelerator=ddp exp_name=clip_gpu
Env   : Offline. Train on 24 color-shape pairs. Test both retrieval directions among all 30 pairs.
Needs : tinyexp[pytorch], one process (launcher=mp) on CPU or one CUDA GPU.
Out   : <output_root>/<exp_name>/{log.txt,retrieval.png,last.ckpt}. Eval reads last.ckpt or resume_from.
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

COLORS = {
    "blue": (38, 101, 224),
    "red": (224, 48, 61),
    "green": (17, 158, 91),
    "orange": (255, 143, 20),
    "purple": (146, 64, 204),
    "yellow": (244, 211, 28),
}
SHAPES = ("triangle", "circle", "square", "diamond", "cross")
CAPTIONS = [f"{color} {shape}" for color in COLORS for shape in SHAPES]
HELD_OUT = {"blue triangle", "red circle", "green square", "orange diamond", "purple cross", "yellow triangle"}
TRAIN_CAPTIONS = [caption for caption in CAPTIONS if caption not in HELD_OUT]


def tokenize(captions: list[str]) -> torch.Tensor:
    # Each caption has two word IDs. A new combination still uses two familiar words.
    vocab = {word: i for i, word in enumerate((*COLORS, *SHAPES))}
    return torch.tensor([[vocab[word] for word in caption.split()] for caption in captions])


def draw_batch(tokens: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Draw one 32x32 RGB image per caption with random position, size and brightness."""
    n = len(tokens)
    dx, dy, size, brightness = torch.rand(4, n, 1, 1, generator=rng)
    radius = 8 + 4 * size
    pixels = torch.arange(32) - 15.5
    x = (pixels - (dx - 0.5) * 6).abs() / radius
    y = (pixels[:, None] - (dy - 0.5) * 6) / radius
    # Keep the masks in SHAPES order. Coordinates are relative to the center and radius.
    masks = [
        (2 * x <= 1 + y) & (y <= 1),
        x.square() + y.square() <= 1,
        (x <= 1) & (y.abs() <= 1),
        x + y.abs() <= 1,
        ((x <= 0.35) & (y.abs() <= 1)) | ((x <= 1) & (y.abs() <= 0.35)),
    ]
    mask = torch.stack(masks)[tokens[:, 1] - len(COLORS), torch.arange(n)]
    rgb = torch.tensor(list(COLORS.values()))[tokens[:, 0]] / 255
    ink = rgb[:, :, None, None] * (0.8 + 0.2 * brightness[:, None])
    return torch.where(mask[:, None], ink, 1.0)


class TinyCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
        )
        self.words = nn.Embedding(len(COLORS) + len(SHAPES), 32)

    def forward(self, images: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        # Rows are images, columns are captions. Unit vectors make each dot product a cosine similarity.
        image = F.normalize(self.image(images), dim=-1)
        text = F.normalize(self.words(tokens).mean(dim=1), dim=-1)
        return image @ text.T


def contrastive_loss(similarity: torch.Tensor) -> torch.Tensor:
    logits = similarity / 0.07
    matches = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, matches) + F.cross_entropy(logits.T, matches)) / 2


def recall(scores: torch.Tensor, queries: torch.Tensor) -> tuple[float, float]:
    # Each gallery has one correct match per query. Filter queries only, never candidates.
    top5 = scores[:, queries, :].topk(5, dim=-1).indices
    hits = top5 == torch.arange(scores.size(-1))[queries, None]
    return hits[..., 0].float().mean().item(), hits.any(dim=-1).float().mean().item()


def save_retrieval(path: Path, images: torch.Tensor, scores: torch.Tensor) -> None:
    """Show all six held-out text queries and the similarity matrix for the first gallery."""
    canvas = Image.new("RGB", (1130, 586), "white")
    draw = ImageDraw.Draw(canvas)
    ink = "#19334b"
    draw.text((24, 18), "Held-out captions   /   Top 5 images", ink, font_size=23)
    draw.text((24, 52), "The frame marks the correct image. Scores are cosine similarities.", ink, font_size=15)
    pixels = (images.permute(0, 2, 3, 1) * 255).round().byte().numpy()
    for row, caption in enumerate(sorted(HELD_OUT)):
        query = CAPTIONS.index(caption)
        y = 92 + row * 81
        draw.text((24, y + 18), caption, ink, font_size=18)
        for rank, index in enumerate(scores[:, query].topk(5).indices.tolist()):
            x = 180 + rank * 79
            canvas.paste(Image.fromarray(pixels[index]).resize((52, 52)), (x, y))
            if index == query:
                draw.rectangle((x - 2, y - 2, x + 53, y + 53), outline="#00836a", width=2)
            draw.text((x + 11, y + 56), f"{scores[index, query]:.2f}", ink, font_size=14)

    draw.text((617, 18), "Images x captions   /   30 x 30", ink, font_size=23)
    draw.text((617, 52), "Darker means higher positive similarity. Blocks group colors.", ink, font_size=15)
    for i, values in enumerate(scores.tolist()):
        for j, value in enumerate(values):
            x, y = 617 + j * 16, 88 + i * 16
            shade = int(220 * max(0, value))
            draw.rectangle((x, y, x + 14, y + 14), fill=(241 - shade, 246 - shade // 2, 250 - shade // 2))
        if i % len(SHAPES) == 0:
            color = tuple(COLORS.values())[i // len(SHAPES)]
            draw.rectangle((607, 88 + i * 16, 612, 165 + i * 16), fill=color)
            draw.rectangle((617 + i * 16, 78, 694 + i * 16, 83), fill=color)
    canvas.save(path)


@torch.no_grad()
def evaluate(model: TinyCLIP, device: torch.device, run_dir: Path, logger) -> None:
    model.eval()
    tokens = tokenize(CAPTIONS)
    text = tokens.to(device)
    held_out = torch.tensor([caption in HELD_OUT for caption in CAPTIONS])
    rng = torch.Generator().manual_seed(2026)
    galleries = []
    for _ in range(32):
        images = draw_batch(tokens, rng)
        scores = model(images.to(device), text).cpu()
        if not galleries:
            save_retrieval(run_dir / "retrieval.png", images, scores)
            logger.info("First gallery | held-out image -> top 5 captions (cosine similarity)")
            for caption in sorted(HELD_OUT):
                row = scores[CAPTIONS.index(caption)]
                top5 = row.topk(5).indices.tolist()
                guesses = ", ".join(f"{CAPTIONS[i]} {row[i]:.2f}" for i in top5)
                logger.info(f"{caption} -> {guesses}")
        galleries.append(scores)

    scores = torch.stack(galleries)
    logger.info(f"{len(galleries)} galleries, {len(CAPTIONS)} candidates per query | {run_dir / 'retrieval.png'}")
    for direction, matrix in (("image -> text", scores), ("text -> image", scores.transpose(1, 2))):
        for group, queries in (("seen", ~held_out), ("held out", held_out)):
            top1, top5 = recall(matrix, queries)
            logger.info(f"{direction} | {group:8} | R@1 {top1:6.1%} | R@5 {top5:6.1%}")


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
    class TrainCfg:
        steps: int = 400
        lr: float = 0.003

        def build_optimizer(self, model: TinyCLIP) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("CLIP uses one process with launcher=mp")  # noqa: TRY003
        accelerator = self.accelerator_cfg.build_accelerator()
        try:
            self._run(accelerator)
        finally:
            accelerator.destroy()

    def _run(self, accelerator: AcceleratorProtocol) -> None:
        device = accelerator.device
        if device.type == "cpu" and "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(2)
        if device.type == "cuda":
            torch.backends.cudnn.deterministic = True
        torch.manual_seed(self.seed)
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        model = accelerator.prepare_model(TinyCLIP())
        if self.mode == "train":
            self.print_cfg(logger, show_overrided=False)
            self.train(accelerator, model, logger)
        elif self.mode == "eval":
            path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
            if not Path(path).is_file():
                message = f"No model at {path}. Train first with python -m tinyexp.examples.vision_language.clip_exp"
                raise FileNotFoundError(message)
            checkpoint = self.checkpoint_cfg.load_checkpoint(
                path, model=accelerator.unwrap_model(model), map_location=device
            )
            logger.info(f"Loaded step {checkpoint['global_step']} from {path} on {device}")
        else:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))
        evaluate(model, device, run_dir, logger)

    def train(self, accelerator: AcceleratorProtocol, model: TinyCLIP, logger) -> None:
        cfg = self.train_cfg
        if self.resume_from:
            raise ValueError("Use mode=eval to load a CLIP checkpoint")  # noqa: TRY003
        if cfg.steps < 1:
            raise ValueError("train_cfg.steps must be positive")  # noqa: TRY003
        optimizer = accelerator.prepare_optimizer(cfg.build_optimizer(model))
        # One image per caption keeps other correct matches out of the negatives.
        tokens = tokenize(TRAIN_CAPTIONS)
        text = tokens.to(accelerator.device)
        rng = torch.Generator().manual_seed(self.seed)
        for step in range(1, cfg.steps + 1):
            images = draw_batch(tokens, rng).to(accelerator.device)
            loss = contrastive_loss(model(images, text))
            optimizer.zero_grad()
            accelerator.backward(loss)
            accelerator.optimizer_step(optimizer)
            if step == 1 or step % 100 == 0 or step == cfg.steps:
                logger.info(f"Step {step} | contrastive loss {loss.item():.4f}")
        self.checkpoint_cfg.save_checkpoint(
            run_dir=self.get_run_dir(),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=accelerator.unwrap_model(model),
            global_step=cfg.steps,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
        )


if __name__ == "__main__":
    store_and_run_exp(Exp)
