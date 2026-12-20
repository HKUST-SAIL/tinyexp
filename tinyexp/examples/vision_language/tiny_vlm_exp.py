"""Does a tiny language model look at the image when answering a question?

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.vision_language.tiny_vlm_exp mode=help
    python -m tinyexp.examples.vision_language.tiny_vlm_exp
    python -m tinyexp.examples.vision_language.tiny_vlm_exp mode=eval
    python -m tinyexp.examples.vision_language.tiny_vlm_exp train_cfg.steps=100 exp_name=vlm_short
    python -m tinyexp.examples.vision_language.tiny_vlm_exp accelerator_cfg.accelerator=ddp exp_name=vlm_gpu
Env   : Offline. Train on 24 color-shape pairs and generate answers for all 30, including six unseen pairs.
Needs : tinyexp[pytorch], one process (launcher=mp) on CPU or one CUDA GPU.
Out   : <output_root>/<exp_name>/{log.txt,predictions.png,last.ckpt}. Eval reads last.ckpt or resume_from.
"""

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.utils import optional_imports

with optional_imports("pytorch", "torch", "PIL"):
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw
    from torch import nn

    from tinyexp.examples.language_models.tiny_gpt_exp import Block
    from tinyexp.examples.vision_language import clip_exp as clip
    from tinyexp.tiny_engine.accelerator import AcceleratorProtocol

QUESTIONS = ("What color is it?", "What shape is it?", "Describe the whole image.")
# Keep CLIP's color and shape IDs. All three prompts have four words, so only answers need padding.
WORDS = (*clip.COLORS, *clip.SHAPES, *dict.fromkeys(" ".join(QUESTIONS).split()), "<eos>", "<pad>")
EOS, PAD = WORDS.index("<eos>"), WORDS.index("<pad>")
PROMPTS = torch.tensor([[WORDS.index(word) for word in q.split()] for q in QUESTIONS])


def answers(pairs: torch.Tensor) -> torch.Tensor:
    """One row per image, with color, shape and caption answers in prompt order."""
    color, shape = pairs.T
    eos = torch.full_like(color, EOS)
    pad = torch.full_like(color, PAD)
    rows = ((color, eos, pad), (shape, eos, pad), (color, shape, eos))
    return torch.stack([torch.stack(row, dim=1) for row in rows], dim=1)


class TinyVLM(nn.Module):
    def __init__(self, width: int, heads: int, layers: int):
        super().__init__()
        if min(width, heads, layers) < 1 or width % heads:
            raise ValueError("Use positive dimensions and a width divisible by heads")  # noqa: TRY003
        self.vision = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.projector = nn.Linear(64, width)
        self.token = nn.Embedding(len(WORDS), width)
        # Four image patches, four question words and at most two previous answer words.
        self.position = nn.Parameter(torch.randn(4 + PROMPTS.size(1) + 2, width) * 0.02)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(WORDS)))

    def forward(self, images: Optional[torch.Tensor], text: torch.Tensor) -> torch.Tensor:
        # Each question gets its own causal sequence but shares the same image features.
        batch, questions, length = text.shape
        x = self.token(text.flatten(0, 1)) + self.position[4 : 4 + length]
        if images is not None:
            patches = self.vision(images).flatten(2).transpose(1, 2)
            visual = self.projector(patches) + self.position[:4]
            x = torch.cat([visual.repeat_interleave(questions, dim=0), x], dim=1)
        logits = self.head(self.blocks(x)[:, -length:])
        return logits.view(batch, questions, length, -1)


def answer_loss(model: TinyVLM, images: torch.Tensor, prompts: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # The final question word predicts the first answer word. Never score the prefix or padding.
    text = torch.cat([prompts, targets[:, :, :-1]], dim=-1)
    logits = model(images, text)[:, :, prompts.size(-1) - 1 :]
    return F.cross_entropy(logits.flatten(0, 2), targets.flatten(), ignore_index=PAD)


@torch.no_grad()
def generate(model: TinyVLM, images: Optional[torch.Tensor], prompts: torch.Tensor) -> torch.Tensor:
    """Greedy decoding with independent stopping for each question."""
    text = prompts
    done = torch.zeros_like(prompts[:, :, 0], dtype=torch.bool)
    for _ in range(3):
        word = model(images, text)[:, :, -1].argmax(-1).masked_fill(done, PAD)
        done |= word == EOS
        text = torch.cat([text, word.unsqueeze(-1)], dim=-1)
    return text[:, :, prompts.size(-1) :]


def save_predictions(path: Path, images: torch.Tensor, predictions: torch.Tensor, order: torch.Tensor) -> None:
    """Show the first example of every held-out combination, including mistakes."""

    def decode(ids: torch.Tensor) -> str:
        words = [WORDS[i] for i in ids.tolist()]
        return " ".join(words).split("<eos>")[0].strip() or "(empty)"

    canvas = Image.new("RGB", (1040, 556), "white")
    draw = ImageDraw.Draw(canvas)
    ink = "#19334b"
    draw.text((20, 14), "TinyVLM   /   Three questions about the same image", ink, font_size=22)
    columns = (20, 102, 278, 413, 550, 730, 835)
    for x, label in zip(
        columns, ("Image", "Expected", "Color?", "Shape?", "Description", "Shuffled", "New description")
    ):
        draw.text((x, 59), label, ink, font_size=16)
    targets = answers(clip.tokenize(clip.CAPTIONS))
    for row, caption in enumerate(sorted(clip.HELD_OUT)):
        i = clip.CAPTIONS.index(caption)
        y = 90 + row * 75
        other = order[i].item()
        for x, index in ((16, i), (730, other)):
            pixels = (images[index].permute(1, 2, 0) * 255).round().byte().numpy()
            canvas.paste(Image.fromarray(pixels).resize((60, 60)), (x, y))
        draw.text((columns[1], y + 20), caption, ink, font_size=17)
        for j, prediction in enumerate(predictions[i]):
            color = "#007955" if torch.equal(prediction, targets[i, j]) else "#b13528"
            draw.text((columns[j + 2], y + 20), decode(prediction), color, font_size=17)
        draw.text((columns[-1], y + 20), decode(predictions[other, 2]), ink, font_size=17)
    canvas.save(path)


@torch.no_grad()
def evaluate(model: TinyVLM, device: torch.device, path: Path, logger) -> None:
    model.eval()
    pairs = clip.tokenize(clip.CAPTIONS)
    rng = torch.Generator().manual_seed(2026)
    images = torch.cat([clip.draw_batch(pairs, rng) for _ in range(32)])
    prompts = PROMPTS.to(device)
    predictions = torch.cat(
        [generate(model, batch.to(device), prompts.expand(len(batch), -1, -1)).cpu() for batch in images.split(60)]
    )
    # All images get identical prompts. Reordering their answers is equivalent to shuffling the images.
    order = torch.randperm(len(images), generator=rng)
    blank = generate(model, torch.ones_like(images[:1], device=device), prompts[None]).cpu()
    text_only = generate(model, None, prompts[None]).cpu()
    save_predictions(path, images, predictions, order)
    targets = answers(pairs).repeat(32, 1, 1)
    held_out = torch.tensor([caption in clip.HELD_OUT for caption in clip.CAPTIONS]).repeat(32)
    logger.info(f"Exact match | {len(images)} images | {path}")
    for group, mask in (("seen", ~held_out), ("held out", held_out)):
        for name, output in (
            ("matched", predictions),
            ("shuffled", predictions[order]),
            ("blank", blank),
            ("text only", text_only),
        ):
            hits = (output == targets).all(dim=-1)
            color, shape, caption = hits[mask].float().mean(dim=0).tolist()
            logger.info(f"{group:8} | {name:9} | color {color:6.1%} | shape {shape:6.1%} | caption {caption:6.1%}")


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    seed: int = 42
    accelerator_cfg: clip.Exp.AcceleratorCfg = field(default_factory=clip.Exp.AcceleratorCfg)

    @dataclass
    class ModelCfg:
        width: int = 64
        heads: int = 4
        layers: int = 2

        def build_model(self) -> TinyVLM:
            return TinyVLM(self.width, self.heads, self.layers)

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class TrainCfg:
        steps: int = 1000
        lr: float = 0.003

        def build_optimizer(self, model: TinyVLM) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("TinyVLM uses one process with launcher=mp")  # noqa: TRY003
        accelerator = self.accelerator_cfg.build_accelerator()
        try:
            self._run(accelerator)
        finally:
            accelerator.destroy()

    def _run(self, accelerator: AcceleratorProtocol) -> None:
        device = accelerator.device
        if device.type == "cpu" and "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(2)
        torch.manual_seed(self.seed)
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        if self.mode == "train":
            if self.resume_from:
                raise ValueError("Use mode=eval to load a TinyVLM checkpoint")  # noqa: TRY003
            self.print_cfg(logger, show_overrided=False)
            model = self.train(accelerator, logger)
        elif self.mode == "eval":
            path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
            if not Path(path).is_file():
                message = (
                    f"No model at {path}. Train first with python -m tinyexp.examples.vision_language.tiny_vlm_exp"
                )
                raise FileNotFoundError(message)
            checkpoint = self.checkpoint_cfg.load_checkpoint(path, map_location="cpu")
            self.model_cfg = self.ModelCfg(**checkpoint["extra_state"]["model_cfg"])
            model = self.model_cfg.build_model()
            model.load_state_dict(checkpoint["model_state_dict"])
            model = accelerator.prepare_model(model)
            logger.info(f"Loaded step {checkpoint['global_step']} from {path}")
        else:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))
        evaluate(model, device, run_dir / "predictions.png", logger)

    def train(self, accelerator: AcceleratorProtocol, logger) -> TinyVLM:
        cfg = self.train_cfg
        if cfg.steps < 1:
            raise ValueError("train_cfg.steps must be positive")  # noqa: TRY003
        model = self.model_cfg.build_model()
        logger.info(f"TinyVLM | {sum(p.numel() for p in model.parameters()):,} parameters | {accelerator.device}")
        model, optimizer = accelerator.prepare(model, cfg.build_optimizer(model))
        pairs = clip.tokenize(clip.TRAIN_CAPTIONS)
        prompts = PROMPTS.to(accelerator.device).expand(len(pairs), -1, -1)
        targets = answers(pairs).to(accelerator.device)
        rng = torch.Generator().manual_seed(self.seed)
        for step in range(1, cfg.steps + 1):
            images = clip.draw_batch(pairs, rng).to(accelerator.device)
            loss = answer_loss(model, images, prompts, targets)
            optimizer.zero_grad()
            accelerator.backward(loss)
            accelerator.optimizer_step(optimizer)
            if step == 1 or step % 100 == 0 or step == cfg.steps:
                logger.info(f"Step {step} | answer loss {loss.item():.4f}")
        self.checkpoint_cfg.save_checkpoint(
            run_dir=self.get_run_dir(),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=accelerator.unwrap_model(model),
            global_step=cfg.steps,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
            extra_state={"model_cfg": asdict(self.model_cfg)},
        )
        return model


if __name__ == "__main__":
    store_and_run_exp(Exp)
