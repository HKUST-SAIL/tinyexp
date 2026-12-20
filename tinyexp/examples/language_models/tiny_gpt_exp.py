"""Train a character GPT on Alice's Adventures in Wonderland and compare 8 vs 64 characters of context.

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.language_models.tiny_gpt_exp mode=help
    python -m tinyexp.examples.language_models.tiny_gpt_exp
    python -m tinyexp.examples.language_models.tiny_gpt_exp mode=eval short_context=2 'prompt="The Queen "'
    python -m tinyexp.examples.language_models.tiny_gpt_exp accelerator_cfg.accelerator=ddp exp_name=gpt_gpu
Env   : Offline. Train on chapters I-XI and test on XII. Eval reads last.ckpt or resume_from.
        To resume training, set resume_from and increase train_cfg.steps (total updates).
Needs : tinyexp[pytorch], one process (launcher=mp) on CPU or one CUDA GPU.
Out   : <output_root>/<exp_name>/log.txt records samples and scores. Training also saves last.ckpt.
"""

import math
import os
from dataclasses import asdict, dataclass, field
from importlib.resources import files
from pathlib import Path

from hydra.core.hydra_config import HydraConfig

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownAcceleratorTypeError, UnknownExperimentModeError
from tinyexp.utils import optional_imports

with optional_imports("pytorch", "torch"):
    import torch
    import torch.nn.functional as F
    from torch import nn

    from tinyexp.tiny_engine import accelerator as backends
    from tinyexp.tiny_engine.accelerator import AcceleratorProtocol

CONTEXT = 64


def load_book() -> tuple[str, torch.Tensor, torch.Tensor]:
    # Public-domain text by Lewis Carroll, https://www.gutenberg.org/ebooks/11 (June 2025 edition).
    book = (files("tinyexp.examples") / "assets" / "tiny_gpt" / "alice.txt").read_text(encoding="utf-8")
    train, test = (" ".join(part.split()) for part in book.split("\nCHAPTER XII.\n"))
    alphabet = "".join(sorted(set(train)))
    ids = {char: i for i, char in enumerate(alphabet)}
    return alphabet, torch.tensor([ids[c] for c in train]), torch.tensor([ids[c] for c in test])


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(self.norm(x)).view(batch, length, 3, self.heads, width // self.heads)
        # Q, K and V each have shape [batch, heads, length, width per head]. Causality hides future answers.
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        x = x + self.projection(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(x)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, width: int, heads: int, layers: int):
        super().__init__()
        if min(width, heads, layers) < 1 or width % heads:
            raise ValueError("Use positive dimensions and a width divisible by heads")  # noqa: TRY003
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Parameter(torch.randn(CONTEXT, width) * 0.02)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))

    def forward(self, tokens: torch.Tensor, offset: int = 0) -> torch.Tensor:
        x = self.token(tokens) + self.position[offset : offset + tokens.size(1)]
        return self.head(self.blocks(x))

    def next_logits(self, history: torch.Tensor, context: int) -> torch.Tensor:
        # Cropping the prefix must preserve the position embeddings of the remaining characters.
        window = history[:, -context:]
        return self(window, history.size(1) - window.size(1))[:, -1]


@torch.no_grad()
def evaluate(model: TinyGPT, train: torch.Tensor, test: torch.Tensor, short_context: int) -> tuple[float, float, float]:
    """Score bigram, short and full context on the same next characters, in bits per character."""
    model.eval()
    # Add one count to every pair so unseen transitions have finite cost.
    size = model.token.num_embeddings
    pairs = train[:-1] * size + train[1:]
    counts = torch.bincount(pairs, minlength=size * size).view(size, size) + 1
    probabilities = counts / counts.sum(dim=1, keepdim=True)
    windows = test.unfold(0, CONTEXT + 1, 1)
    bigram = -probabilities[windows[:, -2], windows[:, -1]].log2().mean()

    def gpt_bpc(length: int) -> float:
        total = 0.0
        for batch in windows.split(128):
            logits = model.next_logits(batch[:, :-1], length)
            total += F.cross_entropy(logits, batch[:, -1], reduction="sum").item()
        return total / len(windows) / math.log(2)  # Convert natural logs to bits.

    return bigram.item(), gpt_bpc(short_context), gpt_bpc(CONTEXT)


@torch.no_grad()
def show_predictions(model: TinyGPT, alphabet: str, test: torch.Tensor, short_context: int) -> str:
    """Probe two fixed places in chapter XII, independent of which guesses the model gets right."""
    text = "".join(alphabet[i] for i in test.tolist())
    lines = ["Next character in chapter XII"]
    for prefix in ("looking hard at Alic", "forgetting in the fl"):
        index = text.index(prefix) + len(prefix)
        history = test[index - CONTEXT : index].unsqueeze(0)
        answer = text[index]
        lines.append(f"...{prefix}_  answer {answer!r}")
        for length in (short_context, CONTEXT):
            probs = model.next_logits(history, length)[0].softmax(-1)
            guess = alphabet[probs.argmax().item()]
            lines.append(f"  {length:2} chars  guess {guess!r}  P({answer!r}) = {probs[test[index]]:.2%}")
    return "\n".join(lines)


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    seed: int = 42
    short_context: int = 8
    prompt: str = "Alice was "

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
    class ModelCfg:
        width: int = 64
        heads: int = 4
        layers: int = 2

        def build_model(self, vocab_size: int) -> TinyGPT:
            return TinyGPT(vocab_size, self.width, self.heads, self.layers)

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class TrainCfg:
        steps: int = 1500
        batch_size: int = 32
        lr: float = 0.003

        def build_optimizer(self, model: TinyGPT) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    @torch.no_grad()
    def sample(self, model: TinyGPT, alphabet: str, context: int = CONTEXT) -> str:
        # Reset only the sampling stream so each comparison uses the same random draws.
        device = model.position.device
        rng = torch.Generator(device=device).manual_seed(self.seed)
        tokens = torch.tensor([[alphabet.index(c) for c in self.prompt]], device=device)
        for _ in range(120):
            logits = model.next_logits(tokens[:, -CONTEXT:], context)
            next_id = torch.multinomial((logits / 0.8).softmax(-1), 1, generator=rng)
            tokens = torch.cat((tokens, next_id), dim=1)
        return "".join(alphabet[i] for i in tokens[0].tolist())

    def load_checkpoint(self, path: Path) -> dict:
        if not path.is_file():
            message = (
                f"No trained model at {path}. Train first with python -m tinyexp.examples.language_models.tiny_gpt_exp "
                "or set resume_from to an existing last.ckpt."
            )
            raise FileNotFoundError(message)
        checkpoint = self.checkpoint_cfg.load_checkpoint(str(path), map_location="cpu")
        # TinyExp records changed values only. An explicit CLI value can also equal the default.
        overrides = HydraConfig.get().overrides.task if HydraConfig.initialized() else []
        keys = {arg.partition("=")[0].lstrip("+") for arg in overrides}
        saved = checkpoint["extra_state"]["model_cfg"]
        for name, value in asdict(self.model_cfg).items():
            explicit = f"model_cfg.{name}" in keys or value != getattr(self.ModelCfg, name)
            if explicit and value != saved[name]:
                message = f"Checkpoint requires model_cfg.{name}={saved[name]}. Remove model_cfg.{name}={value}."
                raise ValueError(message)
        self.model_cfg = self.ModelCfg(**saved)
        if "train_cfg.lr" not in keys and self.train_cfg.lr == self.TrainCfg.lr:
            self.train_cfg.lr = checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"]
        return checkpoint

    def validate(self, alphabet: str) -> None:
        unsupported = sorted(set(self.prompt) - set(alphabet))
        if not self.prompt or unsupported:
            reason = f"Unsupported characters {unsupported}" if unsupported else "Empty prompt"
            message = f"{reason}. Use letters from the book. Try 'prompt=\"Alice was \"' or 'prompt=\"The Queen \"'."
            raise ValueError(message)

        if not 1 <= self.short_context < CONTEXT:
            raise ValueError("short_context must be between 1 and 63")  # noqa: TRY003
        if self.mode not in ("train", "eval"):
            raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))

    def run(self) -> None:
        # Reject multiple workers before the accelerator can initialize a process group.
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("Tiny GPT uses one process with launcher=mp")  # noqa: TRY003
        accelerator = self.accelerator_cfg.build_accelerator()
        try:
            self._run(accelerator)
        finally:
            accelerator.destroy()

    def _run(self, accelerator: AcceleratorProtocol) -> None:
        alphabet, train, test = load_book()
        self.validate(alphabet)
        device = accelerator.device
        if device.type == "cpu" and "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(2)
        torch.manual_seed(self.seed)
        run_dir = self.get_run_dir()
        logger = self.logger_cfg.build_logger(save_dir=run_dir)
        checkpoint = None
        if self.mode == "eval" or self.resume_from:
            path = Path(self.resume_from) if self.resume_from else Path(run_dir) / self.checkpoint_cfg.last_ckpt_name
            checkpoint = self.load_checkpoint(path)
            logger.info(f"Loaded step {checkpoint['global_step']} from {path}")
        self.print_cfg(logger, show_overrided=False)
        model = self.model_cfg.build_model(len(alphabet))
        if checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        model = accelerator.prepare_model(model)
        parameters = sum(p.numel() for p in model.parameters())
        logger.info(f"Tiny GPT | {parameters:,} parameters | {device} | Train I-XI, test XII")
        train, test = train.to(device), test.to(device)
        if self.mode == "train":
            self.train(accelerator, model, alphabet, train, checkpoint, logger)

        bigram, short, full = evaluate(model, train, test, self.short_context)
        logger.info(show_predictions(model, alphabet, test, self.short_context))
        logger.info(
            f"Chapter XII | {len(test) - CONTEXT:,} targets | bits per character (lower is better)\n"
            f"Bigram: {bigram:.4f}   GPT ({self.short_context} chars): {short:.4f}   GPT ({CONTEXT} chars): {full:.4f}"
        )
        if self.mode == "eval":
            for length in (self.short_context, CONTEXT):
                logger.info(f"Up to {length} chars: {self.sample(model, alphabet, length)}")

    def train(
        self,
        accelerator: AcceleratorProtocol,
        model: TinyGPT,
        alphabet: str,
        train: torch.Tensor,
        checkpoint,
        logger,
    ) -> None:
        cfg = self.train_cfg
        optimizer = accelerator.prepare_optimizer(cfg.build_optimizer(model))
        scaler = None
        if self.accelerator_cfg.mixed_precision == "fp16" and isinstance(accelerator, backends.DDPAccelerator):
            scaler = accelerator._scaler
        rng = torch.Generator(device=accelerator.device).manual_seed(self.seed)
        start = 0
        if checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            optimizer.param_groups[0]["lr"] = cfg.lr
            if scaler is not None and "scaler_state_dict" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            rng.set_state(checkpoint["extra_state"]["sampler"])
            start = checkpoint["global_step"]
        if cfg.steps <= start or cfg.batch_size < 1:
            raise ValueError("Use a positive batch_size and more total steps than the checkpoint")  # noqa: TRY003
        logger.info(f"Step {start}: {self.sample(model, alphabet)}")
        windows = train.unfold(0, CONTEXT + 1, 1)
        for step in range(start + 1, cfg.steps + 1):
            indices = torch.randint(len(windows), (cfg.batch_size,), generator=rng, device=accelerator.device)
            batch = windows[indices]
            # Shift by one character. For 'Alice', the input is 'Alic' and the targets are 'lice'.
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
            optimizer.zero_grad()
            accelerator.backward(loss)
            accelerator.optimizer_step(optimizer)
            if step % 250 == 0 or step == cfg.steps:
                logger.info(f"Step {step}, batch loss {loss.item():.4f}")
            if step in ((start + cfg.steps) // 2, cfg.steps):
                logger.info(f"Step {step}: {self.sample(model, alphabet)}")
        self.checkpoint_cfg.save_checkpoint(
            run_dir=self.get_run_dir(),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=accelerator.unwrap_model(model),
            optimizer=optimizer,
            scaler=scaler,
            global_step=cfg.steps,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
            extra_state={"model_cfg": asdict(self.model_cfg), "sampler": rng.get_state()},
        )


if __name__ == "__main__":
    store_and_run_exp(Exp)
