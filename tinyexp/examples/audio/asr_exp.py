"""How can a recognizer tell one long word from two repetitions without word timestamps?

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.audio.asr_exp mode=help
    python -m tinyexp.examples.audio.asr_exp
    python -m tinyexp.examples.audio.asr_exp mode=eval
    python -m tinyexp.examples.audio.asr_exp data_cfg.train_size=3 exp_name=three
Env   : First run caches OpenSLR YesNo (4.5 MiB) under ~/.cache/tinyexp/.
        Set data_cfg.root to an extracted waves_yesno directory to run offline.
Needs : tinyexp[pytorch], one CPU process. No audio backend required.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,transcripts.csv,sample.wav,path.png}.
        Eval loads last.ckpt or resume_from and decodes the same 30 held-out utterances.
"""

import csv
import os
import random
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.examples.audio.speech_commands_exp import LogMel, read_audio
from tinyexp.exceptions import UnknownExperimentModeError

URL = "https://www.openslr.org/resources/1/waves_yesno.tar.gz"
SHA256 = "c3f49e0cca421f96b75b41640749167b52118f232498667ca7a5f9416aef8e73"
WORDS = ("blank", "no", "yes")
RATE = 8000
WINDOW = 21
STRIDE = 4


def download(root: Path) -> None:
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        archive = Path(tmp) / "waves_yesno.tar.gz"
        torch.hub.download_url_to_file(URL, str(archive), hash_prefix=SHA256)
        folder = Path(tmp) / "waves_yesno"
        folder.mkdir()
        with tarfile.open(archive, "r|gz") as files:
            for member in files:
                path = Path(member.name)
                if member.isfile() and path.suffix == ".wav":
                    (folder / path.name).write_bytes(files.extractfile(member).read())
        folder.rename(root)


def load_batch(paths: list[Path]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mel = LogMel(RATE)
    # Normalize before padding. Only windows entirely inside the recording count for CTC.
    features = [mel(read_audio(p, RATE)[None])[0].T for p in paths]
    lengths = torch.tensor([(len(x) - WINDOW) // STRIDE + 1 for x in features])
    # OpenSLR encodes no/yes as 0/1. Shift both IDs to leave 0 for the CTC blank.
    targets = torch.tensor([[int(bit) + 1 for bit in p.stem.split("_")] for p in paths])
    return pad_sequence(features, batch_first=True).transpose(1, 2), lengths, targets


def recognizer() -> nn.Sequential:
    model = nn.Sequential(nn.Conv1d(40, 64, WINDOW, stride=STRIDE), nn.ReLU(), nn.Conv1d(64, len(WORDS), 1))
    # Most frames need not emit a word. Favor blank at initialization.
    with torch.no_grad():
        model[-1].bias[0] = 2.0
    return model


def decode(path: torch.Tensor) -> list[int]:
    # A blank separates two occurrences of the same word: yes yes _ yes -> yes yes.
    return [token for token in path.unique_consecutive().tolist() if token != 0]


def word_errors(reference: list[int], prediction: list[int]) -> int:
    """Minimum deletions, insertions and substitutions between two word sequences."""
    previous = list(range(len(prediction) + 1))
    for i, word in enumerate(reference, 1):
        row = [i]
        for j, guess in enumerate(prediction, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (word != guess)))
        previous = row
    return previous[-1]


def text(tokens: list[int]) -> str:
    return " ".join(WORDS[token] for token in tokens)


def save_path(path: Path, scores: torch.Tensor) -> None:
    image = Image.new("RGB", (60 + 12 * len(scores), 158), "white")
    draw = ImageDraw.Draw(image)
    ink = "#1c3351"
    draw.text((10, 8), "CTC probabilities   /   One column every 80 ms", fill=ink)
    colors = [(94, 113, 139), (197, 83, 28), (0, 124, 115)]
    for i, word in enumerate(WORDS):
        y = 32 + 28 * i
        draw.text((10, y + 6), word, fill=ink)
        for t, prob in enumerate(scores.softmax(1)[:, i].tolist()):
            x = 50 + 12 * t
            fill = tuple(round(245 + (c - 245) * prob) for c in colors[i])
            draw.rectangle((x, y, x + 10, y + 25), fill=fill)
    previous = 0
    for t, token in enumerate(scores.argmax(1).tolist()):
        if token and token != previous:
            x = 55 + 12 * t
            draw.line((x, 116, x, 124), fill=colors[token])
            draw.text((x, 135), WORDS[token], anchor="mm", fill=colors[token])
        previous = token
    image.save(path)


@torch.inference_mode()
def evaluate(model: nn.Module, paths: list[Path], run_dir: Path, logger) -> None:
    model.eval()
    features, lengths, targets = load_batch(paths)
    scores = model(features).transpose(1, 2)
    errors = wrong_order = exact = 0
    with (run_dir / "transcripts.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["recording", "reference", "prediction", "word_errors", "blank_removed_first"])
        for i, path in enumerate(paths):
            frames = scores[i, : lengths[i]]
            best = frames.argmax(1)
            reference = targets[i].tolist()
            prediction = decode(best)
            # Negative control: changing only the order of the two decoding operations loses repeats.
            collapsed = decode(best[best != 0])
            edits = word_errors(reference, prediction)
            errors += edits
            wrong_order += word_errors(reference, collapsed)
            exact += edits == 0
            writer.writerow([path.name, text(reference), text(prediction), edits, text(collapsed)])
            if i == 0:
                logger.info(f"Reference | {text(reference)}")
                logger.info(f"Predicted | {text(prediction)}")
                logger.info(f"Blank removed first | {text(collapsed)}")
                (run_dir / "sample.wav").write_bytes(path.read_bytes())
                save_path(run_dir / "path.png", frames)
    words = targets.numel()
    logger.info(f"CTC | WER {errors}/{words} ({errors / words:.2%}) | exact {exact}/{len(paths)}")
    logger.info(f"Blank removed first | WER {wrong_order}/{words} ({wrong_order / words:.2%})")


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    seed: int = 42

    @dataclass
    class DataCfg:
        root: str = ""
        train_size: int = 30

        def split(self) -> tuple[list[Path], list[Path]]:
            if not 1 <= self.train_size <= 30:
                raise ValueError("Use data_cfg.train_size between 1 and 30")  # noqa: TRY003
            root = Path(self.root).expanduser() if self.root else Path.home() / ".cache" / "tinyexp" / "waves_yesno"
            if not self.root and not root.exists():
                download(root)
            paths = sorted(root.glob("_".join(["[01]"] * 8) + ".wav"))
            if len(paths) != 60:
                raise ValueError(f"Expected 60 YesNo recordings in {root}")  # noqa: TRY003
            # Filenames encode labels. Shuffle once, independently of the training seed.
            random.Random(42).shuffle(paths)  # noqa: S311
            return paths[: self.train_size], paths[30:]

    data_cfg: DataCfg = field(default_factory=DataCfg)

    @dataclass
    class TrainCfg:
        steps: int = 100
        lr: float = 0.003

        def build_optimizer(self, model: nn.Module) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def train(self, model: nn.Module, paths: list[Path], logger) -> None:
        features, lengths, targets = load_batch(paths)
        target_lengths = torch.full((len(paths),), targets.shape[1])
        optimizer = self.train_cfg.build_optimizer(model)
        steps = self.train_cfg.steps
        for step in range(1, steps + 1):
            log_probs = model(features).log_softmax(1).permute(2, 0, 1)
            loss = F.ctc_loss(log_probs, targets, lengths, target_lengths)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 20 == 0 or step == steps:
                logger.info(f"Step {step}/{steps} | CTC loss {loss.item():.4f}")
        self.checkpoint_cfg.save_checkpoint(
            run_dir=self.get_run_dir(),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=model,
            global_step=steps,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
        )

    def run(self) -> None:
        if self.mode not in ("train", "eval"):
            raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("YesNo uses one process with launcher=mp")  # noqa: TRY003
        if self.mode == "train" and self.resume_from:
            raise ValueError("Use mode=eval to load an ASR checkpoint")  # noqa: TRY003
        if self.train_cfg.steps < 1:
            raise ValueError("Use at least one training step")  # noqa: TRY003
        if "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(2)
        torch.manual_seed(self.seed)
        model = recognizer()
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        if self.mode == "eval":
            path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
            self.checkpoint_cfg.load_checkpoint(path, model=model, map_location="cpu")
        train, test = self.data_cfg.split()
        if self.mode == "train":
            self.print_cfg(logger, show_overrided=False)
            self.train(model, train, logger)
        evaluate(model, test, run_dir, logger)


if __name__ == "__main__":
    store_and_run_exp(Exp)
