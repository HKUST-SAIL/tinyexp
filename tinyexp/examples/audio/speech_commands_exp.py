"""Can a model recognize a spoken command over the sound of washing dishes?

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.audio.speech_commands_exp mode=help
    python -m tinyexp.examples.audio.speech_commands_exp
    python -m tinyexp.examples.audio.speech_commands_exp mode=eval
    python -m tinyexp.examples.audio.speech_commands_exp data_cfg.demo_data=false exp_name=augmented
    python -m tinyexp.examples.audio.speech_commands_exp data_cfg.demo_data=false train_cfg.add_noise=false exp_name=clean
Env   : First run caches the 1.2 MiB demo from Hugging Face (30 training and 20 test clips).
        Only data_cfg.demo_data=false downloads 2.43 GB. Set data_cfg.root to use extracted data offline.
        Default epochs: 80 for the single-batch demo, 8 for the larger experiment.
Needs : tinyexp[pytorch], one CPU process. No audio backend required.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,predictions.csv,confusion.png,*.wav}.
        Eval loads last.ckpt or resume_from and repeats the original and noisy tests.
"""

import csv
import os
import random
import tarfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError

WORDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
RATE = 16000
TEST_NOISE = "doing_the_dishes.wav"
DEMO_URL = (
    "https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/"
    "aa5c75fb72e018ff8635f154c9b4f9dcf7c87590/audio/speech_commands_demo.tar.gz"
)
DEMO_SHA256 = "27ac9e419f82aae8620517b773ce033032db103edbff2135f05b6469ba2352e2"
URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"


def prepare_data(root: Path, demo_data: bool) -> None:
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        url, digest = (DEMO_URL, DEMO_SHA256) if demo_data else (URL, SHA256)
        archive = Path(tmp) / "commands.tar.gz"
        torch.hub.download_url_to_file(url, str(archive), hash_prefix=digest)
        data = Path(tmp) / "commands"
        data.mkdir()
        with tarfile.open(archive, "r|gz") as files:
            for member in files:
                path = Path(member.name)
                if not member.isfile():
                    continue
                if (
                    len(path.parts) == 2
                    and path.parent.name in (*WORDS, "_background_noise_")
                    and path.suffix == ".wav"
                ):
                    (data / path.parent).mkdir(exist_ok=True)
                elif path.as_posix() not in ("testing_list.txt", "validation_list.txt", "LICENSE", "README.md"):
                    continue
                (data / path).write_bytes(files.extractfile(member).read())
        data.rename(root)


def read_audio(path: Path, rate: int = RATE) -> torch.Tensor:
    with wave.open(str(path), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, rate):
            raise ValueError(f"Expected mono 16-bit PCM at {rate} Hz in {path}")  # noqa: TRY003
        samples = bytearray(audio.readframes(audio.getnframes()))
    return torch.frombuffer(samples, dtype=torch.int16).float() / 32768


def mix(speech: torch.Tensor, noise: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    # Match RMS per clip, then scale the whole mixture to avoid clipping the saved audio.
    signal_rms = speech.square().mean(1, keepdim=True).sqrt()
    noise_rms = noise.square().mean(1, keepdim=True).sqrt().clamp_min(1e-8)
    mixed = speech + noise * (signal_rms / noise_rms) * 10 ** (-snr_db.reshape(-1, 1) / 20)
    return mixed / mixed.abs().amax(1, keepdim=True).clamp_min(1)


class LogMel(nn.Module):
    def __init__(self, rate: int = RATE):
        super().__init__()
        # 40 overlapping triangular filters, spaced uniformly on the mel scale.
        max_frequency = rate / 2
        edges = 700 * (torch.logspace(0, torch.log10(torch.tensor(1 + max_frequency / 700)), 42) - 1)
        frequencies = torch.linspace(0, max_frequency, 201)[:, None]
        slopes = (frequencies - edges[:-1]) / edges.diff()
        self.register_buffer("filters", torch.minimum(slopes[:, :-1], 1 - slopes[:, 1:]).clamp_min(0))
        self.register_buffer("window", torch.hann_window(400))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        spectrum = torch.stft(audio, 400, hop_length=160, window=self.window, center=False, return_complex=True)
        energy = self.filters.T @ spectrum.abs().square()
        features = energy.clamp_min(1e-8).log()
        return F.layer_norm(features, features.shape[1:])


def classifier() -> nn.Sequential:
    layers = [LogMel()]
    for inputs, outputs in ((40, 64), (64, 96), (96, 128)):
        layers.extend([nn.Conv1d(inputs, outputs, 5, padding=2), nn.BatchNorm1d(outputs), nn.ReLU(), nn.MaxPool1d(2)])
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, len(WORDS)))


def save_confusion(path: Path, labels: torch.Tensor, predictions: torch.Tensor) -> None:
    n = len(WORDS)
    counts = torch.bincount(labels * n + predictions, minlength=n * n).view(n, n)
    image = Image.new("RGB", (540, 466), "white")
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), "Washing dishes (+5 dB)    /    Rows: spoken    Columns: predicted", fill="#1c3351")
    for i, word in enumerate(WORDS):
        draw.text((92 + 46 * i, 52), word, anchor="mm", fill="#1c3351")
        draw.text((34, 85 + 38 * i), word, anchor="mm", fill="#1c3351")
        for j, count in enumerate(counts[i].tolist()):
            x, y = 92 + 46 * j, 85 + 38 * i
            fraction = count / max(1, counts[i].sum().item())
            color = (0, 124, 115) if i == j else (199, 74, 42)
            intensity = fraction**0.5
            fill = tuple(round(248 + (channel - 248) * intensity) for channel in color)
            draw.rectangle((x - 22, y - 18, x + 22, y + 18), fill=fill)
            draw.text((x, y), str(count), anchor="mm", fill="white" if intensity > 0.7 else "#1c3351")
    image.save(path)


@torch.inference_mode()
def evaluate(model: nn.Module, paths: list[Path], noise: torch.Tensor, run_dir: Path, logger) -> None:
    model.eval()
    # Keep the same background segment per recording across training seeds and both arms.
    generator = torch.Generator().manual_seed(10000)
    starts = torch.randint(len(noise) - RATE + 1, (len(paths),), generator=generator)
    labels = torch.tensor([WORDS.index(p.parent.name) for p in paths])
    results = []
    saved = set()
    with (run_dir / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["recording", "noise_start_sample", "word", "original", "noisy"])
        for start in range(0, len(paths), 64):
            batch = paths[start : start + 64]
            speech = load_clips(batch)
            background = torch.stack([noise[i : i + RATE] for i in starts[start : start + len(batch)]])
            noisy = mix(speech, background, torch.tensor(5.0))
            original, predicted = model(torch.cat((speech, noisy))).argmax(1).chunk(2)
            results.append(torch.stack((original, predicted)))
            for i, path in enumerate(batch):
                word = path.parent.name
                clean_word, noisy_word = WORDS[original[i]], WORDS[predicted[i]]
                writer.writerow([path.name, int(starts[start + i]), word, clean_word, noisy_word])
                # Listen to a correct recognition and one that changed under noise.
                case = "correct" if word == noisy_word else "error"
                if clean_word != word or case in saved:
                    continue
                saved.add(case)
                logger.info(f"{case} | {word}/{path.name} | original {clean_word} | noisy {noisy_word}")
                for name, samples in (("original", speech[i]), ("noisy", noisy[i])):
                    with wave.open(str(run_dir / f"{case}_{name}.wav"), "wb") as audio:
                        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                        audio.writeframes((samples * 32767).round().short().numpy().tobytes())
    for missing in {"correct", "error"} - saved:
        for name in ("original", "noisy"):
            (run_dir / f"{missing}_{name}.wav").unlink(missing_ok=True)
    original, predicted = torch.cat(results, dim=1)
    save_confusion(run_dir / "confusion.png", labels, predicted)
    for condition, predictions in (("Original", original), ("Washing dishes (+5 dB)", predicted)):
        hits = (predictions == labels).sum().item()
        logger.info(f"{condition} | {hits}/{len(paths)} | accuracy {hits / len(paths):.2%}")


def load_clips(paths: list[Path]) -> torch.Tensor:
    clips = torch.zeros(len(paths), RATE)
    for i, path in enumerate(paths):
        samples = read_audio(path)[:RATE]
        clips[i, : len(samples)] = samples
    return clips


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    seed: int = 42

    @dataclass
    class DataCfg:
        demo_data: bool = True
        root: str = ""
        train_per_word: int = 1000

        def data_dir(self) -> Path:
            if self.root:
                return Path(self.root).expanduser()
            if self.demo_data:
                return Path.home() / ".cache" / "tinyexp" / f"speech_commands_demo-{DEMO_SHA256[:8]}"
            return Path("./data/speech_commands_v0.02")

        def split(self, root: Path) -> tuple[list[Path], list[Path]]:
            if not root.exists():
                prepare_data(root, self.demo_data)

            # A speaker may record several words. Reserve the entire speaker across all ten.
            def speakers(filename: str) -> set[str]:
                lines = (root / filename).read_text().splitlines()
                return {Path(line).name.split("_nohash_")[0] for line in lines}

            test_ids = speakers("testing_list.txt")
            reserved = test_ids | speakers("validation_list.txt")
            rng = random.Random(42)  # noqa: S311
            train, test = [], []
            for word in WORDS:
                candidates = []
                for path in sorted((root / word).glob("*_nohash_*.wav")):
                    speaker = path.name.split("_nohash_")[0]
                    if speaker in test_ids:
                        test.append(path)
                    elif speaker not in reserved:
                        candidates.append(path)
                train.extend(candidates if self.demo_data else rng.sample(candidates, self.train_per_word))
            return train, test

    data_cfg: DataCfg = field(default_factory=DataCfg)

    @dataclass
    class TrainCfg:
        epochs: Optional[int] = None
        batch_size: int = 64
        lr: float = 0.003
        add_noise: bool = True

        def build_optimizer(self, model: nn.Module) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def train(self, model: nn.Module, paths: list[Path], noise_dir: Path, logger) -> None:
        cfg = self.train_cfg
        epochs = cfg.epochs if cfg.epochs is not None else (80 if self.data_cfg.demo_data else 8)
        clips = load_clips(paths)
        labels = torch.tensor([WORDS.index(p.parent.name) for p in paths])
        if cfg.add_noise:
            noise = torch.cat(
                [
                    read_audio(path).unfold(0, RATE, RATE)
                    for path in sorted(noise_dir.glob("*.wav"))
                    if path.name != TEST_NOISE
                ]
            )
        generator = torch.Generator().manual_seed(self.seed + 1)
        optimizer = cfg.build_optimizer(model)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        step = 0
        for epoch in range(epochs):
            total = 0.0
            for indices in torch.randperm(len(paths)).split(cfg.batch_size):
                speech = clips[indices]
                if cfg.add_noise:
                    # A separate RNG leaves initialization and the order of utterances unchanged.
                    n = len(indices) // 2
                    background = noise[torch.randint(len(noise), (n,), generator=generator)]
                    speech[:n] = mix(speech[:n], background, 15 * torch.rand(n, generator=generator))
                loss = F.cross_entropy(model(speech), labels[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(indices)
                step += 1
            scheduler.step()
            if (epoch + 1) % max(1, epochs // 8) == 0 or epoch + 1 == epochs:
                logger.info(f"Epoch {epoch + 1}/{epochs} | loss {total / len(paths):.4f}")
        self.checkpoint_cfg.save_checkpoint(
            run_dir=self.get_run_dir(),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=model,
            global_step=step,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
        )

    def run(self) -> None:
        if self.mode not in ("train", "eval"):
            raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("Speech Commands uses one process with launcher=mp")  # noqa: TRY003
        if self.mode == "train" and self.resume_from:
            raise ValueError("Use mode=eval to load a speech checkpoint")  # noqa: TRY003
        if self.train_cfg.epochs is not None and self.train_cfg.epochs < 1:
            raise ValueError("Use at least one epoch")  # noqa: TRY003
        if self.data_cfg.train_per_word < 1 or self.train_cfg.batch_size < 2:
            raise ValueError("Use positive counts and a batch size of at least two")  # noqa: TRY003
        if "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(2)
        torch.manual_seed(self.seed)
        model = classifier()
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        if self.mode == "eval":
            path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
            self.checkpoint_cfg.load_checkpoint(path, model=model, map_location="cpu")
        root = self.data_cfg.data_dir()
        train, test = self.data_cfg.split(root)
        noise_dir = root / "_background_noise_"
        if self.data_cfg.demo_data:
            logger.info(f"Demo | {len(train)} train, {len(test)} test | for checking the workflow only")
        if self.mode == "train":
            self.print_cfg(logger, show_overrided=False)
            self.train(model, train, noise_dir, logger)
        evaluate(model, test, read_audio(noise_dir / TEST_NOISE), run_dir, logger)


if __name__ == "__main__":
    store_and_run_exp(Exp)
