"""Can two waveforms convey the same words but sound different? Learn to speak YesNo.

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.audio.tts_exp mode=help
    python -m tinyexp.examples.audio.tts_exp
    python -m tinyexp.examples.audio.tts_exp mode=eval 'text="yes no no yes"'
    python -m tinyexp.examples.audio.tts_exp mode=eval asr_checkpoint=output/asr_exp/last.ckpt
Env   : Shares the 4.5 MiB OpenSLR YesNo cache and split with asr_exp. Set data_cfg.root for local WAVs.
        Eval needs only last.ckpt or resume_from. Optional ASR scoring also needs the corpus and ASR checkpoint.
Needs : tinyexp[pytorch], one CPU process. Text consists of yes and no (Hebrew pronunciations).
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,zero_phase.wav,speech.wav,spectrogram.png}.
        With asr_checkpoint, roundtrip.csv compares both reconstructions on 30 held-out texts.
"""

import csv
import os
import wave
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.examples.audio import asr_exp as asr
from tinyexp.examples.audio.speech_commands_exp import LogMel, read_audio
from tinyexp.exceptions import UnknownExperimentModeError

WORDS = ("no", "yes")
FFT = 320  # 40 ms at 8 kHz
HOP = 80
FRAMES = 56  # Fixed duration: 560 ms per word


def spectrum(samples: torch.Tensor) -> torch.Tensor:
    return torch.stft(samples, FFT, HOP, window=torch.hann_window(FFT), return_complex=True)


def word_centers(samples: torch.Tensor) -> list[int]:
    """Find up to eight isolated syllables in a YesNo recording, in 10 ms frames."""
    energy = samples.unfold(0, 16 * HOP, HOP).square().mean(1)
    cutoff = energy.max() * 0.01
    peaks = []
    for _ in range(8):
        i = int(energy.argmax())
        if energy[i] <= cutoff:
            break
        peaks.append(i + 8)  # Center of the 160 ms energy window.
        energy[max(0, i - 36) : i + 37] = 0
    return sorted(peaks)


def training_pairs(paths: list[Path], logger) -> tuple[torch.Tensor, torch.Tensor]:
    texts, targets = [], []
    for path in paths:
        samples = read_audio(path, asr.RATE)
        centers = word_centers(samples)
        if len(centers) != 8:
            logger.info(f"Skipping {path.name}: found {len(centers)} of 8 words")
            continue
        # Pad by half a word so each slice starts at the original center index.
        pad = FRAMES // 2 * HOP
        magnitude = spectrum(F.pad(samples, (pad, pad))).abs().T
        targets.append(torch.cat([magnitude[i : i + FRAMES] for i in centers]).T)
        texts.append([int(bit) for bit in path.stem.split("_")])
    if not texts:
        raise ValueError("No training utterances with eight distinct energy peaks")  # noqa: TRY003
    return torch.tensor(texts), (100 * torch.stack(targets)).log1p()


class AcousticModel(nn.Module):
    """Predict a short sequence of log magnitudes for each word and its two neighbors."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(len(WORDS), 8)
        self.context = nn.Conv1d(8, FRAMES * 16, 3, padding=1)
        self.frame = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, FFT // 2 + 1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        context = self.context(self.embed(tokens).transpose(1, 2)).transpose(1, 2)
        return self.frame(context.reshape(len(tokens), -1, 16)).transpose(1, 2)

    def magnitude(self, tokens: torch.Tensor) -> torch.Tensor:
        return self(tokens).expm1().clamp_min(0) / 100


def griffin_lim(magnitude: torch.Tensor, iterations: int) -> torch.Tensor:
    """Start with zero phase, then keep the predicted magnitude and update only phase."""
    window = torch.hann_window(FFT)
    phase = torch.ones_like(magnitude, dtype=torch.complex64)
    samples = torch.istft(magnitude * phase, FFT, HOP, window=window)
    for _ in range(iterations):
        rebuilt = spectrum(samples)
        phase = rebuilt / (rebuilt.abs() + 1e-16)
        samples = torch.istft(magnitude * phase, FFT, HOP, window=window)
    return samples


def reconstruct(magnitude: torch.Tensor, iterations: int) -> tuple[torch.Tensor, torch.Tensor]:
    samples = griffin_lim(magnitude, iterations)
    # Compare spectral shape independently of the playback volume.
    target = F.normalize(magnitude.flatten(1))
    actual = F.normalize(spectrum(samples).abs().flatten(1))
    distance = (actual - target).square().sum(1).sqrt()
    rms = samples.square().mean(1, keepdim=True).sqrt()
    gain = torch.maximum(rms / 0.05, samples.abs().amax(1, keepdim=True) / 0.95)
    return samples / gain.clamp_min(1e-8), distance


@torch.inference_mode()
def synthesize(model: AcousticModel, words: list[str], iterations: int, run_dir: Path, logger) -> None:
    tokens = torch.tensor([[WORDS.index(word) for word in words]])
    magnitude = model.magnitude(tokens)
    width = FRAMES * 2 * len(words)
    image = Image.new("RGB", (width + 100, 354), "white")
    draw = ImageDraw.Draw(image)
    for i, word in enumerate(words):
        draw.text((90 + (2 * i + 1) * FRAMES, 14), word, anchor="mm", fill="#1c3351")
    rows = [("Predicted", magnitude[0])]
    for steps, name in ((0, "zero_phase.wav"), (iterations, "speech.wav")):
        samples, distance = reconstruct(magnitude, steps)
        rows.append((f"{steps} iterations", spectrum(samples[0]).abs()))
        logger.info(f"{name} | spectral distance {distance.item():.4f} | {' '.join(words)}")
        with wave.open(str(run_dir / name), "wb") as audio:
            audio.setparams((1, 2, asr.RATE, 0, "NONE", "not compressed"))
            audio.writeframes((samples[0] * 32767).round().short().numpy().tobytes())
    for i, (label, values) in enumerate(rows):
        y = 28 + 108 * i
        draw.text((8, y + 45), label, fill="#1c3351")
        intensity = (1 + (values / values.max().clamp_min(1e-8)).log10() / 3).clamp_min(0).flip(0)
        pixels = torch.stack([intensity.square(), intensity, intensity.sqrt()], dim=2)
        image.paste(Image.fromarray((pixels * 255).byte().numpy()).resize((width, 100)), (90, y))
    image.save(run_dir / "spectrogram.png")


@torch.inference_mode()
def roundtrip(
    model: AcousticModel, recognizer: nn.Module, paths: list[Path], iterations: int, run_dir: Path, logger
) -> None:
    # Only the transcripts enter synthesis. The test waveforms are never opened.
    tokens = torch.tensor([[int(bit) for bit in p.stem.split("_")] for p in paths])
    magnitude = model.magnitude(tokens)
    mel = LogMel(asr.RATE)
    with (run_dir / "roundtrip.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["iterations", "reference", "recognized", "word_errors", "spectral_distance"])
        for steps in (0, iterations):
            samples, distance = reconstruct(magnitude, steps)
            # Include quiet margins so the ASR window can cover the first and last words.
            scores = recognizer(mel(F.pad(samples, (3200, 3200))))
            errors = 0
            for reference, path, value in zip((tokens + 1).tolist(), scores.argmax(1), distance.tolist()):
                prediction = asr.decode(path)
                edits = asr.word_errors(reference, prediction)
                errors += edits
                writer.writerow([steps, asr.text(reference), asr.text(prediction), edits, value])
            logger.info(f"{steps} iterations | distance {distance.mean():.4f} | WER {errors}/{tokens.numel()}")


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    seed: int = 42
    text: str = "no yes no no no yes yes no"
    iterations: int = 32
    asr_checkpoint: str = ""
    data_cfg: asr.Exp.DataCfg = field(default_factory=asr.Exp.DataCfg)

    @dataclass
    class TrainCfg:
        steps: int = 240
        lr: float = 0.005

        def build_optimizer(self, model: nn.Module) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def train(self, model: AcousticModel, paths: list[Path], logger) -> None:
        tokens, targets = training_pairs(paths, logger)
        optimizer = self.train_cfg.build_optimizer(model)
        for step in range(1, self.train_cfg.steps + 1):
            indices = torch.randperm(len(tokens))[:4]
            loss = F.mse_loss(model(tokens[indices]), targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 60 == 0 or step == self.train_cfg.steps:
                logger.info(f"Step {step}/{self.train_cfg.steps} | log magnitude MSE {loss.item():.4f}")
        self.checkpoint_cfg.save_checkpoint(
            run_dir=self.get_run_dir(),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=model,
            global_step=self.train_cfg.steps,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
        )

    def run(self) -> None:
        if self.mode not in ("train", "eval"):
            raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))
        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("YesNo TTS uses one process with launcher=mp")  # noqa: TRY003
        if self.mode == "train" and self.resume_from:
            raise ValueError("Use mode=eval to load a TTS checkpoint")  # noqa: TRY003
        if self.train_cfg.steps < 1 or self.iterations < 1:
            raise ValueError("Use positive training steps and Griffin-Lim iterations")  # noqa: TRY003
        words = self.text.lower().split()
        if not 1 <= len(words) <= 32 or any(word not in WORDS for word in words):
            raise ValueError("Use 1 to 32 words separated by spaces: yes or no")  # noqa: TRY003
        if "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(2)
        torch.manual_seed(self.seed)
        model = AcousticModel()
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        if self.mode == "eval":
            path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
            self.checkpoint_cfg.load_checkpoint(path, model=model, map_location="cpu")
        else:
            self.print_cfg(logger, show_overrided=False)
            self.train(model, self.data_cfg.split()[0], logger)
        model.eval()
        synthesize(model, words, self.iterations, run_dir, logger)
        if self.asr_checkpoint:
            recognizer = asr.recognizer()
            self.checkpoint_cfg.load_checkpoint(self.asr_checkpoint, model=recognizer, map_location="cpu")
            roundtrip(model, recognizer.eval(), self.data_cfg.split()[1], self.iterations, run_dir, logger)


if __name__ == "__main__":
    store_and_run_exp(Exp)
