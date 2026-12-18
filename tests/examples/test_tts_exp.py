"""Offline checks for text alignment, waveform reconstruction and the ASR round trip."""

import csv
import wave
from pathlib import Path

import pytest
import torch

from tinyexp.examples.audio import tts_exp as tts


@pytest.fixture
def utterance(tmp_path):
    # Two distinct tones make it possible to check which word each crop contains.
    path = tmp_path / "0_1_1_0_1_0_0_1.wav"
    time = torch.arange(4800) / 8000
    envelope = torch.hann_window(4800).pow(5)
    samples = torch.cat(
        [envelope * torch.sin(2 * torch.pi * (400 + 400 * int(b)) * time) for b in path.stem.split("_")]
    )
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        file.writeframes((samples * 8000).short().numpy().tobytes())
    return path


def test_align_words_and_reject_missing_peak(utterance, tmp_path):
    samples = tts.read_audio(utterance, 8000)
    centers = tts.word_centers(samples)
    torch.testing.assert_close(torch.tensor(centers), torch.arange(30, 480, 60), atol=1, rtol=0)
    assert len(tts.word_centers(samples[:-4800])) == 7
    logger = tts.Exp().logger_cfg.build_logger(save_dir=str(tmp_path))
    tokens, target = tts.training_pairs([utterance], logger)
    assert tokens.tolist() == [[0, 1, 1, 0, 1, 0, 0, 1]]
    assert target[0, :, tts.FRAMES // 2 :: tts.FRAMES].argmax(0).tolist() == [16, 32, 32, 16, 32, 16, 16, 32]


def test_phase_recovery_reduces_error_without_changing_level(utterance):
    magnitude = tts.spectrum(tts.read_audio(utterance, 8000)[None]).abs()
    baseline, before = tts.reconstruct(magnitude, 0)
    speech, after = tts.reconstruct(magnitude, 16)
    assert after < before
    for signal in (baseline, speech):
        assert signal.shape == (1, 38400)
        assert signal.abs().max() <= 0.951
        assert signal.square().mean().sqrt().item() == pytest.approx(0.05, abs=1e-5)


def test_griffin_lim_matches_torchaudio(utterance):
    audio = pytest.importorskip("torchaudio.functional")
    magnitude = tts.spectrum(tts.read_audio(utterance, 8000)[None]).abs()
    reference = audio.griffinlim(magnitude, torch.hann_window(320), 320, 80, 320, 1.0, 8, 0.0, None, False)
    torch.testing.assert_close(tts.griffin_lim(magnitude, 8), reference)


def test_train_then_synthesize_new_text_without_recordings(utterance, tmp_path, monkeypatch):
    exp = tts.Exp(output_root=str(tmp_path), exp_name="train", iterations=2)
    exp.train_cfg.steps = 3
    held_out = tmp_path / "1_0_0_1_0_1_1_0.wav"
    monkeypatch.setattr(exp.data_cfg, "split", lambda: ([utterance], [held_out]))
    exp.run()
    folder = Path(exp.get_run_dir())
    utterance.unlink()
    exp.resume_from = str(folder / "last.ckpt")
    exp.mode = "eval"
    exp.exp_name = "reloaded"
    exp.seed = 43
    exp.asr_checkpoint = str(tmp_path / "asr.ckpt")
    exp.checkpoint_cfg.save_checkpoint(run_dir=str(tmp_path), name="asr.ckpt", model=tts.asr.recognizer())
    exp.run()
    for name in ("speech.wav", "zero_phase.wav", "spectrogram.png"):
        assert (folder / name).read_bytes() == (tmp_path / "reloaded" / name).read_bytes()
    with (tmp_path / "reloaded" / "roundtrip.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [row["iterations"] for row in rows] == ["0", "2"]
    assert all(row["reference"] == "yes no no yes no yes yes no" for row in rows)

    monkeypatch.setattr(exp.data_cfg, "split", lambda: pytest.fail("synthesis needs only text and weights"))
    exp.asr_checkpoint = ""
    exp.text = "yes no no"
    exp.run()
    samples = tts.read_audio(tmp_path / "reloaded" / "speech.wav", 8000)
    assert len(samples) == (3 * tts.FRAMES - 1) * tts.HOP
    assert samples.abs().max() > 0
    exp.text = "maybe"
    with pytest.raises(ValueError, match="yes or no"):
        exp.run()
