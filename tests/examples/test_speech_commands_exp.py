"""Offline CPU checks. The optional numerical reference uses a matching TorchAudio build.

With PyTorch 2.11, run the parity test with TorchAudio 2.11 to compare mixing, the HTK
filter bank and log-mel features without downloading a corpus or decoding with TorchAudio.
"""

import csv
import tarfile
import wave

import pytest
import torch

from tinyexp.examples.audio import speech_commands_exp as speech


def test_mix_matches_each_requested_snr_and_preserves_peak():
    x = torch.tensor([[0.1, -0.1], [0.01, -0.01]])
    background = torch.tensor([[0.4, 0.4], [0.02, 0.02]])
    snr = torch.tensor([0.0, 15.0])
    result = speech.mix(x, background, snr)
    measured = 10 * torch.log10(x.square().sum(1) / (result - x).square().sum(1))
    torch.testing.assert_close(measured, snr)
    loud = speech.mix(10 * x, background, snr)
    assert loud.abs().max() == 1
    torch.testing.assert_close(loud[0], torch.tensor([1.0, 0.0]))


def test_frontend_matches_torchaudio():
    audio = pytest.importorskip("torchaudio.functional")
    generator = torch.Generator().manual_seed(42)
    x, noise = torch.randn(2, 4, speech.RATE, generator=generator) / 10
    snr = torch.tensor([0.0, 5.0, 10.0, 15.0])
    expected = audio.add_noise(x, noise, snr)
    torch.testing.assert_close(speech.mix(x, noise, snr), expected, atol=3e-6, rtol=1e-5)
    bank = audio.melscale_fbanks(201, 0, 8000, 40, 16000)
    power = audio.spectrogram(x, 0, torch.hann_window(400), 400, 160, 400, 2.0, False, center=False)
    features = (bank.T @ power).clamp_min(1e-8).log()
    reference = torch.nn.functional.layer_norm(features, (40, 98))
    torch.testing.assert_close(speech.LogMel()(x), reference, atol=1e-4, rtol=1e-5)


def write_audio(path, samples):
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, speech.RATE, 0, "NONE", "not compressed"))
        file.writeframes(samples.short().numpy().tobytes())


def test_default_demo_downloads_once_and_reloads_offline(tmp_path, monkeypatch, commands):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    downloads = []

    def download(url, path, hash_prefix):
        downloads.append((url, hash_prefix))
        with tarfile.open(path, "w:gz") as archive:
            archive.add(commands, arcname=".")

    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    exp = speech.Exp()
    exp.train_cfg.epochs = 1
    exp.run()
    folder = tmp_path / exp.get_run_dir()
    assert downloads == [(speech.DEMO_URL, speech.DEMO_SHA256)]
    assert exp.data_cfg.data_dir() != exp.DataCfg(demo_data=False).data_dir()
    predictions = (folder / "predictions.csv").read_bytes()
    assert len(predictions.splitlines()) == len(speech.WORDS) + 1
    monkeypatch.setattr(torch.hub, "download_url_to_file", lambda *a, **kw: pytest.fail("unexpected download"))
    exp.mode = "eval"
    exp.resume_from = str(folder / "last.ckpt")
    exp.exp_name = "offline"
    exp.run()
    assert (tmp_path / exp.get_run_dir() / "predictions.csv").read_bytes() == predictions


@pytest.fixture
def commands(tmp_path):
    # The manifests name other utterances from the reserved speakers.
    root = tmp_path / "commands"
    root.mkdir()
    (root / "testing_list.txt").write_text("yes/test_nohash_0.wav\n")
    (root / "validation_list.txt").write_text("no/val_nohash_0.wav\n")
    t = torch.arange(speech.RATE)
    for i, word in enumerate(speech.WORDS):
        (root / word).mkdir()
        samples = 5000 * torch.sin(t * (i + 1) * 0.1)
        for speaker in ("train", "val", "test"):
            write_audio(root / word / f"{speaker}_nohash_1.wav", samples[:12000])
    noise = root / "_background_noise_"
    noise.mkdir()
    write_audio(noise / "train.wav", torch.full_like(t, 512))
    write_audio(noise / speech.TEST_NOISE, torch.full((32000,), -512))
    return root


def test_speaker_split_noise_isolation_and_reload(tmp_path, monkeypatch, commands):
    exp = speech.Exp(output_root=str(tmp_path), exp_name="augmented")
    exp.data_cfg = exp.DataCfg(demo_data=False, root=str(commands), train_per_word=1)
    exp.train_cfg = exp.TrainCfg(epochs=1, batch_size=6)
    train, test = exp.data_cfg.split(commands)
    assert len(train) == len(test) == 10
    assert {p.name for p in train} == {"train_nohash_1.wav"}
    assert {p.name for p in test} == {"test_nohash_1.wav"}
    assert not speech.load_clips(train)[:, 12000:].any()

    backgrounds = []
    mix = speech.mix

    def record(x, background, snr):
        backgrounds.extend(background[:, 0].tolist())
        return mix(x, background, snr)

    monkeypatch.setattr(speech, "mix", record)
    exp.run()
    assert backgrounds == [1 / 64] * 5 + [-1 / 64] * 10
    folder = tmp_path / exp.exp_name
    exp.mode = "eval"
    exp.resume_from = str(folder / "last.ckpt")
    exp.exp_name = "reloaded"
    exp.seed = 99
    exp.run()
    with (folder / "predictions.csv").open() as file:
        assert [row["word"] for row in csv.DictReader(file)] == list(speech.WORDS)
    for name in ("predictions.csv", "confusion.png"):
        assert (folder / name).read_bytes() == (tmp_path / "reloaded" / name).read_bytes()
