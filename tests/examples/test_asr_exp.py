"""Offline checks for the YesNo CTC experiment."""

import csv
import tarfile
import wave
from itertools import product
from pathlib import Path

import pytest
import torch

from tinyexp.examples.audio import asr_exp as asr


def test_ctc_paths_for_repeated_word():
    assert asr.decode(torch.tensor([0, 2, 2, 0, 2, 1, 1, 0])) == [2, 2, 1]
    assert asr.decode(torch.tensor([0, 0])) == []
    # Sum over all 3**4 frame paths. CTC must assign exactly this mass to "no no".
    probs = torch.tensor([[0.1, 0.7, 0.2], [0.6, 0.2, 0.2], [0.2, 0.4, 0.4], [0.3, 0.6, 0.1]])
    mass = sum(
        probs[range(4), list(path)].prod()
        for path in product(range(3), repeat=4)
        if asr.decode(torch.tensor(path)) == [1, 1]
    )
    loss = torch.nn.functional.ctc_loss(probs.log()[:, None], torch.tensor([[1, 1]]), (4,), (2,), reduction="sum")
    torch.testing.assert_close(mass, (-loss).exp())


def test_word_error_counts():
    assert asr.word_errors([1, 2], []) == 2
    assert asr.word_errors([], [1, 2]) == 2
    assert asr.word_errors([1, 2], [1, 1]) == 1
    assert asr.word_errors([1, 2, 1, 1, 1, 2, 2, 1], [1, 2, 1, 2, 1]) == 3


def test_word_errors_match_torchaudio():
    audio = pytest.importorskip("torchaudio.functional")
    reference = [1, 2, 1, 1, 1, 2, 2, 1]
    for path in product(range(3), repeat=5):
        prediction = asr.decode(torch.tensor(path))
        assert asr.word_errors(reference, prediction) == audio.edit_distance(reference, prediction)


@pytest.fixture
def recordings(tmp_path):
    folder = tmp_path / "recordings"
    folder.mkdir()
    for i in range(60):
        path = folder / ("_".join(f"{i:08b}") + ".wav")
        samples = 8000 * torch.sin(torch.arange(14000 + i * 100) * 0.1)
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, asr.RATE, 0, "NONE", "not compressed"))
            file.writeframes(samples.short().numpy().tobytes())
    return folder


def test_subset_keeps_test_set_and_padding_out_of_scores(recordings):
    cfg = asr.Exp.DataCfg(root=str(recordings))
    train, test = cfg.split()
    assert len(train) == len(test) == 30 and set(train).isdisjoint(test)
    cfg.train_size = 3
    assert cfg.split() == (train[:3], test)
    cfg.train_size = 31
    with pytest.raises(ValueError, match="train_size"):
        cfg.split()

    paths = sorted(recordings.glob("*.wav"))[::59]
    model = asr.recognizer()
    features, lengths, targets = asr.load_batch(paths)
    assert targets[0].tolist() == [1] * 8
    assert targets[1].tolist() == [1, 1, 2, 2, 2, 1, 2, 2]
    assert lengths[0] < lengths[1]
    scores = model(features)
    for i, path in enumerate(paths):
        single, _, _ = asr.load_batch([path])
        torch.testing.assert_close(scores[i, :, : lengths[i]], model(single)[0])


def test_download_train_and_reload_offline(tmp_path, monkeypatch, recordings):
    monkeypatch.setenv("HOME", str(tmp_path))

    def download(url, path, hash_prefix):
        assert (url, hash_prefix) == (asr.URL, asr.SHA256)
        with tarfile.open(path, "w:gz") as archive:
            archive.add(recordings, arcname="waves_yesno")

    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    exp = asr.Exp(output_root=str(tmp_path), exp_name="train")
    exp.train_cfg.steps = 2
    exp.run()
    folder = Path(exp.get_run_dir())
    with (folder / "transcripts.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 30
    assert (folder / "sample.wav").read_bytes() == (recordings / rows[0]["recording"]).read_bytes()
    monkeypatch.setattr(torch.hub, "download_url_to_file", lambda *a, **kw: pytest.fail("unexpected download"))
    exp.mode = "eval"
    exp.resume_from = str(folder / "last.ckpt")
    exp.exp_name = "reload"
    exp.seed = 43
    exp.run()
    for name in ("transcripts.csv", "path.png", "sample.wav"):
        assert (folder / name).read_bytes() == (tmp_path / "reload" / name).read_bytes()
