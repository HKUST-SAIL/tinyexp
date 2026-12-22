import hashlib
import json
from io import BytesIO
from pathlib import Path

import pytest

from scripts import mirror_docs_media as media


def test_mirror_verifies_downloads_and_preserves_old_urls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    lab = tmp_path / "play" / "tiny-vlm"
    lab.mkdir(parents=True)
    checkpoint = {
        "url": "https://huggingface.co/demo/model.safetensors",
        "sha256": hashlib.sha256(b"safetensors").hexdigest(),
    }
    (lab / "checkpoint.json").write_text(json.dumps(checkpoint))
    gpt = lab.with_name("tiny-gpt")
    gpt.mkdir()
    (gpt / "checkpoint.json").write_text(json.dumps(checkpoint))
    page = tmp_path / "experiments" / "demo" / "index.html"
    page.parent.mkdir(parents=True)
    url = media.WEBP + "demo.webp"
    audio = media.WEBP + "clip.wav"
    page.write_text(
        f'<img src="{url}"><a href="{url}">Source</a><audio src="{audio}"></audio><a href="{audio}">Listen</a>'
    )
    monkeypatch.setattr(
        media, "MEDIA", {url: hashlib.sha256(b"webp").hexdigest(), audio: hashlib.sha256(b"wav").hexdigest()}
    )
    monkeypatch.setattr(media, "LEGACY", {media.OLD + "demo.gif": hashlib.sha256(b"gif").hexdigest()})
    monkeypatch.setattr(media, "urlopen", lambda url, timeout: BytesIO(b"corrupted"))

    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        media.mirror(tmp_path)
    assert not (assets / "demo.webp").exists()
    assert f'src="{url}"' in page.read_text()

    monkeypatch.setattr(media, "urlopen", lambda url, timeout: BytesIO(url.rsplit(".", 1)[1].encode()))
    media.mirror(tmp_path)
    assert (assets / "demo.webp").read_bytes() == b"webp"
    assert (assets / "demo.gif").read_bytes() == b"gif"
    assert (lab / "model.safetensors").read_bytes() == b"safetensors"
    assert (gpt / "model.safetensors").read_bytes() == b"safetensors"
    assert (assets / "clip.wav").read_bytes() == b"wav"
    assert page.read_text() == (
        f'<img src="../../assets/demo.webp"><a href="{url}">Source</a>'
        '<audio src="../../assets/clip.wav"></audio><a href="../../assets/clip.wav">Listen</a>'
    )
