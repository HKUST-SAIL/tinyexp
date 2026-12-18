import hashlib
from pathlib import Path

import pytest
from PIL import Image, features

from scripts.check_media import LEGACY_SHA256, check_media


def test_preview_limit_and_legacy_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    preview = Path("docs/assets/legacy.svg")
    original = b"<svg/>".ljust(100 * 1024 + 1)
    monkeypatch.setitem(LEGACY_SHA256, preview.name, hashlib.sha256(original).hexdigest())
    monkeypatch.chdir(tmp_path)
    preview.parent.mkdir(parents=True)
    preview.write_bytes(original)
    assert not check_media(preview)

    preview.write_bytes(original[:-1] + b"\n")
    assert "100 KiB" in check_media(preview)
    preview.write_bytes(original[:-1])
    assert not check_media(preview)
    copy = preview.with_name("copy.svg")
    copy.write_bytes(original)
    assert "100 KiB" in check_media(copy)


@pytest.mark.parametrize("name", ["demo.GIF", "sample.wav", "clip.mp4"])
def test_small_media_still_belong_outside_git(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    media = Path("docs/assets") / name
    media.parent.mkdir(parents=True)
    media.touch()
    assert "static" in check_media(media)


@pytest.mark.parametrize("suffix", [".png", ".webp"])
def test_small_animations_are_external(suffix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if suffix == ".webp" and not features.check("webp"):
        pytest.skip("Pillow has no WebP support")
    monkeypatch.chdir(tmp_path)
    preview = Path("docs/assets/demo" + suffix)
    preview.parent.mkdir(parents=True)
    first = Image.new("RGB", (8, 8), "red")
    first.save(preview)
    assert not check_media(preview)
    first.save(preview, save_all=True, append_images=[Image.new("RGB", (8, 8), "blue")], duration=100)
    assert "animated" in check_media(preview)
