"""Mirror pinned tutorial animations into a freshly built Pages artifact."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

HUB = "https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/"
WEBP = f"{HUB}b154d9aec235c0433dbc40deba5e5acf733bab21/docs/"
ANIMATIONS = {
    WEBP + "cifar10-trajectory.webp": "91fa66c31727c39581cdc7fd21d55c1217ca0200862fe0a0b29e0d2449f274f9",
    WEBP + "flow-shapes-trajectory.webp": "3200104bb23282a0a6e9b7070c1e2812794336454a68219b1c9488e9be02bb2a",
    WEBP + "gaussian-duck-orbit.webp": "9c3925267b90460caf128fc39341d1aa2c54ba981da9ce878da147b944c96bdc",
    WEBP + "dqn-cartpole.webp": "e4e889fad1d6c0231d03e2f0a4cc5cef7c1ee9cbc468462a081736fa33283624",
}

# Preserve previously published /assets/*.gif URLs without adding the originals back to Git.
OLD = "https://raw.githubusercontent.com/HKUST-SAIL/tinyexp/bfd3e10d863f37b570c0faaa967547f02344cee5/docs/assets/"
LEGACY = {
    OLD + "cifar10-trajectory.gif": "8a9841e722617eb2af642fb99d0931c1669a8833419b17387d8300a2c0cba060",
    OLD + "flow-shapes-trajectory.gif": "e3051d200b62b46a07285aabcac4452a168ac2f11d8a5581d8b913f9cbf9d96b",
    OLD + "gaussian-duck-orbit.gif": "2fa13d8868b090576855c3f1a4e2746ccc2d64dc79d15b19b563b7334016fec9",
    OLD + "dqn-cartpole.gif": "e98dd358377d84730ecd64c0a165af4f7c26bfda1f0d6f073379010ec91e2ad9",
}


def mirror(site: Path) -> None:
    assets = site / "assets"
    for url, digest in {**ANIMATIONS, **LEGACY}.items():
        target = assets / url.rsplit("/", 1)[1]
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(url, timeout=30) as response:  # noqa: S310 - only the pinned HTTPS URLs above
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            message = f"SHA-256 mismatch for {url}"
            raise SystemExit(message)
        target.write_bytes(data)

    for page in site.rglob("*.html"):
        original = page.read_text(encoding="utf-8")
        if HUB not in original:
            continue
        html = original
        for url in ANIMATIONS:
            target = assets / url.rsplit("/", 1)[1]
            local = Path(os.path.relpath(target, page.parent)).as_posix()
            html = html.replace(f'src="{url}"', f'src="{local}"')
        if html != original:
            page.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    mirror(Path("site"))
