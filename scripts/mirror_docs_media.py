"""Mirror pinned tutorial media and playground checkpoints into the Pages artifact."""

import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

HUB = "https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/"
WEBP = f"{HUB}b154d9aec235c0433dbc40deba5e5acf733bab21/docs/"
DOCS = f"{HUB}7abef44216603d3b230831a73d8dc227ee77ffff/docs/"
MEDIA = {
    WEBP + "cifar10-trajectory.webp": "91fa66c31727c39581cdc7fd21d55c1217ca0200862fe0a0b29e0d2449f274f9",
    WEBP + "flow-shapes-trajectory.webp": "3200104bb23282a0a6e9b7070c1e2812794336454a68219b1c9488e9be02bb2a",
    WEBP + "gaussian-duck-orbit.webp": "9c3925267b90460caf128fc39341d1aa2c54ba981da9ce878da147b944c96bdc",
    WEBP + "dqn-cartpole.webp": "e4e889fad1d6c0231d03e2f0a4cc5cef7c1ee9cbc468462a081736fa33283624",
    DOCS + "asr-yesno.wav": "5101b8290dae472ece7d0c56e96a18129778b3243d7e5b74d0ad653010c893c9",
    DOCS + "cifar10-cars.png": "14b2cb95d2a06aadbfcf5fd8f1ba087a9626b16c050565fc326f990d9f0319f3",
    DOCS + "cifar10-sampling.png": "f0c3adb99a59dc54850838db8965dcf30a6cc8fe1eff7209d54a71148a0f0cbb",
    DOCS + "gaussian-duck-inputs.png": "9e3d92d1b72f560374101272223365d1d794c60719d0f6542a6d5873484d0feb",
    DOCS + "gaussian-splat-duck-gpu.png": "25402ec9537db2d3bc749abd027608c1f23a82f5cb8e7a87b08676e294d6c1d3",
    DOCS + "gaussian-splat-training.webp": "92a4eb9016ffa9b69aa0b1b7a6f9527c8eee7328461a0831b33a1f7173211b66",
    DOCS + "instruct-pix2pix-photo-edits.jpg": "9ae010e285235bad9a1de536b540bda7146528a13cad00df8ee6c10aa273badc",
    DOCS + "meanflow-cifar10-1step-cfg425.png": "f7d7103d88b141f1e2c9ab5f49cb7c76abb5ff8c8057692d78c2c5852f7b92ce",
    DOCS + "mesh-fit-full-comparison.png": "7a454cb0344a944e60d7fc7913abacd332a3bb930b9bdf9e9af97e2962f2c1ee",
    DOCS + "readme-dqn.webp": "a00d74786a0176d08292c63b2c21037b07c8aab009dae1fe13640f5db7ff6e9c",
    DOCS + "speech-yes-dishes.wav": "69e9d56c5b738f886958e4517e810e7cabd711b8b717ca016c857e654b16f268",
    DOCS + "speech-yes.wav": "5f805478d7cc5099b45d9e86ee278b6537d65ce124abf31ffc6e61944a711b2b",
    DOCS + "tinyexp-demo-short.webp": "576f134bcd0c51befe1d63f22a293c4fff0c4abb3df76bdff3dd04709434f50a",
    DOCS + "tts-spectrogram.png": "8ccedd6009dac4b4ff50e24191f7888227f6d935007c98d8e87053f386d94fba",
    DOCS + "tts-speech.wav": "3abd85dee86010a063f8b7dabe3bd7ead5dd847044ec61abb0e3bf90cd59deaf",
    DOCS + "tts-zero-phase.wav": "09cf9c00b8ddfa960ea5320f71b1151cb69fc534956b4b2c9ac11d3c873739bf",
    DOCS + "unet-facades.png": "5a97efe0bc574acc65714aca6bf89c62f1cc0907639c0f8f69fddb12799f288e",
    DOCS + "wan-lora-comparison.webp": "2a2c2e0dc6863f318e4a4d1b87f9ff3b67aa31f1106af41424782db23e18b906",
}

# Keep historical Pages and PyPI URLs working without storing the originals in Git.
OLD = f"{HUB}b7b00d86e8bd392fd91e10345f85e32699d7e587/legacy/docs/"
ARCHIVE = f"{HUB}7abef44216603d3b230831a73d8dc227ee77ffff/legacy/docs/"
LEGACY = {
    OLD + "cifar10-trajectory.gif": "8a9841e722617eb2af642fb99d0931c1669a8833419b17387d8300a2c0cba060",
    OLD + "flow-shapes-trajectory.gif": "e3051d200b62b46a07285aabcac4452a168ac2f11d8a5581d8b913f9cbf9d96b",
    OLD + "gaussian-duck-orbit.gif": "2fa13d8868b090576855c3f1a4e2746ccc2d64dc79d15b19b563b7334016fec9",
    OLD + "dqn-cartpole.gif": "e98dd358377d84730ecd64c0a165af4f7c26bfda1f0d6f073379010ec91e2ad9",
    ARCHIVE + "gaussian-splat-training.gif": "ab0b3e5b8489a2827e1161c8efe07710cf6724bf37af0bfda3e022e75a9f903c",
    ARCHIVE + "readme-dqn.gif": "9f18ea52e58cc61e0c3b4abd95036f0d47f954ed3a655b351eb74924818e4e19",
    ARCHIVE + "task-gallery.svg": "af02e238ee366bd97e013fa7096ada6f6931a760fa0bb15180b5524a2db27c25",
    ARCHIVE + "tinyexp-demo-short.min.gif": "9c456a8fdd7d130daebfc4eabfe5731408be9514e321929a4020318a1a6fcf9d",
    ARCHIVE + "wan-lora-comparison.gif": "fda2ef97bd876397d8187f9e3c5e2fd2f91fe44b856601ee895d25c848aaaa57",
}


def mirror(site: Path) -> None:
    assets = site / "assets"
    downloads = {assets / url.rsplit("/", 1)[1]: (url, digest) for url, digest in {**MEDIA, **LEGACY}.items()}
    for name in ("tiny-vlm", "tiny-gpt"):
        lab = site / "play" / name
        checkpoint = json.loads((lab / "checkpoint.json").read_text(encoding="utf-8"))
        downloads[lab / "model.safetensors"] = (checkpoint["url"], checkpoint["sha256"])
    for target, (url, digest) in downloads.items():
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
        for url in MEDIA:
            target = assets / url.rsplit("/", 1)[1]
            local = Path(os.path.relpath(target, page.parent)).as_posix()
            html = html.replace(f'src="{url}"', f'src="{local}"')
            if url.endswith(".wav"):
                html = html.replace(f'href="{url}"', f'href="{local}"')
        if html != original:
            page.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    mirror(Path("site"))
