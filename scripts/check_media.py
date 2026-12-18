"""Check the media files passed by pre-commit, including in shallow clones."""

import hashlib
import sys
from pathlib import Path

# Existing published files only. Remove entries on migration; replacements follow the new limits.
LEGACY_SHA256 = {
    "asr-yesno.wav": "5101b8290dae472ece7d0c56e96a18129778b3243d7e5b74d0ad653010c893c9",
    "cifar10-cars.png": "14b2cb95d2a06aadbfcf5fd8f1ba087a9626b16c050565fc326f990d9f0319f3",
    "cifar10-sampling.png": "f0c3adb99a59dc54850838db8965dcf30a6cc8fe1eff7209d54a71148a0f0cbb",
    "gaussian-duck-inputs.png": "9e3d92d1b72f560374101272223365d1d794c60719d0f6542a6d5873484d0feb",
    "gaussian-splat-duck-gpu.png": "25402ec9537db2d3bc749abd027608c1f23a82f5cb8e7a87b08676e294d6c1d3",
    "gaussian-splat-training.gif": "ab0b3e5b8489a2827e1161c8efe07710cf6724bf37af0bfda3e022e75a9f903c",
    "instruct-pix2pix-photo-edits.jpg": "9ae010e285235bad9a1de536b540bda7146528a13cad00df8ee6c10aa273badc",
    "meanflow-cifar10-1step-cfg425.png": "f7d7103d88b141f1e2c9ab5f49cb7c76abb5ff8c8057692d78c2c5852f7b92ce",
    "mesh-fit-full-comparison.png": "7a454cb0344a944e60d7fc7913abacd332a3bb930b9bdf9e9af97e2962f2c1ee",
    "readme-dqn.gif": "9f18ea52e58cc61e0c3b4abd95036f0d47f954ed3a655b351eb74924818e4e19",
    "speech-yes-dishes.wav": "69e9d56c5b738f886958e4517e810e7cabd711b8b717ca016c857e654b16f268",
    "speech-yes.wav": "5f805478d7cc5099b45d9e86ee278b6537d65ce124abf31ffc6e61944a711b2b",
    "task-gallery.svg": "af02e238ee366bd97e013fa7096ada6f6931a760fa0bb15180b5524a2db27c25",
    "tinyexp-demo-short.min.gif": "9c456a8fdd7d130daebfc4eabfe5731408be9514e321929a4020318a1a6fcf9d",
    "tts-spectrogram.png": "8ccedd6009dac4b4ff50e24191f7888227f6d935007c98d8e87053f386d94fba",
    "tts-speech.wav": "3abd85dee86010a063f8b7dabe3bd7ead5dd847044ec61abb0e3bf90cd59deaf",
    "tts-zero-phase.wav": "09cf9c00b8ddfa960ea5320f71b1151cb69fc534956b4b2c9ac11d3c873739bf",
    "unet-facades.png": "5a97efe0bc574acc65714aca6bf89c62f1cc0907639c0f8f69fddb12799f288e",
    "wan-lora-comparison.gif": "fda2ef97bd876397d8187f9e3c5e2fd2f91fe44b856601ee895d25c848aaaa57",
}


def check_media(path: Path) -> str:
    assets = Path("docs/assets")
    if not path.is_relative_to(assets):
        return "put static previews under docs/assets/ or host the media externally"
    size = path.stat().st_size
    digest = LEGACY_SHA256.get(path.relative_to(assets).as_posix())
    if digest and size <= 2000 * 1024 and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return ""
    suffix = path.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".svg", ".webp"}:
        return "only static PNG, JPEG, SVG or WebP previews belong in Git"
    if size > 100 * 1024:
        return f"preview is {size} bytes (limit: 100 KiB)"
    data = path.read_bytes()
    # Animated WebP sets the VP8X animation flag; animated PNG contains an acTL chunk.
    animated_webp = len(data) > 20 and data[8:16] == b"WEBPVP8X" and data[20] & 2
    if animated_webp or b"\x00\x00\x00\x08acTL" in data or data.startswith((b"GIF87a", b"GIF89a")):
        return "animated previews belong outside Git"
    if suffix == ".svg" and (b"<animate" in data or b"@keyframes" in data):
        return "animated previews belong outside Git"
    return ""


if __name__ == "__main__":
    failed = False
    for filename in sys.argv[1:]:
        if reason := check_media(Path(filename)):
            print(f"{filename}: {reason}. See CONTRIBUTING.md#assets-and-file-sizes (zengarden/tinyexp-assets).")
            failed = True
    sys.exit(failed)
