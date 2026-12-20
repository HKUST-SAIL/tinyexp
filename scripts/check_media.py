"""Check the media files passed by pre-commit, including in shallow clones."""

import sys
from pathlib import Path


def check_media(path: Path) -> str:
    assets = Path("docs/assets")
    if not path.is_relative_to(assets):
        return "put static previews under docs/assets/ or host the media externally"
    size = path.stat().st_size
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
