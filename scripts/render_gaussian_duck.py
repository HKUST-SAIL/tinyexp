"""Generate native 256px NeRF Synthetic images of TinyExp's duck, without a 3D library.

Usage: python scripts/render_gaussian_duck.py OUTPUT_DIRECTORY
The output directory can be new or empty. Only RGB/alpha and calibrated cameras are written.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def duck_view(pose: np.ndarray, rays: np.ndarray) -> Image.Image:
    # Ray trace the same painted ellipsoids as the bundled 48px duck at twice the output resolution.
    parts = [
        ((-0.10, -0.13, 0), (0.54, 0.34, 0.34), (0.94, 0.68, 0.13)),
        ((0.26, 0.26, 0), (0.28, 0.27, 0.25), (0.99, 0.80, 0.18)),
        ((0.55, 0.20, 0), (0.22, 0.085, 0.15), (0.97, 0.31, 0.08)),
    ]
    for side in (-1, 1):
        parts.extend(
            [
                ((-0.14, -0.09, side * 0.27), (0.30, 0.18, 0.11), (0.10, 0.60, 0.74)),
                ((0.37, 0.32, side * 0.198), (0.045, 0.048, 0.054), (0.06, 0.06, 0.07)),
            ]
        )
    origin = pose[:3, 3]
    direction = rays @ pose[:3, :3].T
    distance = np.full(direction.shape[:2], np.inf, dtype=np.float32)
    rgba = np.zeros((*distance.shape, 4), dtype=np.uint8)
    light = np.array([0.35, 0.75, 0.50])
    light /= np.linalg.norm(light)
    for center, radii, color in parts:
        axes = np.array(radii, dtype=np.float32)
        eye = (origin - center) / axes
        ray = direction / axes
        a = (ray * ray).sum(-1)
        b = ray @ eye
        discriminant = b * b - a * (eye @ eye - 1)
        t = (-b - np.sqrt(discriminant.clip(0))) / a
        hit = (discriminant > 0) & (t > 0) & (t < distance)
        point = origin + t[hit, None] * direction[hit]
        normal = (point - center) / axes**2
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        x, y, z = point.T
        paint = 0.88 + 0.08 * np.sin(23 * x + 8 * y) + 0.06 * np.cos(20 * y - 10 * z)
        shade = 0.66 + 0.34 * (normal @ light).clip(0)
        rgba[hit, :3] = np.rint((paint * shade)[:, None] * color * 255).clip(0, 255)
        rgba[hit, 3] = 255
        distance[hit] = t[hit]
    return Image.fromarray(rgba).resize((256, 256), Image.Resampling.LANCZOS)


def main(output: Path) -> None:
    bundled = Path(__file__).resolve().parents[1] / "tinyexp/examples/assets/gaussian_duck"
    test = json.loads((bundled / "transforms_test.json").read_text())
    angle = test["camera_angle_x"]
    coords = ((np.arange(512, dtype=np.float32) + 0.5) / 256 - 1) * math.tan(angle / 2)
    x, y = np.meshgrid(coords, coords)
    rays = np.stack((x, -y, -np.ones_like(y)), axis=-1)
    train = []
    # Sample several elevations to constrain the top, sides and underside, with azimuths staggered by ring.
    for ring, elevation in enumerate((-12, 8, 28, 48)):
        for i in range(24):
            az = math.radians(15 * i + 3.75 * ring)
            el = math.radians(elevation)
            back = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
            right = np.array([math.cos(az), 0, -math.sin(az)])
            pose = np.eye(4)
            pose[:3, :3] = np.stack((right, np.cross(back, right), back), axis=1)
            pose[:3, 3] = 2.5 * back
            train.append({"file_path": f"train/{len(train):03d}", "transform_matrix": pose.tolist()})
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        msg = f"Refusing to overwrite a non-empty scene directory: {output}"
        raise FileExistsError(msg)
    for split, frames in (("train", train), ("test", test["frames"])):
        (output / split).mkdir()
        for frame in frames:
            image = duck_view(np.array(frame["transform_matrix"], dtype=np.float32), rays)
            image.save((output / frame["file_path"]).with_suffix(".png"))
        (output / f"transforms_{split}.json").write_text(
            json.dumps({"camera_angle_x": angle, "frames": frames}, indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
