#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ! -f $1 ]]; then
    echo 'Pass exactly one built TinyExp wheel.' >&2
    exit 1
fi

python_bin=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
# Reuse the release environment’s PyTorch dependencies. Import TinyExp from the installed wheel.
uv pip install --python "$python_bin" --target "$scratch" --no-deps "$1"
cd "$scratch"
unset PYTHONPATH
"$python_bin" - <<'PY'
from importlib.metadata import metadata
from pathlib import Path

from packaging.requirements import Requirement

import tinyexp

assert Path(tinyexp.__file__).resolve().parent == Path.cwd() / "tinyexp"
package = metadata("tinyexp")
urls = dict(item.split(", ", 1) for item in package.get_all("Project-URL"))
for field in ("Homepage", "Documentation"):
    assert urls[field] == "https://hkust-sail.github.io/tinyexp/", urls

# The build environment includes every integration. Check what a fresh install would select instead.
integrations = {"ray", "redis", "wandb", "trackio"}
assert integrations <= set(package.get_all("Provides-Extra"))
requirements = [Requirement(item) for item in package.get_all("Requires-Dist")]
for extra in ("", "pytorch", "rl", *integrations):
    env = {"extra": extra, "python_version": "3.12"}
    selected = {r.name for r in requirements if not r.marker or r.marker.evaluate(env)}
    expected = {extra} if extra in integrations else set()
    assert selected & integrations == expected, (extra, selected)
PY
"$python_bin" -m tinyexp.examples.image_generation.ddpm_exp mode=help
"$python_bin" -m tinyexp.examples.image_generation.flow_matching_exp mode=help
"$python_bin" -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=help
"$python_bin" -m tinyexp.examples.image_generation.pix2pix_exp mode=help
"$python_bin" -m tinyexp.examples.video_generation.wan21_lora_exp mode=help
"$python_bin" -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp mode=help
"$python_bin" -m tinyexp.examples.image_understanding.resnet_exp mode=help
"$python_bin" -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp mode=help
"$python_bin" -m tinyexp.examples.vision_3d.mesh_fit_exp mode=help
OMP_NUM_THREADS=1 "$python_bin" -m tinyexp.examples.vision_3d.gaussian_splat_exp
test -s output/gaussian_splat_exp/comparison.png
test -s output/gaussian_splat_exp/scene.ply
