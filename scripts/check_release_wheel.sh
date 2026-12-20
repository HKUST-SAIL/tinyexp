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

# Check the wheel metadata independently of integrations installed in the build environment.
extras = set(package.get_all("Provides-Extra"))
integrations = {"accelerate", "ray", "redis", "swanlab", "wandb", "trackio"}
assert integrations | {"all", "pytorch", "rl", "vit", "video"} <= extras
assert not extras & {"dev", "docs"}
requirements = [Requirement(item) for item in package.get_all("Requires-Dist")]
# A missing Ray wheel (e.g. CPython 3.15) must never block a CPU install.
for version in ("3.9", "3.10", "3.12", "3.14", "3.15"):
    selected = {}
    for extra in extras | {""}:
        env = {"extra": extra, "python_version": version, "python_full_version": f"{version}.0"}
        # Hatch expands self-references. Compare the active constraints, including sub-extras like imageio[ffmpeg].
        selected[extra] = {
            (req.name.lower(), req.specifier, frozenset(req.extras), req.url)
            for req in requirements if not req.marker or req.marker.evaluate(env)
        }
    combined = set().union(*(selected[extra] for extra in extras - {"all"}))
    assert selected["all"] == combined, (version, selected["all"] ^ combined)
    core = {req[0] for req in selected[""]}
    pytorch = {req[0] for req in selected["pytorch"]}
    assert core.isdisjoint({"torch", "torchvision", "gymnasium", "timm", "diffusers"}), (version, core)
    expected_pytorch = {"torch", "torchvision"}
    if version in ("3.14", "3.15"):
        expected_pytorch.add("pillow")
    assert pytorch - core == expected_pytorch, (version, pytorch - core)
    for extra in ("", "pytorch", "rl", "vit", *integrations):
        names = {req[0] for req in selected[extra]}
        expected = {extra} & integrations
        if version == "3.9":
            expected.discard("trackio")
        assert names & integrations == expected, (version, extra, names)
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
