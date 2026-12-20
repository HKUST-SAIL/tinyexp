#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/test_user_experience.sh [PYTHON_IMAGE_TAG] [PROFILE] [TINYEXP_WHEEL]

  scripts/test_user_experience.sh                           # 3.12-slim-bookworm, pytorch, PyPI
  scripts/test_user_experience.sh 3.15-slim-trixie rl       # all six CPU experiments offline
  scripts/test_user_experience.sh 3.12-slim-bookworm core dist/tinyexp-0.3.1-py3-none-any.whl

Profiles: core (no torch), pytorch (duck comparison), rl (full CPU lab),
all (runtime extras), upgrade (from 0.3.0), default (plain PyPI PyTorch selection).
Except for core and default, install CPU PyTorch first. Default can download several GB.
Requires local Docker and an official Debian-based python image. Runs one case per call.
EOF
}

image=python:${1:-3.12-slim-bookworm}
profile=${2:-pytorch}
wheel=${3:-}
case ${1:-} in -h|--help) usage; exit 0 ;; esac
case $profile in
    core|pytorch|rl|all|default|upgrade) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 3 )) || [[ -n $wheel && ( ! -f $wheel || $wheel != *.whl ) ]]; then
    usage >&2
    exit 2
fi

# Share only the installed environment, never the checkout or the user's home.
tmp=$(mktemp -d)
stage=install
cleanup() {
    # If the caller times out, the Docker client can outlive this script.
    if [[ -s $tmp/$stage.cid ]]; then
        docker rm -f "$(<"$tmp/$stage.cid")" >/dev/null 2>&1 || true
    fi
    rm -rf -- "$tmp"
}
trap cleanup EXIT
env_dir=$tmp/env
mkdir "$env_dir"
user=$(id -u):$(id -g)
if (( EUID == 0 )); then
    user=1000:1000
    chown "$user" "$env_dir"
fi
package=tinyexp
mount=()
if [[ -n $wheel ]]; then
    package=/tmp/${wheel##*/}
    mount=(--mount "type=bind,src=$(realpath "$wheel"),dst=$package,readonly")
fi
run=(docker run --rm -i --user "$user" -w /tmp -e HOME=/tmp -e OMP_NUM_THREADS=1)
label="$image $profile ${wheel:-PyPI}"
trap 'echo "FAIL $label ($stage)" >&2' ERR
echo "START $label"
"${run[@]}" --cidfile "$tmp/$stage.cid" --mount "type=bind,src=$env_dir,dst=/env" \
    "${mount[@]}" "$image" bash -s -- "$profile" "$package" <<'INSTALL'
set -euo pipefail
source /etc/os-release
echo "$PRETTY_NAME / $(python -V) / $(uname -m)"
python -m venv /env
source /env/bin/activate
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
profile=$1
package=$2
upgrade=()
python -m pip --version
if [[ $profile != core && $profile != default ]]; then
    echo 'Installing CPU PyTorch and TorchVision'
    cpu_install=(python -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu)
    if ! "${cpu_install[@]}"; then
        echo 'CPU install failed. Upgrading pip in the test environment and retrying once.' >&2
        python -m pip install -q --upgrade pip
        python -m pip --version
        "${cpu_install[@]}"
        touch /env/.pip-retry
    fi
fi
case $profile in
    core) ;;
    upgrade)
        python -m pip install -q 'tinyexp[pytorch]==0.3.0'
        upgrade=(-U)
        package="${package}[pytorch]" ;;
    default) package="${package}[pytorch]" ;;
    *) package="${package}[$profile]" ;;
esac
echo "Installing $package"
python -m pip install -q "${upgrade[@]}" "$package" --report /tmp/install.json
python -m pip check
python - "$profile" <<'PY'
import json
import sys
from importlib.metadata import version
from importlib.util import find_spec

profile = sys.argv[1]
with open('/tmp/install.json') as report:
    installed = {item['metadata']['name'].lower() for item in json.load(report)['install']}
print(f"TinyExp {version('tinyexp')}: {len(installed)} packages in final install")
assert 'tinyexp' in installed, 'TinyExp was not installed or upgraded'
if profile == 'core':
    assert find_spec('torch') is None and find_spec('torchvision') is None
else:
    print('torch', version('torch'), 'torchvision', version('torchvision'))
    if profile == 'default':
        print('NVIDIA packages:', sum(name.startswith('nvidia-') for name in installed))
    else:
        assert not installed.intersection({'torch', 'torchvision'}), 'preinstalled PyTorch replaced'
integrations = ['ray', 'redis', 'wandb', 'trackio', 'accelerate', 'swanlab', 'timm', 'diffusers']
if profile == 'all':
    video = ['peft', 'transformers', 'imageio', 'imageio-ffmpeg', 'ftfy', 'sentencepiece']
    for name in integrations + video + ['gymnasium', 'pysocks']:
        if name != 'trackio' or sys.version_info >= (3, 10):
            version(name)
elif profile != 'upgrade':  # Upgrades retain dependencies of the old release.
    for name in integrations:
        assert find_spec(name) is None, f'Unexpected integration: {name}'
PY
INSTALL
echo "Install container: ${SECONDS}s"

stage=offline
"${run[@]}" --cidfile "$tmp/$stage.cid" --network none --mount "type=bind,src=$env_dir,dst=/env,readonly" \
    "$image" bash -s -- "$profile" <<'OFFLINE'
set -euo pipefail
source /env/bin/activate
mkdir '实验 results'
cd '实验 results'
python -c 'import tinyexp'
duck=vision_3d.gaussian_splat_exp
expect_extra() {
    if python -m "tinyexp.examples.$1" "${@:3}" > error.log 2>&1; then
        echo "Expected a missing $2 extra" >&2
        exit 1
    fi
    grep -F "tinyexp[$2]" error.log || { cat error.log; exit 1; }
}
case $1 in
    core) expect_extra "$duck" pytorch mode=help; exit 0 ;;
    pytorch|default) expect_extra reinforcement_learning.dqn_exp rl ;;
esac

train() {
    local module=$1 artifact=$2 name=${1##*.} start=$SECONDS
    shift 2
    if [[ ${1:-} == exp_name=* ]]; then name=${1#exp_name=}; fi
    echo "Running $name offline"
    python -m "tinyexp.examples.$module" "$@" > run.log 2>&1 || { cat run.log; exit 1; }
    for file in last.ckpt "$artifact"; do
        test -s "output/$name/$file" || { echo "Missing output/$name/$file" >&2; exit 1; }
    done
    echo "$name: $((SECONDS - start))s"
}
train "$duck" comparison.png
sha256sum output/gaussian_splat_exp/{comparison.png,last.ckpt,scene.ply} > baseline.sha256
train "$duck" comparison.png exp_name=duck120 train_cfg.steps=120
sha256sum --check baseline.sha256
if cmp -s output/{gaussian_splat_exp,duck120}/comparison.png; then
    echo 'Both duck runs produced the same image' >&2
    exit 1
fi
grep -E '^[[:space:]]+steps: 120$' output/duck120/log.txt
for name in gaussian_splat_exp duck120; do
    grep -HE 'fitted: held-out RGB PSNR=[0-9]+[.][0-9]+ dB' "output/$name/log.txt"
done
if [[ $1 == rl ]]; then
    train vision_language.clip_exp retrieval.png
    train vision_language.tiny_vlm_exp predictions.png
    train image_understanding.unet_seg_exp comparison.png
    train language_models.tiny_gpt_exp log.txt
    train reinforcement_learning.dqn_exp returns.png
fi
OFFLINE
if [[ -f $env_dir/.pip-retry ]]; then
    echo "PASS_AFTER_RETRY $label (${SECONDS}s total, pip upgrade attempted)"
else
    echo "PASS $label (${SECONDS}s total)"
fi
