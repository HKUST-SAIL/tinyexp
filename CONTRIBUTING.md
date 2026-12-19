# Contributing to `TinyExp`

Contributions are welcome, and they are greatly appreciated!
Every little bit helps, and credit will always be given.

You can contribute in many ways:

# Types of Contributions

## Report Bugs

Report bugs at https://github.com/zengarden/TinyExp/issues

If you are reporting a bug, please include:

- Your operating system name and version.
- Any details about your local setup that might be helpful in troubleshooting.
- Detailed steps to reproduce the bug.

## Fix Bugs

Look through the GitHub issues for bugs.
Anything tagged with "bug" and "help wanted" is open to whoever wants to implement a fix for it.

## Implement Features

Look through the GitHub issues for features.
Anything tagged with "enhancement" and "help wanted" is open to whoever wants to implement it.

## Add an experiment

Put new experiments in `tinyexp/examples/<topic>/<name>_exp.py`. Match the tutorial directory using underscores
instead of hyphens, except for `3d-vision`, which maps to `vision_3d`. Create the topic's `__init__.py` with its
first experiment. Keep published module paths stable: users run them with `python -m` and import them in notebooks.

Use `from importlib.resources import files` and read bundled data from `files("tinyexp.examples") / "assets"`
so the path works at any package depth.

## Write Documentation

For a new experiment, put the runnable commands in the file's header. Show what to change and how to interpret the result in a tutorial under `docs/experiments/<topic>/`. Keep `name.md` and `name.zh-CN.md` together and list them in that order under the same topic in `zensical.toml`. In the [experiment catalog](tinyexp/examples/README.md), update the topic list and link the file and tutorial in the hardware table. Distinguish a small CPU check from a measured training run and say what the timing includes.

The [docs home](docs/index.md) and the English and Chinese READMEs highlight selected experiments. Update these when adding a new learning path or changing a featured example. Keep `README.pypi.md` runnable with the released package.

### Assets and file sizes

Choose storage by purpose before adding a file. The same rules apply to new files and replacements.

| Content | Where it belongs |
| --- | --- |
| README thumbnails and tutorial previews | `docs/assets/`: static PNG, JPEG, SVG or WebP, at most **100 KiB (102,400 bytes)** per file. Link the same final preview from both translations. |
| Larger images, GIFs, animations, audio and video | [tinyexp-assets](https://huggingface.co/datasets/zengarden/tinyexp-assets) under `docs/`. Use a small static thumbnail in Git if needed. |
| Small inputs required for offline experiments and test fixtures | `tinyexp/examples/assets/` and `tests/`, respectively. Keep only the minimum reproducible sample. |
| Training datasets and archives | A dataset repository. Pin the revision and verify SHA-256 before use, as in [Speech Commands](tinyexp/examples/audio/speech_commands_exp.py). |
| Model weights, checkpoints and adapters | A model repository for published weights; local output directories for training runs. |
| Intermediate renders, raw recordings and notebook outputs | Keep out of Git. Run `.tape` sources from the repository root and clear notebook outputs before committing. |

`make check` runs the same media policy as the commit hook. To check just media, run
`uv run pre-commit run check-media --all-files`. The general limits are 512 KiB per binary and 2,000 KiB per file.
Previously published media are exempt from the stricter limits only at the exact path and SHA-256 listed in
[`scripts/check_media.py`](scripts/check_media.py). Remove entries as files migrate; do not add new exceptions.
Keep `task-gallery.svg` and `gaussian-splat-duck.png` available at their existing Pages URLs for older PyPI releases.

For tutorial animations, upload the final lossless WebP under `docs/` in `tinyexp-assets`. Use its full
commit-pinned `resolve` URL in both translations and add the URL and SHA-256 to `ANIMATIONS` in
[`scripts/mirror_docs_media.py`](scripts/mirror_docs_media.py). Use a unique filename for each animation.
GitHub and the local preview load the remote image. Pages runs the script after `make docs-test` to serve
verified copies from its own `assets/` directory. Run `python scripts/mirror_docs_media.py` after the build
to reproduce this step locally. Pages also mirrors the original GIFs from `legacy/docs/` in `tinyexp-assets`
so their published URLs work independently of the source repository's Git history.

The [TinyVLM playground](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/) is a static page in
`docs/play/tiny-vlm/`. Preview it at `/play/tiny-vlm/` with `make docs`. The worker verifies the model in
`checkpoint.json` and runs inference on the visitor's device. Pages mirrors the same weights at build time.
When updating the [model](https://huggingface.co/zengarden/tinyexp-tinyvlm), update the pinned URL and SHA-256
together and recheck the one-column challenge in both languages.

## Submit Feedback

The best way to send feedback is to file an issue at https://github.com/zengarden/TinyExp/issues.

If you are proposing a new feature:

- Explain in detail how it would work.
- Keep the scope as narrow as possible, to make it easier to implement.
- Remember that this is a volunteer-driven project, and that contributions
  are welcome :)

# Get Started!

Ready to contribute? Here's how to set up `TinyExp` for local development.
Please note this documentation assumes you already have `uv` and `Git` installed and ready to go.

1. Fork the `TinyExp` repo on GitHub.

2. Clone your fork locally:

```bash
cd <directory_in_which_repo_should_be_created>
git clone git@github.com:YOUR_NAME/TinyExp.git
```

3. Now we need to install the environment. Navigate into the directory

```bash
cd TinyExp
```

Install the core environment and pre-commit hooks:

```bash
make install
```

`make install` installs the core dependencies and preserves machine-specific accelerator packages. For a fresh
checkout, install the `vit` extra with automatic PyTorch backend selection before running `make test-fast` or
`make test`. The extra includes PyTorch and `timm`, which the DINOv1 and ViT tests need.

```bash
make install-pytorch EXTRAS=vit
```

If you already installed compatible PyTorch and TorchVision builds in the project environment (for example,
specific CUDA, ROCm, or vendor builds), add the `vit` extra without selecting a different backend:

```bash
uv pip install --python "${UV_PROJECT_ENVIRONMENT:-.venv}" -e '.[vit]'
```

For details on setting up those builds, see [backend setup](docs/running-modes.md#common-requirements).
Ordinary `uv run` keeps optional packages; avoid `uv sync` without `--inexact` in that environment.
Use `EXTRAS=vit,video` (or `'.[vit,video]'` with `uv pip install`) to also enable the optional video and diffusion tests.

4. If you set up the environment without `make install`, install the pre-commit hooks separately:

```bash
uv run pre-commit install
```

5. Create a branch for local development:

```bash
git checkout -b name-of-your-bugfix-or-feature
```

Now you can make your changes locally.

6. Don't forget to add test cases for your added functionality to the `tests` directory.

7. When you're done making changes, check that your changes pass the formatting tests.

```bash
make check
```

8. Run the full suite without coverage during development:

```bash
make test-fast
```

This runs example help and documentation checks, Ray integration tests, and the remaining tests in three parallel
pytest sessions. The GPU DDP test skips when fewer than two CUDA GPUs are available. For coverage, run the same
groups and combine their results into `coverage.xml` with:

```bash
make test
```

Both targets check for PyTorch, TorchVision and `timm` in the project environment before starting the test suite.
If you cannot install `timm`, you can still run individual tests that do not need it, for example:

```bash
uv run python -m pytest tests/tiny_engine/test_cpu_accelerator_unit.py
```

9. Before raising a pull request you should also run tox.
   This will run the tests across different versions of Python:

```bash
tox
```

This requires you to have multiple versions of python installed.
This step is also triggered in the CI/CD pipeline, so you could also choose to skip this step locally.

10. Commit your changes and push your branch to GitHub:

```bash
git add .
git commit -m "Your detailed description of your changes."
git push origin name-of-your-bugfix-or-feature
```

11. Submit a pull request through the GitHub website.

## README translations

Keep the [project headline and mission](AGENTS.md#guiding-principle-one-file-one-cpu-one-minute) stable:
**One file. One CPU. One minute.** (中文：**一个文件，一颗 CPU，一分钟。**)
Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.

Show a result from the [CPU lab](tinyexp/examples/README.md#cpu-experiments) and link to its Python entry file.
When quoting a time, give the hardware and count one default run after installation. Give readers a way to test
an idea: show where to edit the algorithm, what to keep fixed and which result to compare with the baseline.

Use the [English README](README.md) as the source for the [Simplified Chinese README](README.zh-CN.md).
When you update the English README, update the corresponding Chinese sections in the same change. Keep the section
order, examples, hardware requirements, and commands aligned. Both editions link to the same example files,
documentation, and images.

## Build and release

The documentation uses Zensical and requires Python 3.11 or later. Run `make docs` for a live preview. `make docs-test` builds the site into `site/` with strict link checks. Both commands install the locked `docs` dependency group through `uv`.

```bash
make docs-test
make build
```

Maintainers can cut a release by setting `VERSION` to the version being released, for example:

```bash
make release VERSION=0.0.4
```

# Pull Request Guidelines

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.

2. If the pull request adds functionality, the docs should be updated.
   Put your new functionality into a function with a docstring, and add the feature to the list in `README.md`.
