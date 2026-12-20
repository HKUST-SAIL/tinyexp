# Repository Guidelines

## Guiding principle: One file. One CPU. One minute.

**一个文件，一颗 CPU，一分钟。**

**Mission:** Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.
用单文件 PyTorch 实验理解深度学习算法，快速验证自己的想法。

Keep the headline and mission stable across releases unless the maintainer explicitly asks to reposition TinyExp.
Refresh the featured experiments and measured results as the project grows.

- **One file:** Start with one readable Python entry file per experiment. Put the run commands, settings and
  training loop together. Link straight to that file. Shared model or data code is fine; don't promise a standalone script.
- **One CPU:** Prefer a real training run that works offline after installation and shows a prediction, metric or
  image the reader can inspect. Label smoke checks, browser inference, downloads and GPU requirements separately.
- **One minute:** Aim for reproducible CPU training and evaluation in under a minute for the starter lab. Quote
  measured default runs after installation from [the catalog](tinyexp/examples/README.md#cpu-experiments), with
  hardware and scope. Never generalize those timings to every machine, experiment or pair of comparison runs.

Lead the English and Chinese READMEs, docs home, package summary and GitHub About with the headline and mission.
Show a concrete CPU result, then how to test an idea. In starter tutorials, point to the code to change, a
baseline and a metric. Keep conclusions specific to the experiment. Present GPU and distributed training as
further paths. Keep both languages in sync and distinguish the released package from `dev`.

## Optional dependencies

**默认足够轻量，扩展足够灵活，完整安装足够简单。**

**一个可选功能，不应该阻止用户使用与它无关的功能。**

Keep optional integrations in separate extras. Import them only when requested and name the missing extra then.
Include each runtime extra in `all` by reference. Keep `dev` and `docs` separate. Lead with `pytorch` for the
two-command quick start; offer `all` only as an explicit opt-in in the installation guide.
Verify the six CPU experiments in a clean environment without those integrations, and test each opt-in path separately.

## Agent Quick Reference
Use this index before reading source: the docstrings below are written to be sufficient. Names in backticks are
importable; print a module's with `python -c "import tinyexp; print(tinyexp.__doc__)"` and a class's with
`python -c "from tinyexp.exp_mixins import basic_mixins as m; print(m.CheckpointCfgMixin.CheckpointCfg.__doc__)"`.

| Task | Read only |
| --- | --- |
| Run or pick a bundled example | `tinyexp/examples/README.md`, then the docstring (run header) of `tinyexp.examples.<name>` |
| Write a new experiment | `tinyexp` (minimal example, fields) and `tinyexp.tiny_engine.accelerator.base_accelerator` (training loop); full training recipe, only if needed: `tinyexp/examples/mnist_exp.py` |
| Config fields, `launcher` pairing, errors; merge rules | `tinyexp`, `tinyexp.exceptions`; `tinyexp.TinyExp.set_cfg` |
| Ray workers (contract, minimal example), multi-node cluster, torchrun, accelerate | `RayCfgMixin` and `RayCfgMixin.RayCfg` in `tinyexp.exp_mixins.basic_mixins`, then one section of `docs/running-modes.md` |
| Checkpoint contents, save/load/resume/eval | `CheckpointCfgMixin.CheckpointCfg` in `tinyexp.exp_mixins.basic_mixins` |
| Logging, W&B, Trackio, Redis cache | `tinyexp.exp_mixins.basic_mixins` (table), then `LoggerCfgMixin.LoggerCfg`, `WandbCfgMixin.WandbCfg`, `TrackioCfgMixin.TrackioCfg` or `RedisCfgMixin.RedisCfg`; Redis wrapper: "Optional Services" in `docs/running-modes.md` |
| Pick an accelerator; training-loop API | `tinyexp.tiny_engine.accelerator`, `tinyexp.tiny_engine.accelerator.base_accelerator` |
| Infinite sampler, fake dataloader, EMA | `tinyexp.dataset`, `tinyexp.utils` |
| Change one config value | nothing: `python -m <module> mode=help key=value` prints the resolved config and the overridden values, then exits |

`mode=help` checks key names and value types, not whether a value is supported (e.g. an unknown accelerator name
passes), and it still creates `output_root`. If a run fails with `FileExistsError: ... 'output'`, the local
`./output` is unusable (e.g. a broken symlink): pass `output_root=/tmp/tinyexp` instead of editing code.

Where to make a change, in order of preference: a CLI override; a new experiment file or a subclass of an existing
`Exp`; the defaults of an example in `tinyexp/examples/`; the library (`tinyexp/` outside `examples/`), only when
the behavior itself must change.

Do not explore:
- `output/`, `data/`: run artifacts and datasets (may be large or broken symlinks). Derive checkpoint paths as
  `<output_root>/<exp_name>/{last,best}.ckpt` instead of searching; never glob `**/*.ckpt` or `**/*.pt`.
- `local/`: the maintainer's private experiments, git-ignored and not library code. Do not read, import, modify,
  or use it as a reference for new experiments.
- `.venv/`, `site/`, `__pycache__/`, `.ruff_cache/`, `.pytest_cache/`.

Before launching GPU or Ray jobs (anything beyond `mode=help` or CPU tests), confirm with the user.

## Repository size

让源码仓库保持轻量，将持续增长的媒体资产、训练数据和模型权重与源码历史解耦。

- New README and tutorial media in Git: only final static PNG, JPEG, SVG or WebP previews up to 100 KiB each,
  under `docs/assets/`. Reuse files across translations. `scripts/check_media.py` enforces this limit.
- Store larger images, GIFs, animations, audio, video and datasets in `zengarden/tinyexp-assets`; keep model weights
  in model repositories. Pin immutable revisions, verify SHA-256 and mirror published media via
  `scripts/mirror_docs_media.py`. Never use source history as asset storage.
- Keep small offline inputs in `tinyexp/examples/assets/` and fixtures in `tests/` (512 KiB per binary).
  Exclude checkpoints, archives and intermediate renders. Follow [Assets and file sizes](CONTRIBUTING.md#assets-and-file-sizes).

## Development
- Layout: `tinyexp/` library, `tinyexp/examples/` runnable experiments, `tests/` mirroring the package
  (`tests/utils/`, `tests/tiny_engine/`; the TP accelerator is tested with its example in
  `tests/examples/test_vit_tp_exp.py`), `docs/` + `zensical.toml` for Zensical. Do not commit large files from `output/`.
- `uv` manages `.venv/` and `uv.lock`. Prefer `make` targets: `make install` (env + `pre-commit` hooks),
  `make check` (lockfile + `pre-commit`: ruff/black/isort), `make docs` / `make docs-test` (serve / build Zensical),
  and `make build` (wheel into `dist/`). `tox` runs the supported Python versions. `mypy` is disabled; its dependency
  and configuration are kept for re-enablement.
- Use `make test-fast` by default for full-suite checks during development. It runs the suite in parallel without
  coverage. Run `make test` only when you need a coverage report, such as during final validation. It writes
  `coverage.xml`. Both targets include the Ray and GPU integration tests when their prerequisites are met.
- Style: Python 3.9+, 4-space indentation, line length 120, explicit names and type hints.
- 如无必要，勿增实体: do not add new concepts, state, helpers, layers, or dependencies unless they are needed to solve
  the concrete problem. Keep It Simple, Stupid (KISS): prefer the smallest direct implementation that preserves
  behavior and is easy to reason about. Keep patches focused and reviewable.
- Tests: `pytest`, files `tests/**/test_*.py`; fast and deterministic (CPU-first). Gate external services
  (Redis/W&B) behind env vars and provide safe fallbacks/mocks.
- Commits follow Conventional Commits and often include an emoji (`feat: 🎸 add new accelerator`). PRs include a
  clear description, linked issue (if any), tests for behavior changes, and `README.md`/`docs/` updates when
  user-facing behavior changes.
- Changing docstrings, run headers, the docs, or the package layout: first read "Documentation checks and invariants"
  in `docs/coding-agents.md`.
