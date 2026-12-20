# Documentation for Coding Agents

| Where you are working | Start here |
| --- | --- |
| In a TinyExp checkout | `AGENTS.md` maps each task to the relevant file or docstring. |
| With an installed package | `SKILL.md` lists the same contracts. See [skill setup](#use-the-tinyexp-agent-skill). |
| Running a bundled example | The module docstring lists its modes, commands, environment, data, hardware and outputs. |

To read the MNIST run header, use the active environment's Python:

```bash
python -c "import tinyexp.examples.mnist_exp as m; print(m.__doc__)"
```

## Documentation checks and invariants

| Test | What it checks |
| --- | --- |
| `tests/examples/test_examples_help_smoke.py` | Checks that the [catalog](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/README.md) links to every experiment, each example handles its listed modes, and commands in run headers, root READMEs, the catalog, `SKILL.md` and `docs/**/*.md` use valid config keys and types. |
| `test_documentation_assets_are_used` in the same file | Checks local assets and the Pages media manifest against Markdown and HTML links. Excludes `.tape` sources and preserves published PyPI images. |
| `tests/test_tinyexp_artifacts.py` | Public modules have docstrings. In a fresh process, `import tinyexp` leaves torch, wandb, trackio and swanlab unloaded. |

Invariants the docs rely on:

- keep the `import torch` in `CheckpointCfg` and the `import wandb` in `WandbCfg` lazy (inside methods);
- keep the tracker imports in `TrackioCfg` and `SwanlabCfg` lazy too; SwanLab is an optional extra;
- keep `from tinyexp.exp_mixins.basic_mixins import *Mixin` importable (released path);
- do not move `tinyexp/__init__.py` and do not add a yaml at the package root (Hydra's `pkg://tinyexp` needs the
  ConfigStore entry `cfg`);
- code moved out of `examples/` enters coverage, where the patch target is 80%.

Known gaps, deliberately left open:

- `RedisCfg` and `CheckpointCfg` docstrings do not list every field default; `mode=help` prints them.
- `tinyexp-run-with-redis` takes its ports and memory limit from `redis_cfg.*` overrides on the command after `--`,
  and appends the resolved connection settings to that command.
- With `launcher=ray` the driver starts and stops Redis by itself, so `tinyexp-run-with-redis` refuses such a
  command; with `launcher=mp` the wrapper owns Redis.
- The MNIST example always trains 3 epochs (not configurable); shorten it with a larger
  `dataloader_cfg.train_batch_size_per_device`.
- Reading budget: a fresh agent finishes each multi-feature task without reading the source, but reads about
  10-21k characters of docs; the 12k once targeted is not a bound multi-feature tasks can be held to. The fixed
  entry (`AGENTS.md` plus the `tinyexp` module docstring) is about 7.5k, a task spanning several features needs
  interface docs beyond the rest, and most of their sentences close a gap an earlier trial hit. Trial-to-trial
  noise is large: the same accelerator task read 20.7k in one trial and 12.4k in the next.

<a name="install-the-codex-skill"></a>

## Use the TinyExp agent skill

In a checkout, ask your coding agent to read the root `SKILL.md`. For example: “Use `SKILL.md` to help me run the
MNIST example on CPU.” No skill installation is needed for this workflow.

To reuse the skill across projects, copy `SKILL.md` to `tinyexp/SKILL.md` under your agent's configured skills
directory. For example, if your agent uses `~/.agents/skills/`, run this from the repository root:

```bash
mkdir -p ~/.agents/skills/tinyexp
cp SKILL.md ~/.agents/skills/tinyexp/SKILL.md
```

Reload skills or start a new session if your agent requires it, then ask it to use the `tinyexp` skill.
