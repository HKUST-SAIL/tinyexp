# TinyExp

A minimalist Python project for deep learning experiment management.

TinyExp keeps one idea at the center:
your configured experiment is your entrypoint.

Instead of splitting config, launcher, and execution across many files, TinyExp keeps them together in one experiment
definition so iteration stays fast and predictable.

The goal is to keep experiment code readable, configuration structured and easy to override, and the execution path
consistent as experiments grow.

## What You Get

- Experiment-centered configuration with Hydra/OmegaConf
- CLI overrides without rewriting code
- Training loops that stay close to plain PyTorch
- The same experiment definition from local debug to distributed launch

## Running Experiments

Start with the [hands-on guide](getting-started.md) to train a digit classifier on CPU, fine-tune MiniMind on one
GPU, and inspect or change the experiment settings.

TinyExp supports plain Python, TorchRun, Accelerate launch, and static Ray cluster workflows. These commands use
different process owners and must be paired with the correct TinyExp `launcher` setting and accelerator. See
[Running Modes and Environment Requirements](running-modes.md) for the mode matrix, setup requirements, and verified
command patterns.

## Documentation for Coding Agents

Coding agents can look up TinyExp's experiment workflow and commands in three places:

- `AGENTS.md` at the repository root: a task-to-file index for work inside a checkout;
- `SKILL.md`: an index of the same contracts for an installed package, where `AGENTS.md` and `docs/` are absent;
- the run header at the top of every example module (`Modes`, `Run`, `Env`, `Needs`, `Out`), which lists that
  example's commands, data and hardware. Print it with
  `python -c "import tinyexp.examples.mnist_exp as m; print(m.__doc__)"` instead of reading the file.

Their commands are checked by `tests/examples/test_examples_help_smoke.py`: every example must carry a run header,
every command in the run headers, `README.md`, `SKILL.md` and `docs/*.md` must be legal for the config it targets,
and every `Modes` value in a run header must be handled in `run()`. The check is static (key names and types only),
so it catches stale option names, not stale advice. `tests/test_tinyexp_artifacts.py` asserts in a subprocess that
`import tinyexp` loads none of torch, wandb, trackio or swanlab, and that every public module has a docstring.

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

### Use the TinyExp agent skill

In a checkout, ask your coding agent to read the root `SKILL.md`. For example: “Use `SKILL.md` to help me run the
MNIST example on CPU.” No skill installation is needed for this workflow.

To reuse the skill across projects, copy `SKILL.md` to `tinyexp/SKILL.md` under your agent's configured skills
directory. For example, if your agent uses `~/.agents/skills/`, run this from the repository root:

```bash
mkdir -p ~/.agents/skills/tinyexp
cp SKILL.md ~/.agents/skills/tinyexp/SKILL.md
```

Reload skills or start a new session if your agent requires it, then ask it to use the `tinyexp` skill.

## Design Philosophy

TinyExp is intentionally light.

It is not trying to be a heavy trainer framework that owns your epoch loop, callback system, or full runtime
lifecycle. Instead, it focuses on a smaller and more explicit goal:

- keep the experiment itself as the main entrypoint
- keep the training loop in user space
- make configuration and launch behavior explicit
- expose shared capabilities through focused `XXXCfg` components
- provide thin helpers instead of framework-owned control flow
- treat examples as reusable recipes, not just demos

In short, TinyExp should help you write less experiment plumbing, not less experiment logic.

For the longer version, see [Design Philosophy](philosophy.md).

## Features

- 🚀 One-click experiment launch: The file you edit becomes the entrypoint to your experiment.
- 🔄 Config-driven experiment management with Hydra.
- 🧩 Thin helpers without taking over your training loop.
- 🧪 Examples that can serve as reusable experiment recipes.
