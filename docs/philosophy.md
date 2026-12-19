# Design Philosophy

**One file. One CPU. One minute.** The [starter lab](index.md#one-minute-cpu-lab) helps you understand a deep learning algorithm and test an idea of your own. Read the training loop in one Python entry file, train offline on CPU after installation and inspect a prediction. Some experiments share model or data code.

Why a minute? A short run leaves time to question the result. [Remove Tiny GPT’s position embeddings](experiments/language-models/tiny_gpt.md#try-your-own-idea) and train again. In one run the model became more confident about the `e` in `Alice` but predicted the chapter less accurately. A single word and a whole chapter can tell different stories.

Each time in the lab covers one measured default run. A small experiment helps you decide what to investigate next. Test the idea again on the data and at the scale you care about.

## Recommended boundary

| Concern | TinyExp provides | The experiment decides |
| --- | --- | --- |
| Configuration | Nested config components and command-line overrides | Which model, data and optimizer fields the recipe exposes |
| Execution | A module entrypoint, launchers and accelerator helpers | How to build the model and run each training or evaluation step |
| Checkpoints | Output directories and methods to save and load state | When to save, which metric counts as best and when to resume |
| Tracking | Config components that build a logger or tracker | When to initialize the integration and which metrics to publish |

For example, `checkpoint_cfg.save_checkpoint(...)` writes the state the experiment supplies. In the MNIST recipe, the training loop evaluates test accuracy and decides whether to update `best.ckpt`. A new recipe can choose a different metric using the same checkpoint helper.

## The experiment is the entrypoint

Keep configuration, the training loop and evaluation in the experiment class. Readers can follow an update from batch to loss to checkpoint in the file they run. They can change a setting from the command line or subclass the recipe when they need different behavior. [How an experiment works](getting-started.md#how-it-works)

## Shared features belong in focused config components

Keep a feature’s fields and methods together. `wandb_cfg.build_wandb(...)`, for example, gives the experiment an explicit place to start tracking. Its fields can be overridden from the command line, and the training loop controls when the call happens.

## When to move code into TinyExp

Start with a working example. If several recipes repeat the same code, consider a small shared helper or recipe base class. A library addition should remove work that experiments do today and leave the training decisions visible in each recipe.

For example, the experiment class defines the configuration and the logger records its resolved values. A new `dump_config()` method or default `config.yaml` file would need a concrete use beyond those two existing representations.
