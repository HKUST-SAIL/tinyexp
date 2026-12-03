# TinyExp examples

Each example is one runnable file. Its module docstring starts with a run header — `Modes`, `Run`, `Env`,
`Needs`, `Out` — which is the single source of commands for that example (kept valid by
`tests/examples/test_examples_help_smoke.py`). Read the header, not the code, to run an example:

```bash
python -c "import tinyexp.examples.mnist_exp as m; print(m.__doc__)"
```

| You want to... | Start from | Data | Hardware |
| --- | --- | --- | --- |
| Write a new training experiment (template); W&B/Trackio logging | `mnist_exp.py` | auto-download | CPU, or GPUs with DDP |
| Fine-tune the bundled MiniMind-3 Dense model | [`minimind/minimind_sft_exp.py`](minimind/minimind_sft_exp.py) | four built-in chats or SFT JSONL | one BF16-capable CUDA GPU |
| Fine-tune MiniMind with LoRA and merge the adapter | [`minimind/minimind_lora_exp.py`](minimind/minimind_lora_exp.py) | four built-in chats or SFT JSONL | one BF16-capable CUDA GPU for training, CPU for merge |
| Continue MiniMind SFT with DPO | [`minimind/minimind_dpo_exp.py`](minimind/minimind_dpo_exp.py) | four built-in preference pairs or DPO JSONL | one BF16-capable CUDA GPU |
| Continue MiniMind SFT with GRPO | [`minimind/minimind_grpo_exp.py`](minimind/minimind_grpo_exp.py) | four built-in chats or RLAIF JSONL | one BF16-capable CUDA GPU |
| Continue MiniMind SFT with PPO | [`minimind/minimind_ppo_exp.py`](minimind/minimind_ppo_exp.py) | four built-in chats or RLAIF JSONL | one BF16-capable CUDA GPU |
| Run a non-deep-learning distributed job / fastest smoke test | `pi_exp.py` | none | CPU |
| Train on ImageNet with DDP, FSDP or HF Accelerate; Redis byte cache; W&B/Trackio logging | `resnet_exp.py` | `IMAGENET_HOME` | GPUs |
| Use tensor parallelism; reproduce DeiT-S; benchmark TP vs DDP; W&B/Trackio logging | `vit_tp_exp.py` (+ `docs/vit_tp.md`) | `IMAGENET_HOME` | 2+ GPUs (CPU smoke available) |

Keep each component's configurable fields and its `build_*` method in the same `XXXCfg` class.
`run()` dispatches on `mode`. Check any override with `mode=help` before running. Outputs go to
`<output_root>/<exp_name>/`.

Small files needed at runtime ship under [`assets/`](assets/), grouped by example or dataset.
The ResNet and ViT TP CPU demos share [`imagenet_smoke`](assets/imagenet_smoke/), a synthetic ImageFolder dataset
with five shape classes and one JPEG per class in each split. Use `dataloader_cfg.demo_data=true` with the other
settings in each example's run header. Image generation demos can reuse the same 32×32 RGB files with their own
pixel transforms. The directory names provide labels for class-conditioned sampling. Use this tiny set to check
loading, training and sampling, or to overfit a few examples as a sanity check.
