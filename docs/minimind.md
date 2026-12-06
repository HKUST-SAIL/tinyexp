# Language model fine-tuning and alignment with MiniMind

| What do you have? | Recipe | What the model learns from |
| --- | --- | --- |
| Chats with example answers | Supervised fine-tuning (SFT) | The model learns to reproduce the assistant’s answers. One bundled chat pairs “2+2?” with “4”. |
| The same kind of chats, and you want a small adapter | LoRA | The adapter learns from the example answers while the base weights stay frozen. |
| Two ranked replies to the same prompt | Direct preference optimization (DPO) | The bundled arithmetic pair prefers “4” over “5”. Training uses both replies and a frozen SFT reference model. |
| Prompts and a reward model | Group relative policy optimization (GRPO) | The policy generates several replies to each prompt and learns from their relative rewards. |
| Prompts and a reward model, and you want to train a critic | Proximal policy optimization (PPO) | The policy generates replies and a critic learns to estimate their value. |

All five recipes train MiniMind-3 Dense (64M parameters) on one BF16-capable CUDA GPU. The examples in the table come from the bundled training data. To run your first experiment, start with the four-chat SFT walkthrough. [Fine-tune MiniMind on one GPU](getting-started.md#fine-tune-minimind-on-one-gpu)

## Train and merge a LoRA adapter

In the same activated environment as the SFT walkthrough, train the adapter on the four bundled chats, then merge it on CPU.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.minimind.minimind_lora_exp launcher=mp
python -m tinyexp.examples.minimind.minimind_lora_exp mode=merge resume_from=./output/minimind_lora_exp/last.ckpt
```

`last.ckpt` contains the adapter and training state. `merged.pth` in the same directory contains the full model weights. Use the same base weights and LoRA settings for training and merging.

## Learn from preferred replies

```bash
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.minimind.minimind_dpo_exp launcher=mp
```

The default run uses four preference pairs. Each JSONL record has `chosen` and `rejected` conversations with the same user prompt and different assistant replies. Set `dataloader_cfg.data_path` to train on your own pairs. Look for `log.txt` and `last.ckpt` under `./output/minimind_dpo_exp/`.

## Learn from a reward model

Install the additional dependencies in the SFT environment, then choose one of the two runs.

```bash
uv pip install "sentencepiece==0.2.1" einops

# Compare rewards within a group of replies.
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.minimind.minimind_grpo_exp launcher=mp

# Train a policy and a critic.
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.minimind.minimind_ppo_exp launcher=mp
```

Both recipes generate replies to four bundled prompts and score them with an InternLM2 reward model. The MiniMind SFT and reward weights together require about 3.5 GB of downloads on first use. Each run writes `log.txt` and `last.ckpt` in its own experiment directory. The PPO checkpoint includes both the policy and the critic.

## Starting weights and data

SFT starts from `pretrain_768.pth`. LoRA, DPO, GRPO and PPO each start directly from the published `full_sft_768.pth` by default. The tokenizer and small datasets are bundled. Once the required weights are cached, set `HF_HUB_OFFLINE=1` to reuse them offline.

For local inputs, set `model_cfg.pretrain_path` to the corresponding model weights and `dataloader_cfg.data_path` to your JSONL file. GRPO and PPO also accept `reward_cfg.model_path` for a trusted local reward model.
