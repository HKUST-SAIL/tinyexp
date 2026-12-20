# Teach a small language model to follow instructions

[Arithmetic lab in Colab](minimind_arithmetic.md) · [Compare replies on CPU](#compare-replies-on-cpu) · [Train from one SFT checkpoint](#branch-from-one-sft-checkpoint)

[MiniMind](https://github.com/jingyaogong/minimind) is a small language model by Jingyao Gong and contributors. Its base model has learned to continue text. How do we teach it to answer a question in the format we ask for? One way is to show it conversations with good answers. This is called **supervised fine-tuning (SFT)**.

Start below by comparing two published models on a CPU, one before and one after fine-tuning. To see how the base model learns to continue text, [train it from scratch on one GPU](minimind_pretrain.md).

**Can a model get the answer right but ignore the instruction?** Asked for just one digit, the published 64M SFT model gave the correct sum and then explained it. This is a useful distinction when deciding what to reward.

```text
Pretrained MiniMind → supervised fine-tuning (SFT)
                       ├─ DPO: learn from ranked pairs
                       ├─ PPO: score replies and train a critic
                       ├─ GRPO: compare replies to the same prompt
                       └─ Agentic RL: use GRPO to compare whole conversations with a tool
```

Choose one branch after SFT. The bundled model, tokenizer and data processing come from [MiniMind](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98) (Apache-2.0). TinyExp loads [pinned weights](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91).

## Compare replies on CPU

The [comparison script](https://github.com/HKUST-SAIL/tinyexp/blob/dev/scripts/compare_minimind.py) downloads two published checkpoints (about 275 MB total). No training or reward model is needed. Clone `v0.3.0` first: the pip wheel does not include `scripts/`. Run all commands from the repository root in a fresh Python 3.12 environment. Local MiniMind pins Transformers 4.57.6; keep it separate from Wan and Colab.

```bash
git clone --depth 1 --branch v0.3.0 https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python3.12 -m venv ~/.venvs/tinyexp-minimind
source ~/.venvs/tinyexp-minimind/bin/activate
python -m pip install -e ".[pytorch]" "transformers==4.57.6"
python -m scripts.compare_minimind
python -m scripts.compare_minimind --prompt "Reply with one digit: what is 3 plus 5?"
```

| Exact prompt | Pretrained | Published SFT |
| --- | --- | --- |
| 请只回答一个数字：3 加 5 等于几？ | Repeated `3 加拿大` until the limit | `3 + 5 = 8` followed by `答案是 **8**。` |
| 把“早上好”翻译成英文。 | Only newlines | `“早上好”翻译成英文是“Beginning of the day”。` |
| 用一句话解释为什么会下雨。 | Only newlines | Began a list with `下雨的原因主要有以下几点：` and hit the limit |

These are excerpts from the **published** models, not the result of fine-tuning on four chats. We used the same chat template, `open_thinking=False`, greedy decoding and at most 48 new tokens per question on CPU (PyTorch 2.11.0, Transformers 4.57.6). `EOS` means the model ended its reply; `limit` means generation stopped at the cap. The base model was not instruction-tuned for this template. This probes chat behavior, not general capability. The questions are absent from the bundled examples; upstream training overlap is unknown.

## Choose a training signal

| What do you have? | Recipe | What the model learns from |
| --- | --- | --- |
| Chats with example answers | Supervised fine-tuning (SFT) | The model learns to reproduce the assistant’s answers. One bundled chat pairs “2+2?” with “4”. |
| The same kind of chats, and you want a small adapter | LoRA | The adapter learns from the example answers while the base weights stay frozen. |
| Two ranked replies to the same prompt | Direct preference optimization (DPO) | The bundled arithmetic pair prefers “4” over “5”. Training uses both replies and a frozen SFT reference model. |
| Prompts and a reward model | Group relative policy optimization (GRPO) | The policy generates several replies to each prompt and learns from their relative rewards. |
| Prompts and a reward model, and you want to train a critic | Proximal policy optimization (PPO) | The policy generates replies and a critic learns to estimate their value. |
| A tool and answers you can check | [Agentic RL with GRPO](#train-with-a-tool) | Compare four attempts at the same problem. Give credit for getting the right value from the tool and for returning it in the requested format. |

## Fine-tune on four chats

These recipes use MiniMind-3 Dense (64M parameters). In the environment above, use CUDA-enabled PyTorch and one BF16-capable GPU. Install `datasets` for the chat and preference data. The [reward model examples](#learn-from-a-reward-model) need additional dependencies. The [tool example](#train-with-a-tool) runs with just the initial MiniMind installation. For CPU training, try the [arithmetic lab](minimind_arithmetic.md).

```bash
python -m pip install "datasets==3.6.0"
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_sft_exp launcher=mp
```

## Train and merge a LoRA adapter

In the same activated environment as the SFT walkthrough, train the adapter on the four bundled chats, then merge it on CPU.

```bash
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_lora_exp launcher=mp
python -m tinyexp.examples.language_models.minimind.minimind_lora_exp mode=merge resume_from=./output/minimind_lora_exp/last.ckpt
```

`last.ckpt` contains the adapter and training state. `merged.pth` in the same directory contains the full model weights. Use the same base weights and LoRA settings for training and merging.

## Learn from preferred replies

```bash
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_dpo_exp launcher=mp
```

The default run uses four preference pairs. Each JSONL record has `chosen` and `rejected` conversations with the same user prompt and different assistant replies. Set `dataloader_cfg.data_path` to train on your own pairs. Look for `log.txt` and `last.ckpt` under `./output/minimind_dpo_exp/`.

## Learn from a reward model

Install the additional dependencies in the SFT environment, then choose one of the two runs.

```bash
python -m pip install "sentencepiece==0.2.1" einops

# Compare rewards within a group of replies.
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_grpo_exp launcher=mp

# Train a policy and a critic.
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_ppo_exp launcher=mp
```

Both recipes generate replies to four bundled prompts and score them with an InternLM2 reward model. The MiniMind SFT and reward weights together require about 3.5 GB of downloads on first use. Each run writes `log.txt` and `last.ckpt` in its own experiment directory. The PPO checkpoint includes both the policy and the critic.

The last assistant message in each [RLAIF record](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/assets/minimind/rlaif_smoke.jsonl) is removed before generation. Earlier turns remain. The shared [reward function](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_grpo_exp.py) clips the [InternLM2 score](https://huggingface.co/internlm/internlm2-1_8b-reward/tree/25f3593492ab4625ce00fce8c5e67802d6e702ca) to `[-3, 3]`, adds length and formatting terms and penalizes repeated trigrams. A higher reward does not guarantee a correct answer. The pinned reward model loads custom Python code; only use trusted sources.

With the default settings, PPO generates one reply per prompt and estimates token advantages with a critic. GRPO generates six replies per prompt and normalizes rewards within each group. Both allow up to 128 new tokens per reply. Four prompts therefore produce 4 versus 24 replies, not equal amounts of work.

## Train with a tool

**If a calculator returns `186`, will the model reply with just `186`?** On one of the [four bundled problems](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/assets/minimind/agent_smoke.jsonl), MiniMind called `multiply(31, 6)` and got `186`. It called the tool again, then replied `The product of 31 × 6 is 186.` The arithmetic was right. The extra words cost it the two points for the final answer.

Run the [Agentic RL example](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_agent_exp.py) on one BF16 CUDA GPU in the [environment above](#compare-replies-on-cpu). It starts from the published SFT weights and checks answers locally. You can skip the reward model download.

```bash
python -m tinyexp.examples.language_models.minimind.minimind_agent_exp mode=help
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_agent_exp launcher=mp
```

Each attempt, or **trajectory**, includes the model’s calls, the tool’s replies and any final answer. On each turn the model can call `multiply` once with two integers or give its answer. It sees previous tool replies when choosing what to do next. GRPO compares four trajectories per problem and trains on the model’s calls and answers. Tool replies and turn-ending tokens stay in context but are excluded from the loss.

Open `./output/minimind_agent_exp/log.txt`. Each update covers two problems and eight trajectories. The run saves the policy and training state in `last.ckpt` in the same directory.

| What happened during a trajectory? | Count in the log | Points |
| --- | --- | ---: |
| The tool returned the target value at least once | `tool_hits` | +1 |
| The entire final reply matched the expected integer | `answer_hits` | +2 |
| The model ran out of turns or tokens | `unfinished` | −1 |

Add the points for each attempt. A model that gets `186` from the tool and keeps calling it until it runs out of turns scores zero. During training, 7 of 16 attempts got the target from the tool, 9 ran out of turns or tokens, and none returned just the correct integer. These counts can overlap. `tool_observations` counts every reply from the tool, including errors.

Try adding `reward_cfg.tool_reward=0 exp_name=no_tool_bonus` to the training command. Which attempts still earn a positive score? When `adv_std=0`, all attempts at each problem tied, so the rewards give GRPO no preference between them.

What if the model needs to add two products? The [Agentic RL benchmark](minimind_agent.md) checks whether two more epochs of demonstrations help it remember the final addition.

To supply your own problems, set `dataloader_cfg.data_path` to a JSONL file with one record per line. The model sees `messages`. The scorer uses `gt`.

```json
{"messages":[{"role":"user","content":"Use multiply to compute 17 × 6. Reply with just the integer."}],"gt":"102"}
```

By default the model has three turns (`rollout_cfg.max_turns`) and 128 new tokens per turn (`rollout_cfg.max_gen_len`). The 1,024-token limit (`dataloader_cfg.max_seq_len`) includes the prompt and tool replies.

## Branch from one SFT checkpoint

To start from **your own SFT run**, first [train on four chats](#fine-tune-on-four-chats). Set `model_cfg.pretrain_path` because each method starts a new optimizer. The distinct run names preserve the default runs. The first three branches use the same chat comparison. The tool example records its own results in `./output/from_sft_agent/log.txt`.

```bash
export CUDA_VISIBLE_DEVICES=0
SFT=./output/minimind_sft_exp/last.ckpt
python -m tinyexp.examples.language_models.minimind.minimind_dpo_exp model_cfg.pretrain_path="$SFT" exp_name=from_sft_dpo
python -m tinyexp.examples.language_models.minimind.minimind_ppo_exp model_cfg.pretrain_path="$SFT" exp_name=from_sft_ppo
python -m tinyexp.examples.language_models.minimind.minimind_grpo_exp model_cfg.pretrain_path="$SFT" exp_name=from_sft_grpo
python -m scripts.compare_minimind "$SFT" ./output/from_sft_dpo/last.ckpt ./output/from_sft_ppo/last.ckpt ./output/from_sft_grpo/last.ckpt
python -m tinyexp.examples.language_models.minimind.minimind_agent_exp model_cfg.pretrain_path="$SFT" exp_name=from_sft_agent
```

The comparison prints both published baselines first, then the policy from each trusted full-model checkpoint. Do not supply adapter-only checkpoints.

## Did the replies change?

**The weights changed, but the greedy replies did not.** The local SFT run made five updates on four chats. DPO, PPO and GRPO each started from that exact checkpoint, verified by SHA-256. Under the default chat template, all four local models produced only newlines up to the 48-token limit on all three questions above. These are not the published SFT model's answers.

The tokenizer inserts an empty `<think>` block even with `open_thinking=False`. The [training preprocessor](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/dataset.py) sometimes removes it. Repeat the comparison with only that trailing block removed:

```bash
python -m scripts.compare_minimind --strip-empty-think ./output/minimind_sft_exp/last.ckpt ./output/from_sft_dpo/last.ckpt ./output/from_sft_ppo/last.ckpt ./output/from_sft_grpo/last.ckpt
```

| Question | Local SFT, DPO, PPO and GRPO with the block removed | Interpretation |
| --- | --- | --- |
| 3 + 5, one digit only | `3 加 5 等于 8。` (9 tokens, EOS) | Correct sum, wrong format |
| Translate 早上好 | `你好` (2 tokens, EOS) | Not English |
| Explain rain | Repeated `雨水` (48 tokens, limit) | No explanation |

All four checkpoints agreed again. Changing the prompt format affected these replies more visibly than the few policy updates. This does not establish that removing the block helps other models or prompts.

## What did the runs cost?

One RTX 4080, PyTorch 2.11.0+cu128, Transformers 4.57.6, seed 42, cached weights and bundled data. Each run started in a fresh process. The second run reproduced every policy tensor from the first run for each method.

| Method | Policy updates | First / repeat (s) | Repeat loop (s) | Updates/s | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT | 5 | 5.00 / 2.96 | 0.60 | 8.32 | 2.31 |
| DPO | 2 | 3.63 / 3.18 | 0.50 | 4.04 | 1.51 |
| PPO | 4 | 24.69 / 10.57 | 2.75 | 1.46 | 5.67 |
| GRPO | 2 | 8.90 / 8.85 | 3.96 | 0.50 | 5.58 |
| Agentic RL | 2 | 18.01 / 17.01 | 12.58 | 0.16 | 3.46 |

Total time covers `Exp.run()`, including loading and checkpoint writes, excluding imports and downloads. Loop time starts at the first training loader construction and ends just before saving, with CUDA synchronized at both boundaries. Throughput uses unrounded loop time. Peak memory is PyTorch's maximum allocated CUDA memory during the run, not a minimum device requirement.

PPO generated 215 tokens in 4 replies (78.2 tokens/s) and GRPO generated 1,487 in 24 replies (375.4 tokens/s). Agentic RL generated 16 trajectories one at a time, with 1,224 tokens across 34 model turns (97.3 tokens/s). Counts include the first EOS of each turn and exclude padding and tool replies. Rates include scoring and optimization.

The two batch rewards were −2.1572 and −1.6938 for PPO, −2.2135 and −1.9593 for GRPO, and 0 and −0.25 for the locally scored tool example. The batches contain different prompts, so a change in reward alone tells us little about learning.

## Starting weights and data

SFT starts from `pretrain_768.pth`. LoRA, DPO, GRPO, PPO and Agentic RL each start directly from the published `full_sft_768.pth` by default. The tokenizer and small datasets are bundled. Once the required weights are cached, set `HF_HUB_OFFLINE=1` to reuse them offline.

For local inputs, set `model_cfg.pretrain_path` to the corresponding model weights and `dataloader_cfg.data_path` to your JSONL file. GRPO and PPO also accept `reward_cfg.model_path` for a trusted local reward model.
