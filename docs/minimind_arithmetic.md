# MiniMind arithmetic lab

[简体中文](minimind_arithmetic.zh-CN.md) · **[Open the notebook in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/minimind_arithmetic.ipynb)** · [720 problems](https://huggingface.co/datasets/zengarden/tinyexp-minimind-arithmetic) · [MiniMind basics](minimind.md)

[MiniMind](https://github.com/jingyaogong/minimind) is a small language model by Jingyao Gong and contributors. Can it learn to reply with just a number before it learns to add? Start in Colab, [ask one question locally](#ask-one-question-locally), then [run the full GPU comparison](#reproduce-the-benchmark).

## Try the arithmetic lab on CPU

Choose **Runtime > Run all** in a fresh CPU runtime. Colab uses Transformers 5.24.1+ and Hugging Face Hub 1.32+. It downloads the published SFT model (about 138 MB). The lab teaches by example (SFT) for two epochs on 128 problems by default. GRPO then compares four replies per question on 16 fixed training problems over four updates. Each trial resets the starting model and uses the same 80 validation questions, not the GPU test set.

Compare **Integer only** (format) with **Both** (correct sum and format). **Hit token limit** counts replies that ran out of tokens before the model stopped; lower is better. During training, look for groups with different rewards: even a high average gives GRPO no preference if all four replies tie.

Try one change at a time:

1. Set `numeric_weight` from 2 to 0, keep `format_weight` at 1 and rerun sections 2 and 3. For `37 + 6`, both `42` and `43` now score one point.
2. Restore the weights and rerun section 2. Uncheck `use_examples` and rerun section 3. How many groups still have unequal rewards?
3. Recheck `use_examples`, change `training_examples` and rerun sections 1 and 3. More examples also mean more SFT updates. Separately, try raising `max_new_tokens` from 16 in section 3. This changes the limit for both training replies and evaluation.

### Ask one question locally

The pip wheel omits `scripts/`. Clone `dev` and work from the repository root in a clean Python 3.12 environment. Local MiniMind requires Transformers 4.57.6. Do not share this environment with Wan or Colab. If you completed [CPU setup](minimind.md#compare-replies-on-cpu), just run the last command.

```bash
git clone --branch dev https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python3.12 -m venv ~/.venvs/tinyexp-minimind
source ~/.venvs/tinyexp-minimind/bin/activate
python -m pip install -e ".[pytorch]" "transformers==4.57.6"
python -m scripts.compare_minimind --prompt "计算 63 + 3，只输出一个整数。"
```

This downloads the two published models (about 275 MB total) and compares replies without training. It allows 48 new tokens, not the benchmark's 16. Check whether the model says `66` and whether it stops there.

## Arithmetic benchmark

**Historical GPU results.** Training used a looser numeric check: a regular expression extracted the only numeric string anywhere in the reply. We rechecked the 1,024 original test replies (8 × 128) with the current rules, without retraining. The counts below did not change. A fresh run uses the new rule for rewards too, so it may learn differently.

**Getting the format right was much easier than getting the sum right.** On 128 held-out questions, arithmetic SFT produced a bare integer every time, but only 20 were correct. Further PPO and GRPO training each reached 33 correct. Only 25 of those successes were shared.

![Exact answers split by carry: SFT 15 and 5; then DPO 16 and 8, PPO 29 and 4, GRPO 31 and 2.](assets/minimind-arithmetic.png)

The gain came mostly from **questions without a carry**. On the 62 questions requiring a carry, PPO and GRPO after SFT got only 4 and 2 right. A rule that ignores the second operand and always adds five would score 19/128 overall. This run does not demonstrate reliable addition.

### Two starting points

The first four training runs all started from the published `full_sft_768.pth`. Direct PPO and GRPO received zero reward in all 128 training batches and scored no exact hits on validation. We added a second comparison using the same arithmetic SFT checkpoint for each branch, then evaluated all settings on the untouched test split. The second group saw two extra epochs of demonstrations. These are not equal-budget runs.

| Run | Numeric hits | Valid format | Both | Updates | Time | Peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Published SFT, no arithmetic training | 0 | 0 | 0 | 0 | n/a | n/a |
| Arithmetic SFT | 20 | 128 | 20 | 128 | 11.13 s | 1,268 MiB |
| Direct DPO | 0 | 0 | 0 | 128 | 11.31 s | 1,547 MiB |
| Direct PPO | 0 | 0 | 0 | 256 | 55.18 s | 2,559 MiB |
| Direct GRPO | 0 | 0 | 0 | 128 | 35.35 s | 2,174 MiB |
| Arithmetic SFT → DPO | 24 | 128 | 24 | 128 | 11.81 s | 1,547 MiB |
| Arithmetic SFT → PPO | 33 | 128 | 33 | 256 | 41.37 s | 2,543 MiB |
| Arithmetic SFT → GRPO | 33 | 128 | 33 | 128 | 18.61 s | 1,964 MiB |

Counts are out of 128. Costs are per stage, not cumulative. Time covers `Exp.run()` with CUDA synchronization, cached weights, loading and saving on one RTX 4080 (PyTorch 2.11.0+cu128, Transformers 4.57.6). Results are from one seed. Time per update differs because methods do different work.

For the first test question, `63 + 3`, the original model started describing a Python solution. Arithmetic SFT, SFT → DPO and SFT → PPO answered `69`. SFT → GRPO answered `66`.

Direct PPO and direct GRPO each averaged exactly **16 effective tokens per reply in every one of 128 training batches**. That was the cap. Explanations can use up the budget before the answer appears. The old records lack end-of-sequence (EOS) flags: a reply could have ended on token 16. We cannot infer a truncation rate or conclude the model cannot add.

### Data and scoring

The [experiment script](https://github.com/HKUST-SAIL/tinyexp/blob/dev/scripts/minimind_arithmetic.py) shuffles all 720 pairs of 10–89 plus 1–9 with seed 42: 512 train, 80 validation and 128 test. No operand pair repeats across splits. This does not rule out overlap with upstream pretraining. All models see the same chat template with `open_thinking=False` and the prompt `计算 63 + 3，只输出一个整数。` with the operands substituted. Evaluation uses greedy decoding.

- **Numeric hit today:** the canonical integer must equal the sum. Surrounding whitespace, a single final period (`.` or `。`) and an explicit prefix such as `Answer:` or `答案是` are allowed. The pattern matches the whole reply, not its meaning. For `63 + 3`, `答案是66。` passes but `not 66` does not.
- **Format:** only a canonical unsigned ASCII integer, with no whitespace, punctuation or extra leading zeros. `69` earns only the format point; `66` earns both checks.
- **SFT** learns the correct integer. **DPO** prefers it over an off-by-one integer in half the pairs, and over a verbose correct reply in the other half.
- **PPO and GRPO** use `2 × numeric hit + format` instead of InternLM2. After arithmetic SFT, both received positive mean rewards in all 128 batches. A positive mean alone does not imply an advantage within every GRPO group.

### Reproduce the benchmark

Use the local environment above with CUDA-enabled PyTorch and one BF16-capable GPU, including for evaluation. The full run wrote 6.5 GiB. Reserve **at least 8 GiB** beyond the model cache and environment. Arithmetic generates problems and scores replies locally, so it needs neither `datasets` nor reward weights.

Run from the repository root with a fresh output directory. Each stage uses two epochs and eight prompts per batch. Initial learning rates are `1e-5` for SFT and `1e-6` for the other policies. PPO uses two passes per batch; GRPO samples four replies per prompt.

```bash
export CUDA_VISIBLE_DEVICES=0
ROOT=./output/minimind_addition
python -m scripts.minimind_arithmetic baseline --root "$ROOT" --split validation
for method in sft dpo ppo grpo; do
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT"
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --split validation
done
for method in dpo ppo grpo; do
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --after-sft
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --after-sft --split validation
done
```

Freeze settings before testing. Continue in the same shell so `ROOT` is still set. `--after-sft` reads `sft/last.ckpt` and writes to `sft_dpo`, `sft_ppo` or `sft_grpo`. Only load trusted checkpoints.

```bash
for method in baseline sft dpo ppo grpo; do
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --split test
done
for method in dpo ppo grpo; do
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --after-sft --split test
done
```

Each `test.jsonl` records the operands, raw reply and three scores. `generated_tokens` includes the first EOS but excludes later padding. `hit_token_limit` is true only if the reply reached the cap without EOS. The script reports the fraction of such replies as the truncation rate.
