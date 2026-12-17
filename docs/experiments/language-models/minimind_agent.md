# MiniMind Agentic RL benchmark

Asked to calculate `(95 × 5) + (77 × 9)`, MiniMind used a tool to obtain `475` and `693`, then replied `693`. Both products were correct. Why did it skip the addition?

We trained MiniMind-3 Dense 64M on the same demonstrations for two or four epochs of supervised fine-tuning (SFT). Here is what each model did on that test problem.

| Model | First two calls | After receiving `693` | Final reply |
| --- | --- | --- | --- |
| 2 epochs of SFT | `multiply(95, 5)`, `multiply(77, 9)` | Stopped calling tools | `693` |
| 4 epochs of SFT | `multiply(95, 5)`, `multiply(77, 9)` | Called `add(475, 693)` | `1168` |

## Do two more epochs help the model remember the addition?

Each model gets the same 48 test problems. One call gives a product, two calls add a number to a product, and three calls add two products. **Task success** requires using the tools for every operation with the given inputs and replying with just the correct integer. Either product can come first, and the tools accept operands in either order. The chart and tables show the first run.

![Tasks solved out of 16 at each level, from one to three calls. Two epochs of SFT solved 12, 13 and 6, then 13, 11 and 4 after GRPO. Four epochs solved 16, 16 and 15, then 16, 15 and 15 after GRPO.](../../assets/minimind-agent.png)

The two-epoch model made extra calls after getting the right product on all four one-step problems it missed. On three-step problems it often stopped early, giving the second product as its answer on nine of its ten misses. **Four epochs raised three-step success from 6/16 to 15/16.**

Would swapping the products change the answer? We took 24 new problems with two three-digit products each and tested both orders, giving 48 prompts. The last column counts problems solved in both orders.

| Model | Got both products | Stopped after both products | Tasks solved | Solved in both orders |
| --- | ---: | ---: | ---: | ---: |
| 2 epochs of SFT | 43/48 | 19/48 | 15/48 | 1/24 |
| 4 epochs of SFT | 43/48 | 0/48 | 41/48 | 18/24 |
| 4 epochs of SFT → GRPO | 43/48 | 0/48 | 41/48 | 17/24 |

Both SFT models obtained the two correct products 43 times. With two more epochs, the model passed them to `add` more often.

When we retrained with the same seed, increasing SFT from two to four epochs raised three-step success from 5/16 to 13/16 and success on the order test from 12/48 to 33/48. On nine prompts in the order test, the four-epoch model obtained the correct sum but requested another `add` on its final turn. For example, after getting `686 + 415 = 1101`, it asked for `686 + 1101`. The request never ran because the model had used all four turns without giving an answer.

## What can GRPO learn after SFT?

GRPO compares four attempts at each training problem. The model earns one point if a tool returns the final target and two for replying with just the correct integer. It loses one if it runs out of turns or tokens. Intermediate products earn no separate reward.

In the first run after four epochs of SFT, seven of the eight three-step training problems scored `[3, 3, 3, 3]`. The other scored `[0, 0, 0, 0]`. In both cases each score equals its group mean, so **every relative advantage is zero**. The rewards give the model no way to prefer one attempt over another.

On the repeat run, four of the eight three-step groups had unequal scores. For example, `(29 × 2) + (79 × 8)` went from four zeros to `[3, 0, 3, 3]`. After GRPO, the model made two additions it had skipped, raising three-step success from 13/16 to 15/16. On the order test, it gained three correct answers and lost three, holding steady at 33/48. Two runs with one seed and one Chinese prompt template give limited evidence for a consistent improvement from GRPO.

## Reproduce the benchmark

Follow the [setup instructions](minimind.md#compare-replies-on-cpu) and run from the repository root. To inspect a tool response on CPU, start with the published weights (about 138 MB on first download). On the first problem the model chose `multiply` but sent empty arguments `{}`. Compare `turns` with `observations` to see the tool's error message.

```bash
ROOT=./output/minimind_agent_lab
OMP_NUM_THREADS=4 python -m scripts.minimind_agent baseline --root "$ROOT" --split validation --cpu
head -n 1 "$ROOT/baseline/validation.jsonl"
```

The [script](https://github.com/HKUST-SAIL/tinyexp/blob/dev/scripts/minimind_agent.py) uses seed 42 to generate 32 demonstrations, 8 GRPO training problems, 6 validation problems and 16 test problems per level. Intermediate results and final answers never overlap across splits. One, two, four and eight epochs of SFT solved 6, 11, 17 and 17 validation problems respectively, so four epochs is the default.

Use one BF16-capable CUDA GPU. Both SFT runs start from the same published weights. Each `sft_grpo` run loads `sft/last.ckpt` from its own directory. Evaluation uses greedy decoding with up to four turns per problem and 64 new tokens per turn.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m scripts.minimind_agent sft --root "$ROOT/e2" --sft-epochs 2
python -m scripts.minimind_agent sft --root "$ROOT/e4"
for run in e2 e4; do
    python -m scripts.minimind_agent sft_grpo --root "$ROOT/$run"
    for method in sft sft_grpo; do
        python -m scripts.minimind_agent "$method" --root "$ROOT/$run" --split test
    done
    python -m scripts.minimind_agent sft --root "$ROOT/$run" --split paired
done
python -m scripts.minimind_agent sft_grpo --root "$ROOT/e4" --split paired
```

Read `by_level` in `test.json` and inspect the transcripts in `test.jsonl`. In `paired.json`, `both_orders` counts problems solved in both orders. Open `e4/sft_grpo/rewards.jsonl` and count how many problems with `level` 3 have at least two distinct values in `scores`.

| Training stage | Updates | Time | Peak allocated GPU memory |
| --- | ---: | ---: | ---: |
| 2 epochs of SFT | 48 | 7.46 s | 1,969 MiB |
| 4 epochs of SFT | 96 | 12.23 s | 1,969 MiB |
| GRPO after 2 epochs | 12 | 63.71 s | 4,699 MiB |
| GRPO after 4 epochs | 12 | 65.81 s | 4,508 MiB |

We used one RTX 4080 with PyTorch 2.11.0+cu128 and Transformers 4.57.6. SFT uses batches of four and a cosine schedule starting at `1e-5` over the full run. GRPO runs for one epoch with batches of two and starts at `1e-6`. Times include loading cached weights and saving the checkpoint.
