"""Compare MiniMind alignment recipes on disjoint addition problems.

See docs/experiments/language-models/minimind_arithmetic.md.
"""

import argparse
import json
import random
import re
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import TensorDataset

from tinyexp.examples.language_models.minimind.minimind_dpo_exp import Exp as DPO
from tinyexp.examples.language_models.minimind.minimind_grpo_exp import Exp as GRPO
from tinyexp.examples.language_models.minimind.minimind_ppo_exp import Exp as PPO
from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp as SFT

METHODS = {"sft": SFT, "dpo": DPO, "ppo": PPO, "grpo": GRPO}
MAX_REPLY = 16


def problems() -> dict[str, list[tuple[int, int]]]:
    pairs = [(a, b) for a in range(10, 90) for b in range(1, 10)]
    random.Random(42).shuffle(pairs)  # noqa: S311
    return {"train": pairs[:512], "validation": pairs[512:592], "test": pairs[592:]}


def prompt(tokenizer, a: int, b: int) -> str:
    question = f"计算 {a} + {b}，只输出一个整数。"  # noqa: RUF001
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True, open_thinking=False
    )


def grade(text: str, answer: int) -> tuple[bool, bool]:
    # Match a whole answer, not a number inside a denial, a percentage or a list of guesses.
    match = re.fullmatch(r"(?:(?i:answer:)|答案是)?\s*([0-9]+)[.。]?", text.strip())
    return match is not None and match[1] == str(answer), re.fullmatch(r"0|[1-9][0-9]*", text) is not None


class ArithmeticReward(GRPO.RewardCfg):
    def build_reward(self, device):
        def score(prompts, completions, group_size):
            scores = []
            for i, text in enumerate(completions):
                a, b = re.search(r"计算 ([0-9]+) \+ ([0-9]+)", prompts[i // group_size]).groups()
                correct, formatted = grade(text, int(a) + int(b))
                scores.append(2.0 * correct + formatted)
            return torch.tensor(scores, device=device)

        return score


def training_data(method: str, tokenizer):
    pairs = problems()["train"]
    prompts = [prompt(tokenizer, a, b) for a, b in pairs]
    if method in ("ppo", "grpo"):
        return prompts

    rows, masks = [], []
    for i, (a, b) in enumerate(pairs):
        prefix = tokenizer.encode(prompts[i], add_special_tokens=False)
        replies = [str(a + b)]
        if method == "dpo":
            # Half the negatives violate only the format; the others are off by one.
            replies.append(f"答案是{a + b}。" if i % 2 else str(a + b + (1 if i % 4 else -1)))
        for text in replies:
            response = [*tokenizer.encode(text, add_special_tokens=False), tokenizer.eos_token_id]
            rows.append(torch.tensor(prefix + response))
            masks.append(torch.tensor([False] * len(prefix) + [True] * len(response)))
    tokens = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=tokenizer.pad_token_id)
    mask = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
    if method == "sft":
        return TensorDataset(tokens, tokens.masked_fill(~mask, -100))
    return TensorDataset(tokens.view(len(pairs), 2, -1), mask.view(len(pairs), 2, -1))


def build_experiment(method: str, root: Path, after_sft: bool):
    start = str(root / "sft" / "last.ckpt") if after_sft else ""
    name = f"sft_{method}" if after_sft else method
    exp = METHODS[method](exp_name=name, output_root=str(root), model_cfg=GRPO.ModelCfg(pretrain_path=start))

    class ArithmeticData(type(exp.dataloader_cfg)):
        def build_train_dataset(self, tokenizer):
            return training_data(method, tokenizer)

    exp.dataloader_cfg = ArithmeticData(train_batch_size_per_device=8)
    exp.train_cfg.epochs = 2
    exp.optimizer_cfg.lr = 1e-5 if method == "sft" else 1e-6
    if method in ("ppo", "grpo"):
        exp.reward_cfg = ArithmeticReward()
        exp.rollout_cfg.max_gen_len = MAX_REPLY
        exp.dataloader_cfg.thinking_ratio = 0.0
    if method == "ppo":
        exp.train_cfg.mini_batch_size = 8
    if method == "grpo":
        exp.rollout_cfg.num_generations = 4
    return exp


def train(method: str, root: Path, after_sft: bool) -> None:
    exp = build_experiment(method, root, after_sft)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    exp.run()
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    print(
        json.dumps(
            {"method": exp.exp_name, "elapsed_s": elapsed, "peak_mib": torch.cuda.max_memory_allocated() / 2**20}
        )
    )


@torch.inference_mode()
def evaluate(method: str, root: Path, split: str) -> None:
    config = GRPO.ModelCfg()
    if method != "baseline":
        config.pretrain_path = str(root / method / "last.ckpt")
    tokenizer = config.build_tokenizer()
    model = config.build_model().cuda().eval()
    pairs = problems()[split]
    rows = []
    for start in range(0, len(pairs), 16):
        batch = pairs[start : start + 16]
        inputs = tokenizer(
            [prompt(tokenizer, a, b) for a, b in batch],
            return_tensors="pt",
            padding_side="left",
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
        ).to("cuda")
        ids = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=MAX_REPLY,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )
        replies = ids[:, inputs.input_ids.size(1) :].tolist()
        for (a, b), tokens in zip(batch, replies):
            # Batched generation pads finished sequences with EOS until every sequence stops.
            hit_limit = tokenizer.eos_token_id not in tokens
            if not hit_limit:
                tokens = tokens[: tokens.index(tokenizer.eos_token_id) + 1]
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            correct, formatted = grade(text, a + b)
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "reply": text,
                    "generated_tokens": len(tokens),
                    "hit_token_limit": hit_limit,
                    "correct": correct,
                    "format": formatted,
                    "both": correct and formatted,
                }
            )
    folder = root / method
    folder.mkdir(exist_ok=True, parents=True)
    results = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (folder / f"{split}.jsonl").write_text(results, encoding="utf-8")
    print(method, split, len(rows), {key: sum(row[key] for row in rows) for key in ("correct", "format", "both")})
    limited = sum(row["hit_token_limit"] for row in rows)
    print(f"Reached {MAX_REPLY} tokens without EOS: {limited}/{len(rows)} ({limited / len(rows):.1%})")
    for carry in (False, True):
        group = [row for row in rows if (row["a"] % 10 + row["b"] >= 10) == carry]
        print(f"carry={carry}: {sum(row['both'] for row in group)}/{len(group)} exact")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["baseline", *METHODS])
    parser.add_argument("--root", type=Path, required=True, help="Directory for checkpoints and replies")
    parser.add_argument("--after-sft", action="store_true", help="Use the branch starting at ROOT/sft/last.ckpt")
    parser.add_argument("--split", choices=["validation", "test"], help="Only evaluate an existing model")
    args = parser.parse_args()
    if args.method == "baseline" and not args.split:
        parser.error("Use --split validation or --split test for the unmodified baseline")
    if args.after_sft and args.method in ("baseline", "sft"):
        parser.error("--after-sft requires dpo, ppo or grpo")
    if args.root.exists() and not args.root.is_dir():
        parser.error(f"--root must be a directory: {args.root}")
    name = f"sft_{args.method}" if args.after_sft else args.method
    if args.after_sft or (args.split and args.method != "baseline"):
        checkpoint = args.root / (name if args.split else "sft") / "last.ckpt"
        if not checkpoint.is_file():
            parser.error(f"Missing checkpoint: {checkpoint}. Train {checkpoint.parent.name} first or check --root.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error(
            "The full benchmark needs a BF16-capable CUDA GPU. For CPU, open notebooks/minimind_arithmetic.ipynb "
            "in Colab or run python -m scripts.compare_minimind."
        )
    if args.split:
        evaluate(name, args.root, args.split)
    else:
        train(args.method, args.root, args.after_sft)


if __name__ == "__main__":
    main()
