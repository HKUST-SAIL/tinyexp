"""Compare MiniMind demonstrations and GRPO on one to three calculator calls.

Run from a checkout. See docs/experiments/language-models/minimind_agent.md.
"""

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Union

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import TensorDataset

from tinyexp.examples.language_models.minimind.minimind_agent_exp import (
    MULTIPLY,
    Exp,
    Trajectory,
    feedback_ids,
    parse_call,
    prompt_ids,
)
from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp as SFT
from tinyexp.examples.language_models.minimind.rollout import RolloutEngine
from tinyexp.tiny_engine.accelerator import CPUAccelerator

METHODS = ("baseline", "sft", "grpo", "sft_grpo", "sft_no_bonus")
ADD = {"type": "function", "function": {**MULTIPLY["function"], "name": "add", "description": "Add two integers."}}
TOOLS = (MULTIPLY, ADD)


@dataclass
class CalculatorRollout(Exp.RolloutCfg):
    tools = TOOLS
    max_gen_len: int = 64
    max_turns: int = 4


@dataclass
class Problem:
    expression: str
    steps: list[tuple[str, int, int]]

    @property
    def results(self) -> list[int]:
        return [a * b if name == "multiply" else a + b for name, a, b in self.steps]

    def prompt(self, tokenizer) -> list[int]:
        text = f"请用工具逐步计算 {self.expression}，每步调用一次工具，最后只输出整数。"  # noqa: RUF001
        return prompt_ids(tokenizer, [{"role": "user", "content": text}], TOOLS)


def three_step(a: int, b: int, c: int, d: int) -> Problem:
    return Problem(
        f"({a} × {b}) + ({c} × {d})",  # noqa: RUF001
        [("multiply", a, b), ("multiply", c, d), ("add", a * b, c * d)],
    )


def paired_problems() -> list[Problem]:
    # Freeze the held-out pairs so later changes to the training set cannot change this comparison.
    operands = [
        (67, 8, 81, 9),
        (98, 7, 83, 5),
        (88, 7, 71, 6),
        (62, 5, 74, 8),
        (78, 8, 92, 5),
        (99, 9, 61, 4),
        (59, 6, 43, 4),
        (86, 9, 86, 6),
        (53, 4, 67, 6),
        (73, 7, 46, 7),
        (67, 4, 47, 7),
        (64, 8, 73, 4),
        (90, 9, 56, 8),
        (44, 7, 47, 9),
        (61, 3, 97, 7),
        (86, 7, 69, 7),
        (76, 9, 66, 5),
        (85, 9, 62, 8),
        (57, 7, 81, 7),
        (71, 8, 86, 5),
        (47, 6, 83, 9),
        (87, 8, 61, 5),
        (83, 4, 73, 9),
        (45, 9, 59, 7),
    ]
    rows = []
    for a, b, c, d in operands:
        rows.extend((three_step(a, b, c, d), three_step(c, d, a, b)))
    return rows


def problems() -> dict[str, list[Problem]]:
    rng = random.Random(42)  # noqa: S311
    pairs = [(a, b) for a in range(10, 100) for b in range(2, 10)]
    used = set()
    splits = {}
    for split, count in (("sft", 32), ("grpo", 8), ("validation", 6), ("test", 16)):
        rows = []
        for level in (1, 2, 3) * count:
            for _ in range(10000):
                a, b = rng.choice(pairs)
                c, d = rng.choice(pairs)
                product = f"{a} × {b}"  # noqa: RUF001
                problem = Problem(product, [("multiply", a, b)])
                if level == 2:
                    problem.expression = f"({product}) + {c}"
                    problem.steps.append(("add", a * b, c))
                elif level == 3:
                    problem = three_step(a, b, c, d)
                # Hold out intermediate products as well as final answers.
                results = set(problem.results)
                if len(results) == level and used.isdisjoint(results):
                    used.update(results)
                    rows.append(problem)
                    break
            else:
                raise ValueError("Increase the operand range to generate more disjoint problems")  # noqa: TRY003
        splits[split] = rows
    return splits


class Demonstrations(SFT.DataloaderCfg):
    def build_train_dataset(self, tokenizer) -> TensorDataset:
        rows, labels = [], []
        for problem in problems()["sft"]:
            tokens = problem.prompt(tokenizer)
            targets = [-100] * len(tokens)
            for (name, a, b), result in zip(problem.steps, problem.results):
                args = {"name": name, "arguments": {"a": a, "b": b}}
                text = f"<tool_call>\n{json.dumps(args)}\n</tool_call>"
                call = [*tokenizer.encode(text, add_special_tokens=False), tokenizer.eos_token_id]
                feedback = feedback_ids(tokenizer, str(result))
                tokens.extend(call + feedback)
                targets.extend(call + [-100] * len(feedback))
            answer = [*tokenizer.encode(str(problem.results[-1]), add_special_tokens=False), tokenizer.eos_token_id]
            rows.append(torch.tensor(tokens + answer))
            labels.append(torch.tensor(targets + answer))
        return TensorDataset(
            pad_sequence(rows, batch_first=True, padding_value=tokenizer.pad_token_id),
            pad_sequence(labels, batch_first=True, padding_value=-100),
        )


class CalculatorTasks(Exp.DataloaderCfg):
    def build_train_dataset(self, tokenizer) -> list[dict]:
        return [
            {
                "prompt_ids": p.prompt(tokenizer),
                "gt": str(p.results[-1]),
                "expression": p.expression,
                "level": len(p.steps),
            }
            for p in problems()["grpo"]
        ]


@dataclass(repr=False)
class BenchmarkAgent(Exp):
    rewards: list[dict] = field(default_factory=list, init=False)

    def _sample(self, engine, prompts, reward):
        result, scores = super()._sample(engine, prompts, reward)
        groups = scores.view(len(prompts), self.rollout_cfg.num_generations)
        for task, values in zip(prompts, groups.tolist()):
            self.rewards.append({"expression": task["expression"], "level": task["level"], "scores": values})
        return result, scores


def build_experiment(method: str, root: Path) -> Union[SFT, BenchmarkAgent]:
    start = str(root / "sft" / "last.ckpt") if method in ("sft_grpo", "sft_no_bonus") else ""
    model = Exp.ModelCfg(pretrain_path=start)
    if method == "sft":
        exp = SFT(exp_name=method, output_root=str(root), model_cfg=model, dataloader_cfg=Demonstrations())
        exp.train_cfg.epochs = 4
    else:
        exp = BenchmarkAgent(exp_name=method, output_root=str(root), model_cfg=model, dataloader_cfg=CalculatorTasks())
        exp.rollout_cfg = CalculatorRollout()
        exp.optimizer_cfg.lr = 1e-6
        if method == "sft_no_bonus":
            exp.reward_cfg.tool_reward = 0.0
    return exp


def save_summary(folder: Path, stage: str, metrics: dict, started: float, device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
        metrics["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    metrics.update(method=folder.name, stage=stage, device=device, elapsed_s=perf_counter() - started)
    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    (folder / f"{stage}.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def train(exp: Union[SFT, BenchmarkAgent]) -> None:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    exp.run()
    folder = Path(exp.output_root) / exp.exp_name
    metrics = {"seed": exp.train_cfg.seed, "lr": exp.optimizer_cfg.lr, "epochs": exp.train_cfg.epochs}
    if isinstance(exp, BenchmarkAgent):
        varied = sum(len(set(row["scores"])) > 1 for row in exp.rewards)
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in exp.rewards)
        (folder / "rewards.jsonl").write_text(text, encoding="utf-8")
        metrics.update(
            tool_reward=exp.reward_cfg.tool_reward,
            groups=len(exp.rewards),
            varied_groups=varied,
            nonzero_advantage_rate=varied / len(exp.rewards),
        )
    save_summary(folder, "train", metrics, started, "cuda")


def grade(trace: Trajectory, problem: Problem) -> dict:
    # Products can arrive in either order. A sum is useful only after all its inputs are available.
    results = problem.results
    target = str(results[-1])
    remaining = dict(zip(map(str, results), problem.steps))
    valid = redundant = 0
    for turn, observation in zip(trace.turns, trace.observations):
        call = parse_call(turn)
        if call is None:
            continue
        valid += 1
        name, a, b = call
        ready = name == "multiply" or len(remaining) == 1
        if ready and remaining.get(observation) in (call, (name, b, a)):
            del remaining[observation]
        else:
            redundant += 1
    correct = not trace.unfinished and trace.answer == target
    return {
        "expression": problem.expression,
        "level": len(results),
        "target": target,
        "turns": trace.turns,
        "observations": trace.observations,
        "answer": trace.answer,
        "generated_tokens": trace.generated_tokens,
        "calls": len(trace.observations),
        "valid_calls": valid,
        "redundant_calls": redundant,
        "intermediate_hits": sum(str(value) not in remaining for value in results[:-1]),
        "tool_hit": target in trace.observations,
        "completed": not trace.unfinished,
        "correct": correct,
        "success": not remaining and correct,
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    calls = sum(row["calls"] for row in rows)
    valid = sum(row["valid_calls"] for row in rows)
    intermediate = sum(row["level"] - 1 for row in rows)
    return {
        "tasks": n,
        "calls": calls,
        "valid_calls": valid,
        "tool_call_valid_rate": valid / calls if calls else None,
        "tool_success_rate": sum(row["tool_hit"] for row in rows) / n,
        "final_answer_accuracy": sum(row["correct"] for row in rows) / n,
        "task_success_rate": sum(row["success"] for row in rows) / n,
        "trajectory_completion_rate": sum(row["completed"] for row in rows) / n,
        "intermediate_step_accuracy": (
            sum(row["intermediate_hits"] for row in rows) / intermediate if intermediate else None
        ),
        "redundant_calls": sum(row["redundant_calls"] for row in rows),
        "mean_generated_tokens": sum(row["generated_tokens"] for row in rows) / n,
    }


@torch.inference_mode()
def evaluate(method: str, root: Path, split: str, device: str) -> None:
    folder = root / method
    folder.mkdir(exist_ok=True, parents=True)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    exp = Exp(output_root=str(root))
    exp.rollout_cfg = CalculatorRollout()
    if method != "baseline":
        exp.model_cfg.pretrain_path = str(folder / "last.ckpt")
    accelerator = CPUAccelerator() if device == "cpu" else exp.accelerator_cfg.build_accelerator()
    try:
        tokenizer = exp.model_cfg.build_tokenizer()
        model = exp.model_cfg.build_model().to(accelerator.device).eval()
        engine = RolloutEngine(model, tokenizer, accelerator, do_sample=False)
        rows = []
        tasks = paired_problems() if split == "paired" else problems()[split]
        for problem in tasks:
            trace = exp.rollout_cfg.rollout_single(engine, problem.prompt(tokenizer), exp.dataloader_cfg.max_seq_len)
            rows.append(grade(trace, problem))
        results = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (folder / f"{split}.jsonl").write_text(results, encoding="utf-8")
        summary = summarize(rows)
        if split == "paired":
            summary.update(
                pairs=len(rows) // 2,
                both_orders=sum(a["success"] and b["success"] for a, b in zip(rows[::2], rows[1::2])),
                both_products=sum(r["intermediate_hits"] == 2 for r in rows),
                stopped_after_products=sum(
                    r["completed"] and r["intermediate_hits"] == 2 and r["calls"] == 2 for r in rows
                ),
            )
        else:
            summary["by_level"] = {str(i): summarize([r for r in rows if r["level"] == i]) for i in (1, 2, 3)}
        save_summary(folder, split, summary, started, device)
    finally:
        accelerator.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--root", required=True, type=Path, help="Directory for checkpoints, scores and trajectories")
    parser.add_argument("--split", choices=("validation", "test", "paired"), help="Evaluate without training")
    parser.add_argument("--sft-epochs", type=int, help="Epochs for SFT training (default: 4)")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for evaluation")
    args = parser.parse_args()
    if not args.split and (args.method == "baseline" or args.cpu):
        parser.error("Use --split for baseline or CPU evaluation")
    if args.sft_epochs is not None and (args.method != "sft" or args.split or args.sft_epochs < 1):
        parser.error("--sft-epochs must be positive and only applies to sft training")
    if args.root.exists() and not args.root.is_dir():
        parser.error(f"Expected a directory: {args.root}")
    if args.split and args.method != "baseline" and not (args.root / args.method / "last.ckpt").is_file():
        parser.error(f"Train {args.method} first or check --root")
    if not args.split and args.method.startswith("sft_") and not (args.root / "sft" / "last.ckpt").is_file():
        parser.error("Train sft first or check --root")
    if not args.cpu and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("Use one BF16 CUDA GPU or pass --cpu for evaluation")
    if args.split:
        evaluate(args.method, args.root, args.split, "cpu" if args.cpu else "cuda")
    else:
        exp = build_experiment(args.method, args.root)
        if args.sft_epochs is not None:
            exp.train_cfg.epochs = args.sft_epochs
        train(exp)


if __name__ == "__main__":
    main()
