"""Single-GPU Agentic RL for MiniMind-3 Dense with a local multiplication tool and GRPO.

Modes : train | help
Run   :
    python -m tinyexp.examples.language_models.minimind.minimind_agent_exp mode=help
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync --with transformers==4.57.6 python -m tinyexp.examples.language_models.minimind.minimind_agent_exp launcher=mp output_root=/tmp/tinyexp-agent-smoke
Env   : Leave dataloader_cfg.data_path unset to use assets/minimind/agent_smoke.jsonl (4 tasks, 1 epoch).
        The tokenizer is bundled. The default full_sft_768.pth uses the Hugging Face cache. Once cached, set
        HF_HUB_OFFLINE=1. For local inputs, set model_cfg.pretrain_path or dataloader_cfg.data_path
        (one JSONL record per task with messages and the expected integer gt). Rewards are computed locally.
Needs : tinyexp[pytorch], transformers==4.57.6 and one BF16 CUDA GPU
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt}

Adapted from MiniMind's Apache-2.0 train_agent.py at 96de892. Each turn allows one tool call or a final answer.
"""

# SPDX-License-Identifier: Apache-2.0

import json
import re
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import torch
from loguru import logger
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from tinyexp import store_and_run_exp
from tinyexp.examples.language_models.minimind.minimind_grpo_exp import Exp as GRPOExp
from tinyexp.examples.language_models.minimind.rollout import RolloutEngine, RolloutResult

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

MULTIPLY = {
    "type": "function",
    "function": {
        "name": "multiply",
        "description": "Multiply two integers.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}


def parse_call(text: str) -> Optional[tuple[str, int, int]]:
    match = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", text.strip(), re.DOTALL)
    if match:
        try:
            call = json.loads(match[1])
            args = call["arguments"]
            a, b = args["a"], args["b"]
            if call["name"] in ("multiply", "add") and len(args) == 2 and type(a) is int and type(b) is int:
                return call["name"], a, b
        except (ValueError, TypeError, KeyError):
            pass
    return None


def execute_tool(text: str, tools=(MULTIPLY,)) -> str:
    call = parse_call(text)
    names = [tool["function"]["name"] for tool in tools]
    if call is None or call[0] not in names:
        return f"Invalid call. Use {' or '.join(names)} with integer arguments a and b."
    name, a, b = call
    return str(a * b if name == "multiply" else a + b)


def prompt_ids(tokenizer, messages: list[dict], tools=(MULTIPLY,)) -> list[int]:
    return tokenizer.apply_chat_template(
        messages, tools=list(tools), add_generation_prompt=True, tokenize=True, return_dict=False
    )


def feedback_ids(tokenizer, observation: str) -> list[int]:
    # MiniMind separates the preceding assistant EOS and the tool block with a newline.
    suffix = tokenizer.apply_chat_template(
        [{"role": "tool", "content": observation}], tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode("\n" + suffix, add_special_tokens=False)


@dataclass
class Trajectory:
    tokens: list[int]
    action_mask: list[bool]
    old_logps: list[float]
    observations: list[str] = field(default_factory=list)
    answer: str = ""
    unfinished: bool = True
    turns: list[str] = field(default_factory=list)
    generated_tokens: int = 0


@dataclass(repr=False)
class Exp(GRPOExp):
    @dataclass
    class DataloaderCfg:
        data_path: str = ""
        train_batch_size_per_device: int = 2
        max_seq_len: int = 1024

        def build_train_dataset(self, tokenizer: "PreTrainedTokenizerBase") -> list[dict]:
            path = (
                Path(self.data_path)
                if self.data_path
                else files("tinyexp.examples") / "assets" / "minimind" / "agent_smoke.jsonl"
            )
            tasks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not tasks:
                raise ValueError("Agent training needs at least one task")  # noqa: TRY003
            for task in tasks:
                task["prompt_ids"] = prompt_ids(tokenizer, task["messages"])
                if len(task["prompt_ids"]) >= self.max_seq_len:
                    raise ValueError("Increase dataloader_cfg.max_seq_len to leave room for an action")  # noqa: TRY003
            return tasks

        def build_train_dataloader(self, dataset: list[dict]) -> DataLoader:
            return DataLoader(dataset, batch_size=self.train_batch_size_per_device, shuffle=True, collate_fn=list)

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class RolloutCfg(GRPOExp.RolloutCfg):
        tools = (MULTIPLY,)
        num_generations: int = 4
        max_turns: int = 3

        def rollout_single(self, engine: RolloutEngine, prompt_ids: list[int], max_seq_len: int) -> Trajectory:
            tokenizer = engine.tokenizer
            trace = Trajectory(prompt_ids.copy(), [False] * len(prompt_ids), [0.0] * len(prompt_ids))
            for turn in range(self.max_turns):
                inputs = torch.tensor([trace.tokens], device=engine.accelerator.device)
                result = engine.rollout(
                    inputs,
                    torch.ones_like(inputs),
                    max_new_tokens=min(self.max_gen_len, max_seq_len - len(trace.tokens)),
                )
                # A single sequence ends at its first EOS. Keep the exact sampled prefix across turns.
                ids = result.completion_ids[0].tolist()
                trace.turns.append(result.completions[0])
                trace.generated_tokens += len(ids)
                trace.tokens.extend(ids)
                # MiniMind keeps turn boundaries in the context but excludes EOS from the agent loss.
                trace.action_mask.extend(token != tokenizer.eos_token_id for token in ids)
                trace.old_logps.extend(result.old_logps[0].tolist())
                if ids[-1] != tokenizer.eos_token_id:
                    break
                text = result.completions[0].strip()
                if "<tool_call>" not in text:
                    trace.answer = text
                    trace.unfinished = False
                    break
                if turn + 1 == self.max_turns:
                    break
                observation = execute_tool(text, self.tools)
                delta = feedback_ids(tokenizer, observation)
                if len(trace.tokens) + len(delta) >= max_seq_len:
                    break
                trace.observations.append(observation)
                trace.tokens.extend(delta)
                trace.action_mask.extend([False] * len(delta))
                trace.old_logps.extend([0.0] * len(delta))
            return trace

    rollout_cfg: RolloutCfg = field(default_factory=RolloutCfg)

    @dataclass
    class RewardCfg:
        answer_reward: float = 2.0
        tool_reward: float = 1.0

        def build_reward(self, device: torch.device) -> Callable[[Trajectory, str], float]:
            def score(trace: Trajectory, gt: str) -> float:
                # Preserve credit for a useful call even when the model keeps calling tools until timeout.
                final = -1.0 if trace.unfinished else self.answer_reward * (trace.answer == gt)
                return final + self.tool_reward * (gt in trace.observations)

            return score

    reward_cfg: RewardCfg = field(default_factory=RewardCfg)

    def run(self) -> None:
        if (
            self.mode == "train"
            and min(self.rollout_cfg.max_turns, self.dataloader_cfg.train_batch_size_per_device) < 1
        ):
            raise ValueError("Agent turn count and batch size must be positive")  # noqa: TRY003
        super().run()

    def _sample(
        self, engine: RolloutEngine, prompts: list[dict], reward: Callable
    ) -> tuple[RolloutResult, torch.Tensor]:
        traces, scores = [], []
        tool_hits = answer_hits = 0
        for task in prompts:
            target = str(task["gt"])
            for _ in range(self.rollout_cfg.num_generations):
                trace = self.rollout_cfg.rollout_single(engine, task["prompt_ids"], self.dataloader_cfg.max_seq_len)
                traces.append(trace)
                scores.append(reward(trace, target))
                tool_hits += target in trace.observations
                answer_hits += trace.answer == target

        logger.info(
            f"trajectories={len(traces)} tool_observations={sum(len(t.observations) for t in traces)} "
            f"tool_hits={tool_hits} answer_hits={answer_hits} unfinished={sum(t.unfinished for t in traces)}"
        )
        device = engine.accelerator.device
        tokens = pad_sequence(
            [torch.tensor(t.tokens) for t in traces], batch_first=True, padding_value=engine.tokenizer.pad_token_id
        ).to(device)
        lengths = torch.tensor([len(t.tokens) for t in traces], device=device)
        attention = torch.arange(tokens.size(1), device=device) < lengths[:, None]
        # Each logit predicts the next token. Only model actions contribute to the GRPO objective.
        mask = pad_sequence([torch.tensor(t.action_mask[1:]) for t in traces], batch_first=True).to(device)
        old_logps = pad_sequence([torch.tensor(t.old_logps[1:]) for t in traces], batch_first=True).to(device)
        result = RolloutResult(tokens, attention.long(), mask, old_logps, [t.answer for t in traces])
        return result, torch.tensor(scores, device=device)


if __name__ == "__main__":
    store_and_run_exp(Exp)
