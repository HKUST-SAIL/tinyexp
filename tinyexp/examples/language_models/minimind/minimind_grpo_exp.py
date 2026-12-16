"""Single-GPU GRPO for MiniMind-3 Dense with PyTorch rollouts and InternLM2 rewards.

Modes : train | help
Run   :
    python -m tinyexp.examples.language_models.minimind.minimind_grpo_exp mode=help
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync --with transformers==4.57.6 --with datasets==3.6.0 --with sentencepiece==0.2.1 --with einops python -m tinyexp.examples.language_models.minimind.minimind_grpo_exp launcher=mp output_root=/tmp/tinyexp-grpo-smoke
Env   : Leave dataloader_cfg.data_path unset to smoke-test on assets/minimind/rlaif_smoke.jsonl (4 prompts, 1 epoch).
        The tokenizer is bundled. MiniMind SFT and InternLM2 weights use the Hugging Face cache (about 3.5 GB).
        Once cached, set HF_HUB_OFFLINE=1. For local inputs, set model_cfg.pretrain_path,
        reward_cfg.model_path (trusted model), or dataloader_cfg.data_path (RLAIF JSONL).
Needs : tinyexp[pytorch], transformers==4.57.6, datasets==3.6.0, sentencepiece==0.2.1, einops and one BF16 CUDA GPU
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt}

Adapted from MiniMind's Apache-2.0 train_grpo.py and rollout_engine.py at 96de892.
This recipe selects the official GRPO branch with one optimizer update per batch.
"""

# SPDX-License-Identifier: Apache-2.0

import math
import random
import re
from copy import deepcopy
from dataclasses import dataclass, field
from importlib.resources import files
from typing import TYPE_CHECKING, Callable

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset

from tinyexp import TinyExp, store_and_run_exp
from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp as SFTExp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.exp_mixins import CheckpointCfgMixin, LoggerCfgMixin
from tinyexp.tiny_engine.accelerator import DDPAccelerator

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def grpo_loss(
    logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
    epsilon: float,
) -> torch.Tensor:
    log_ratio_ref = ref_logps - logps
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1
    ratio = torch.exp(logps - old_logps)
    advantages = advantages.unsqueeze(1)
    surrogate = torch.minimum(ratio * advantages, ratio.clamp(1 - epsilon, 1 + epsilon) * advantages)
    per_token_loss = -(surrogate - beta * kl)
    return ((per_token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).mean()


def _repetition_penalty(text: str) -> float:
    cjk = (
        "\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
        "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f"
    )
    tokens = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    grams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    return min(0.5, (len(grams) - len(set(grams))) / len(grams)) if grams else 0.0


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    accelerator_cfg: SFTExp.AcceleratorCfg = field(default_factory=SFTExp.AcceleratorCfg)

    @dataclass
    class ModelCfg(SFTExp.ModelCfg):
        def build_model(self) -> torch.nn.Module:
            return super().build_model(default_weight="full_sft_768.pth")

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class DataloaderCfg(SFTExp.DataloaderCfg):
        train_batch_size_per_device: int = 2
        thinking_ratio: float = 0.9

        def build_train_dataset(self, tokenizer: "PreTrainedTokenizerBase") -> Dataset:
            from tinyexp.examples.language_models.minimind.dataset import RLAIFDataset

            data_path = self.data_path or str(files("tinyexp.examples") / "assets" / "minimind" / "rlaif_smoke.jsonl")
            return RLAIFDataset(data_path, tokenizer, self.thinking_ratio)

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class RewardCfg:
        model_path: str = ""

        def build_reward(self, device: torch.device) -> Callable[[list[str], list[str], int], torch.Tensor]:
            from transformers import AutoModel, AutoTokenizer

            model_path = self.model_path
            if not model_path:
                from huggingface_hub import snapshot_download

                model_path = snapshot_download(
                    "internlm/internlm2-1_8b-reward",
                    revision="25f3593492ab4625ce00fce8c5e67802d6e702ca",
                    allow_patterns=["*.py", "*.json", "tokenizer.model", "*.safetensors"],
                )
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
            model = (
                AutoModel.from_pretrained(
                    model_path, dtype=torch.float16, trust_remote_code=True, local_files_only=True
                )
                .to(device)
                .eval()
                .requires_grad_(False)
            )

            @torch.no_grad()
            def score(prompts: list[str], completions: list[str], group_size: int) -> torch.Tensor:
                rewards = torch.zeros(len(completions), device=device)
                scores = []
                for i, response in enumerate(completions):
                    prompt = prompts[i // group_size]
                    turns = re.findall(r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>", prompt, re.DOTALL)
                    history = "\n".join(f"{role}: {content.strip()}" for role, content in turns[:-1])
                    query = turns[-1][1].strip() if turns else ""
                    context = f"{history}\n以上是对话历史。我的新问题是\uff1a\n{query}" if history else query
                    answer = response
                    rewards[i] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
                    if "</think>" in response:
                        thinking, answer = response.split("</think>", 1)
                        rewards[i] += 1.0 if 20 <= len(thinking.strip()) <= 300 else -0.5
                        rewards[i] += 0.25 if response.count("</think>") == 1 else -0.25
                        answer = answer.strip()
                    rewards[i] -= _repetition_penalty(answer)
                    messages = [{"role": "user", "content": context}, {"role": "assistant", "content": answer}]
                    scores.append(max(min(model.get_score(tokenizer, messages), 3.0), -3.0))
                return rewards + torch.tensor(scores, device=device)

            return score

    reward_cfg: RewardCfg = field(default_factory=RewardCfg)

    @dataclass
    class RolloutCfg:
        num_generations: int = 6
        max_gen_len: int = 128

        @torch.no_grad()
        def rollout(self, model, tokenizer, prompts: list[str], max_seq_len: int, accelerator: DDPAccelerator):
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                return_token_type_ids=False,
                add_special_tokens=False,
            ).to(accelerator.device)
            inputs = encoded.input_ids[:, -max_seq_len:].repeat_interleave(self.num_generations, dim=0)
            mask = encoded.attention_mask[:, -max_seq_len:].repeat_interleave(self.num_generations, dim=0)
            with accelerator.autocast():
                outputs = model.generate(
                    input_ids=inputs,
                    attention_mask=mask,
                    max_new_tokens=self.max_gen_len,
                    temperature=0.8,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                ).clone()
                prompt_len = inputs.size(1)
                completion_ids = outputs[:, prompt_len:]
                rollout_mask = torch.cat([mask, torch.ones_like(completion_ids)], dim=1)
                logits = model(outputs, attention_mask=rollout_mask, logits_to_keep=completion_ids.size(1) + 1).logits
                old_logps = torch.stack(
                    [
                        logits_row.log_softmax(dim=-1).gather(1, ids.unsqueeze(1)).squeeze(1)
                        for logits_row, ids in zip(logits[:, :-1], completion_ids)
                    ]
                )
            return outputs, completion_ids, old_logps

    rollout_cfg: RolloutCfg = field(default_factory=RolloutCfg)

    @dataclass
    class OptimizerCfg:
        lr: float = 3e-7

        def build_optimizer(self, model: torch.nn.Module) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

        def build_scheduler(self, optimizer: torch.optim.Optimizer, steps: int) -> CosineAnnealingLR:
            return CosineAnnealingLR(optimizer, T_max=steps, eta_min=self.lr / 10)

    optimizer_cfg: OptimizerCfg = field(default_factory=OptimizerCfg)

    @dataclass
    class TrainCfg:
        epochs: int = 1
        seed: int = 42
        beta: float = 0.1
        epsilon: float = 0.2

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        if self.mode != "train":
            raise UnknownExperimentModeError(self.mode, allowed=("train", "help"))
        if min(self.train_cfg.epochs, self.rollout_cfg.max_gen_len, self.dataloader_cfg.max_seq_len) < 1:
            raise ValueError("Epochs and token limits must be positive")  # noqa: TRY003
        if self.rollout_cfg.num_generations < 2:
            raise ValueError("GRPO needs at least two generations per prompt")  # noqa: TRY003
        if self.resume_from:
            raise ValueError("GRPO starts from model_cfg.pretrain_path")  # noqa: TRY003

        accelerator = self.accelerator_cfg.build_accelerator()
        try:
            if accelerator.world_size != 1:
                raise ValueError("This example requires one CUDA process")  # noqa: TRY003
            self._train(accelerator)
        finally:
            accelerator.destroy()

    def _train(self, accelerator: DDPAccelerator) -> None:
        run_dir = self.get_run_dir()
        logger = self.logger_cfg.build_logger(save_dir=run_dir)
        self.print_cfg(logger)
        torch.manual_seed(self.train_cfg.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        tokenizer = self.model_cfg.build_tokenizer()
        dataset = self.dataloader_cfg.build_train_dataset(tokenizer)
        model = self.model_cfg.build_model()
        reference = deepcopy(model).to(accelerator.device).eval().requires_grad_(False)
        model.to(accelerator.device)
        reward = self.reward_cfg.build_reward(accelerator.device)
        optimizer = accelerator.prepare_optimizer(self.optimizer_cfg.build_optimizer(model))
        batches = math.ceil(len(dataset) / self.dataloader_cfg.train_batch_size_per_device)
        scheduler = self.optimizer_cfg.build_scheduler(optimizer, batches * self.train_cfg.epochs)
        step = 0
        for epoch in range(self.train_cfg.epochs):
            random.seed(self.train_cfg.seed + epoch)
            torch.manual_seed(self.train_cfg.seed + epoch)
            for prompts in self.dataloader_cfg.build_train_dataloader(dataset):
                loss, mean_reward, kl_ref, adv_std, response_len = self._step(
                    model, reference, reward, tokenizer, prompts, accelerator
                )
                optimizer.zero_grad(set_to_none=True)
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                accelerator.optimizer_step(optimizer)
                scheduler.step()
                step += 1
                logger.info(
                    f"step={step} reward={mean_reward:.4f} kl_ref={kl_ref:.4f} adv_std={adv_std:.4f} "
                    f"loss={loss.item():.4f} response_len={response_len:.2f} lr={scheduler.get_last_lr()[0]:.8f}"
                )
        self.checkpoint_cfg.save_checkpoint(
            run_dir=run_dir,
            name=self.checkpoint_cfg.last_ckpt_name,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=self.train_cfg.epochs - 1,
            global_step=step,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
        )

    def _step(self, model, reference, reward, tokenizer, prompts: list[str], accelerator: DDPAccelerator):
        outputs, completion_ids, old_logps = self.rollout_cfg.rollout(
            model, tokenizer, prompts, self.dataloader_cfg.max_seq_len, accelerator
        )
        group_size = self.rollout_cfg.num_generations
        completion_start = outputs.size(1) - completion_ids.size(1)
        completions = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        rewards = reward(prompts, completions, group_size)
        grouped = rewards.view(-1, group_size)
        advantages = (grouped - grouped.mean(1, keepdim=True)) / (grouped.std(1, unbiased=False, keepdim=True) + 1e-4)
        advantages = advantages.flatten()

        full_mask = (outputs != tokenizer.pad_token_id).long()
        full_mask[:, completion_start:] = 1
        eos = completion_ids == tokenizer.eos_token_id
        completion_mask = (eos.cumsum(1) - eos.long() == 0).int()
        targets = outputs[:, 1:].unsqueeze(-1)
        with accelerator.autocast():
            logits = model(outputs, attention_mask=full_mask).logits
            logps = F.log_softmax(logits[:, :-1], dim=-1).gather(2, targets).squeeze(-1)[:, completion_start - 1 :]
        with torch.no_grad():
            ref_logits = reference(outputs, attention_mask=full_mask).logits
            ref_logps = (
                F.log_softmax(ref_logits[:, :-1], dim=-1).gather(2, targets).squeeze(-1)[:, completion_start - 1 :]
            )
            kl_ref = ((ref_logps - logps) * completion_mask).sum().item() / max(completion_mask.sum().item(), 1)
        loss = grpo_loss(
            logps, old_logps, ref_logps, advantages, completion_mask, self.train_cfg.beta, self.train_cfg.epsilon
        )
        return (
            loss,
            rewards.mean().item(),
            kl_ref,
            advantages.std().item(),
            completion_mask.sum(1).float().mean().item(),
        )


if __name__ == "__main__":
    store_and_run_exp(Exp)
