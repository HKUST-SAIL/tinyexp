"""Single-GPU PPO for MiniMind-3 Dense with PyTorch rollouts and InternLM2 rewards.

Modes : train | help
Run   :
    python -m tinyexp.examples.language_models.minimind.minimind_ppo_exp mode=help
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync --with transformers==4.57.6 --with datasets==3.6.0 --with sentencepiece==0.2.1 --with einops python -m tinyexp.examples.language_models.minimind.minimind_ppo_exp launcher=mp output_root=/tmp/tinyexp-ppo-smoke
Env   : Leave dataloader_cfg.data_path unset to smoke-test on assets/minimind/rlaif_smoke.jsonl (4 prompts, 1 epoch).
        The bundled tokenizer needs no download. MiniMind SFT and InternLM2 weights are cached by Hugging Face
        (about 3.5 GB). Once cached, set HF_HUB_OFFLINE=1. For local inputs, set model_cfg.pretrain_path,
        reward_cfg.model_path (trusted model), or dataloader_cfg.data_path (RLAIF JSONL).
Needs : tinyexp[pytorch], transformers==4.57.6, datasets==3.6.0, sentencepiece==0.2.1, einops and one BF16 CUDA GPU
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt}. The checkpoint stores both models, optimizers and schedulers.

Adapted from MiniMind's Apache-2.0 train_ppo.py at 96de892 (Dense, PyTorch rollout, no gradient accumulation).
The default generation limit is shortened for the bundled smoke run. Set rollout_cfg.max_gen_len=1024
for the upstream generation limit.
"""

# SPDX-License-Identifier: Apache-2.0

import math
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR

from tinyexp import TinyExp, store_and_run_exp
from tinyexp.examples.language_models.minimind.minimind_grpo_exp import Exp as GRPOExp
from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp as SFTExp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.exp_mixins import CheckpointCfgMixin, LoggerCfgMixin
from tinyexp.tiny_engine.accelerator import DDPAccelerator

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class Critic(nn.Module):
    def __init__(self, actor: nn.Module):
        super().__init__()
        self.backbone = actor.model
        self.lm_head = actor.lm_head
        self.value_head = nn.Linear(actor.config.hidden_size, 1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(tokens, attention_mask=mask)[0]
        # The upstream value head applies the backbone's final norm a second time.
        return self.value_head(self.backbone.norm(hidden)).squeeze(-1)


def _completion_logps(
    model: nn.Module, tokens: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    logits = model(tokens, attention_mask=mask).logits[:, :-1]
    return F.log_softmax(logits, dim=-1).gather(2, tokens[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, positions)


@torch.no_grad()
def compute_gae(
    rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, gamma: float, lam: float
) -> tuple[torch.Tensor, torch.Tensor]:
    # The first EOS or the generation limit ends an episode and receives the sequence reward.
    token_rewards = torch.zeros_like(values).scatter_(1, mask.sum(1, keepdim=True) - 1, rewards.unsqueeze(1))
    values = values * mask
    advantages_reversed = []
    last_advantage = torch.zeros_like(rewards)
    for t in reversed(range(values.size(1))):
        next_value = values[:, t + 1] if t + 1 < values.size(1) else 0.0
        delta = token_rewards[:, t] + gamma * next_value - values[:, t]
        last_advantage = delta + gamma * lam * last_advantage
        advantages_reversed.append(last_advantage)
    advantages = torch.stack(advantages_reversed[::-1], dim=1)
    returns = advantages + values
    count = mask.sum().clamp(min=1)
    centered = advantages - (advantages * mask).sum() / count
    variance = (centered.square() * mask).sum() / count
    return centered * torch.rsqrt(variance + 1e-8) * mask, returns


def ppo_losses(
    log_ratio: torch.Tensor,
    log_ratio_ref: torch.Tensor,
    values: torch.Tensor,
    old_values: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_epsilon: float,
    cliprange_value: float,
    kl_coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    count = mask.sum().clamp(min=1)
    ratio = log_ratio.exp()
    surrogate_loss = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon))
    kl_ref = ((log_ratio_ref.exp() - log_ratio_ref - 1) * mask).sum() / count
    policy_loss = (surrogate_loss * mask).sum() / count + kl_coef * kl_ref
    clipped_values = values.clamp(old_values - cliprange_value, old_values + cliprange_value)
    value_error = torch.maximum((values - returns).square(), (clipped_values - returns).square())
    value_loss = 0.5 * (value_error * mask).sum() / count
    clipfrac = (((ratio - 1).abs() > clip_epsilon).float() * mask).sum() / count
    return policy_loss, value_loss, kl_ref, clipfrac


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    accelerator_cfg: SFTExp.AcceleratorCfg = field(default_factory=SFTExp.AcceleratorCfg)
    model_cfg: GRPOExp.ModelCfg = field(default_factory=GRPOExp.ModelCfg)
    dataloader_cfg: GRPOExp.DataloaderCfg = field(default_factory=GRPOExp.DataloaderCfg)
    reward_cfg: GRPOExp.RewardCfg = field(default_factory=GRPOExp.RewardCfg)

    @dataclass
    class RolloutCfg:
        max_gen_len: int = 128

    rollout_cfg: RolloutCfg = field(default_factory=RolloutCfg)

    @dataclass
    class OptimizerCfg:
        lr: float = 3e-7
        critic_lr: float = 5e-7

        def build_optimizer(self, model: nn.Module, *, critic: bool = False) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.critic_lr if critic else self.lr)

        def build_scheduler(self, optimizer: torch.optim.Optimizer, steps: int) -> CosineAnnealingLR:
            return CosineAnnealingLR(optimizer, T_max=steps, eta_min=optimizer.defaults["lr"] / 10)

    optimizer_cfg: OptimizerCfg = field(default_factory=OptimizerCfg)

    @dataclass
    class TrainCfg:
        epochs: int = 1
        seed: int = 42
        clip_epsilon: float = 0.2
        cliprange_value: float = 0.2
        vf_coef: float = 0.5
        kl_coef: float = 0.02
        gamma: float = 1.0
        lam: float = 0.95
        ppo_update_iters: int = 2
        mini_batch_size: int = 2
        early_stop_kl: float = 0.25

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        if self.mode != "train":
            raise UnknownExperimentModeError(self.mode, allowed=("train", "help"))
        if (
            min(
                self.train_cfg.epochs,
                self.train_cfg.ppo_update_iters,
                self.train_cfg.mini_batch_size,
                self.rollout_cfg.max_gen_len,
                self.dataloader_cfg.max_seq_len,
                self.dataloader_cfg.train_batch_size_per_device,
            )
            < 1
        ):
            raise ValueError("Epochs, update counts, batch sizes and token limits must be positive")  # noqa: TRY003
        if self.resume_from:
            raise ValueError("PPO starts from model_cfg.pretrain_path")  # noqa: TRY003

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
        cfg = self.train_cfg
        torch.manual_seed(cfg.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        tokenizer = self.model_cfg.build_tokenizer()
        dataset = self.dataloader_cfg.build_train_dataset(tokenizer)
        if len(dataset) == 0:
            raise ValueError("PPO needs at least one training prompt")  # noqa: TRY003
        # Construct three causal LMs before the value head to match the upstream initialization RNG.
        actor = self.model_cfg.build_model().to(accelerator.device).train()
        reference = self.model_cfg.build_model().to(accelerator.device).eval().requires_grad_(False)
        critic = Critic(self.model_cfg.build_model()).to(accelerator.device).train()
        reward = self.reward_cfg.build_reward(accelerator.device)
        actor_optimizer = self.optimizer_cfg.build_optimizer(actor)
        critic_optimizer = self.optimizer_cfg.build_optimizer(critic, critic=True)
        batch_size = self.dataloader_cfg.train_batch_size_per_device
        steps = cfg.epochs * math.ceil(len(dataset) / batch_size) * cfg.ppo_update_iters
        steps *= math.ceil(batch_size / cfg.mini_batch_size)
        actor_scheduler = self.optimizer_cfg.build_scheduler(actor_optimizer, steps)
        critic_scheduler = self.optimizer_cfg.build_scheduler(critic_optimizer, steps)
        rollout_step = 0
        for epoch in range(cfg.epochs):
            random.seed(cfg.seed + epoch)
            torch.manual_seed(cfg.seed + epoch)
            for prompts in self.dataloader_cfg.build_train_dataloader(dataset):
                reward_mean, response_len, metrics = self._step(
                    actor,
                    critic,
                    reference,
                    reward,
                    tokenizer,
                    prompts,
                    accelerator,
                    actor_optimizer,
                    critic_optimizer,
                    actor_scheduler,
                    critic_scheduler,
                )
                rollout_step += 1
                policy_loss, value_loss, kl_ref, clipfrac, approx_kl = metrics
                actor_lr = actor_scheduler.get_last_lr()[0]
                critic_lr = critic_scheduler.get_last_lr()[0]
                logger.info(
                    f"rollout={rollout_step} step={actor_scheduler.last_epoch} reward={reward_mean:.4f} "
                    f"policy_loss={policy_loss:.4f} value_loss={value_loss:.4f} kl_ref={kl_ref:.4f} "
                    f"approx_kl={approx_kl:.4f} clipfrac={clipfrac:.4f} response_len={response_len:.2f} "
                    f"actor_lr={actor_lr:.8f} critic_lr={critic_lr:.8f}"
                )
        self.checkpoint_cfg.save_checkpoint(
            run_dir=run_dir,
            name=self.checkpoint_cfg.last_ckpt_name,
            model=actor,
            optimizer=actor_optimizer,
            scheduler=actor_scheduler,
            epoch=cfg.epochs - 1,
            global_step=actor_scheduler.last_epoch,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
            extra_state={
                "critic_state_dict": critic.state_dict(),
                "critic_optimizer_state_dict": critic_optimizer.state_dict(),
                "critic_scheduler_state_dict": critic_scheduler.state_dict(),
            },
        )

    def _step(
        self,
        actor: nn.Module,
        critic: Critic,
        reference: nn.Module,
        reward: Callable[[list[str], list[str], int], torch.Tensor],
        tokenizer: "PreTrainedTokenizerBase",
        prompts: list[str],
        accelerator: DDPAccelerator,
        actor_optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer,
        actor_scheduler: CosineAnnealingLR,
        critic_scheduler: CosineAnnealingLR,
    ) -> tuple[float, float, list[float]]:
        cfg = self.train_cfg
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            truncation=True,
            max_length=self.dataloader_cfg.max_seq_len,
            return_token_type_ids=False,
        ).to(accelerator.device)
        with torch.no_grad(), accelerator.autocast():
            tokens = actor.generate(
                input_ids=encoded.input_ids,
                attention_mask=encoded.attention_mask,
                max_new_tokens=self.rollout_cfg.max_gen_len,
                temperature=0.8,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            ).clone()
        prompt_len = encoded.input_ids.size(1)
        completions = tokens[:, prompt_len:]
        completion_len = completions.size(1)
        positions = (prompt_len - 1 + torch.arange(completion_len, device=tokens.device)).expand_as(completions)
        rollout_mask = torch.cat([encoded.attention_mask, torch.ones_like(completions)], dim=1)
        full_mask = (tokens != tokenizer.pad_token_id).long()
        full_mask[:, prompt_len:] = 1
        eos = completions.eq(tokenizer.eos_token_id)
        # The upstream rollout attends to all completion positions but only scores through the first EOS.
        completion_mask = (eos.cumsum(1) - eos.long() == 0).float()
        with torch.no_grad():
            with accelerator.autocast():
                logits = actor(tokens, attention_mask=rollout_mask, logits_to_keep=completion_len + 1).logits
                old_logps = torch.stack(
                    [
                        row.log_softmax(-1).gather(1, ids.unsqueeze(1)).squeeze(1)
                        for row, ids in zip(logits[:, :-1], completions)
                    ]
                )
            rewards = reward(prompts, tokenizer.batch_decode(completions, skip_special_tokens=True), 1)
            old_values = critic(tokens, full_mask).gather(1, positions)
            ref_logps = _completion_logps(reference, tokens, full_mask, positions)
            advantages, returns = compute_gae(rewards, old_values, completion_mask.bool(), cfg.gamma, cfg.lam)
            old_values = old_values * completion_mask

        metrics = []
        stop_ppo = False
        for _ in range(cfg.ppo_update_iters):
            order = torch.randperm(len(prompts), device=tokens.device)
            for inds in order.split(cfg.mini_batch_size):
                mask = completion_mask[inds]
                values = critic(tokens[inds], full_mask[inds]).gather(1, positions[inds])
                with accelerator.autocast():
                    logps = _completion_logps(actor, tokens[inds], full_mask[inds], positions[inds])
                log_ratio = logps - old_logps[inds]
                approx_kl = ((0.5 * log_ratio.detach().square() * mask).sum() / mask.sum().clamp(min=1)).item()
                stop_ppo = stop_ppo or approx_kl > cfg.early_stop_kl
                policy_loss, value_loss, kl_ref, clipfrac = ppo_losses(
                    log_ratio,
                    ref_logps[inds] - logps,
                    values,
                    old_values[inds],
                    advantages[inds],
                    returns[inds],
                    mask,
                    clip_epsilon=cfg.clip_epsilon,
                    cliprange_value=cfg.cliprange_value,
                    kl_coef=cfg.kl_coef,
                )
                loss = policy_loss + cfg.vf_coef * value_loss
                # MiniMind completes this pass with zero gradients and skips subsequent passes.
                (loss * 0.0 if stop_ppo else loss).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), max_norm=1.0)
                nn.utils.clip_grad_norm_(critic.parameters(), max_norm=1.0)
                actor_optimizer.step()
                critic_optimizer.step()
                actor_scheduler.step()
                critic_scheduler.step()
                actor_optimizer.zero_grad()
                critic_optimizer.zero_grad()
                metrics.append((policy_loss.item(), value_loss.item(), kl_ref.item(), clipfrac.item(), approx_kl))
            if stop_ppo:
                break
        mean_metrics = [sum(metric) / len(metrics) for metric in zip(*metrics)]
        return rewards.mean().item(), completion_mask.sum(1).mean().item(), mean_metrics


if __name__ == "__main__":
    store_and_run_exp(Exp)
