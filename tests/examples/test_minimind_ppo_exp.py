"""Check MiniMind PPO targets, masking and optimizer updates on CPU."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tinyexp.examples.language_models.minimind import minimind_ppo_exp as ppo
from tinyexp.tiny_engine.accelerator import CPUAccelerator


def test_gae_places_reward_on_last_valid_token() -> None:
    rewards = torch.tensor([1.0, 2.0])
    values = torch.tensor([[0.5, 0.25, 999.0], [0.0, 0.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    advantages, returns = ppo.compute_gae(rewards, values, mask, gamma=0.5, lam=0.5)

    torch.testing.assert_close(returns, torch.tensor([[0.3125, 1.0, 0.0], [0.125, 0.5, 2.0]]))
    raw_advantages = torch.tensor([-0.1875, 0.75, 0.125, 0.5, 2.0])
    expected = (raw_advantages - raw_advantages.mean()) / raw_advantages.std(unbiased=False)
    torch.testing.assert_close(advantages[mask], expected)
    assert advantages[0, 2].item() == 0
    assert not returns.requires_grad


def test_ppo_clips_policy_and_value_and_masks_padding() -> None:
    log_ratio = torch.tensor([[1.4, 0.6, 1.0]]).log().requires_grad_()
    log_ratio_ref = torch.tensor([[1.5, 1.0, 1.0]]).log().requires_grad_()
    values = torch.tensor([[1.0, -1.0, 100.0]], requires_grad=True)
    policy, value, kl_ref, clipfrac = ppo.ppo_losses(
        log_ratio,
        log_ratio_ref,
        values,
        torch.zeros_like(values),
        torch.tensor([[1.0, -1.0, 100.0]]),
        torch.tensor([[1.0, -1.0, 0.0]]),
        torch.tensor([[True, True, False]]),
        clip_epsilon=0.2,
        cliprange_value=0.2,
        kl_coef=0.02,
    )

    expected_kl = (0.5 - torch.tensor(1.5).log()) / 2
    torch.testing.assert_close(kl_ref, expected_kl)
    torch.testing.assert_close(policy, -0.2 + 0.02 * expected_kl)
    torch.testing.assert_close(value, torch.tensor(0.32))
    assert clipfrac.item() == 1.0
    (policy + value).backward()
    torch.testing.assert_close(log_ratio.grad, torch.zeros_like(log_ratio))
    assert log_ratio_ref.grad[0, 2].item() == values.grad[0, 2].item() == 0


class _Backbone(nn.Embedding):
    def forward(self, tokens: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor]:
        return (super().forward(tokens),)


class _Actor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.model = _Backbone(7, self.config.hidden_size)
        self.model.norm = nn.Identity()
        self.lm_head = nn.Linear(self.config.hidden_size, 7)
        self.model.weight = self.lm_head.weight

    def forward(self, tokens: torch.Tensor, attention_mask: torch.Tensor, logits_to_keep: int = 0) -> SimpleNamespace:
        hidden = self.model(tokens, attention_mask)[0]
        return SimpleNamespace(logits=self.lm_head(hidden[:, -logits_to_keep:]))

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        completions = torch.tensor([[3, 2, 2], [5, 6, 2]])[: len(input_ids)]
        return torch.cat([input_ids, completions], dim=1)


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, prompts: list[str], **kwargs) -> SimpleNamespace:
        tokens = torch.tensor([[0, 1], [1, 4]])[: len(prompts)]
        return SimpleNamespace(
            to=lambda device: SimpleNamespace(
                input_ids=tokens.to(device), attention_mask=tokens.ne(0).long().to(device)
            )
        )

    def batch_decode(self, tokens: torch.Tensor, **kwargs) -> list[str]:
        return ["answer"] * len(tokens)


def test_ppo_early_stop_updates_and_checkpoints_both_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exp = ppo.Exp(output_root=str(tmp_path), exp_name="ppo_cpu")
    exp.train_cfg.early_stop_kl = 1e-8
    exp.train_cfg.ppo_update_iters = 3
    exp.optimizer_cfg.lr = 0.01
    exp.optimizer_cfg.critic_lr = 0.02
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        actor = _Actor()
    monkeypatch.setattr(exp.accelerator_cfg, "build_accelerator", CPUAccelerator)
    monkeypatch.setattr(exp.model_cfg, "build_model", lambda: deepcopy(actor))
    monkeypatch.setattr(exp.model_cfg, "build_tokenizer", _Tokenizer)
    monkeypatch.setattr(exp.dataloader_cfg, "build_train_dataset", lambda tokenizer: ["a", "b"])
    monkeypatch.setattr(exp.reward_cfg, "build_reward", lambda device: lambda *_: torch.tensor([1.0, 2.0]))
    exp.run()

    checkpoint = torch.load(tmp_path / "ppo_cpu" / "last.ckpt", weights_only=True)
    extra = checkpoint["extra_state"]
    # One normal update and one zero-gradient update precede the skipped third pass.
    assert checkpoint["global_step"] == 2
    assert not torch.equal(checkpoint["model_state_dict"]["lm_head.weight"], actor.lm_head.weight)
    assert not torch.equal(extra["critic_state_dict"]["backbone.weight"], actor.model.weight)
    assert checkpoint["scheduler_state_dict"]["last_epoch"] == extra["critic_scheduler_state_dict"]["last_epoch"] == 2
    for optimizer in (checkpoint["optimizer_state_dict"], extra["critic_optimizer_state_dict"]):
        assert {state["step"].item() for state in optimizer["state"].values()} == {2}
