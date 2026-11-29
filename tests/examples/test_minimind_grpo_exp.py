"""Check GRPO clipping and completion-only gradients without model dependencies."""

import torch

from tinyexp.examples.minimind.minimind_grpo_exp import grpo_loss


def test_grpo_clips_high_ratios_for_positive_and_low_ratios_for_negative_advantages() -> None:
    logps = torch.tensor([[1.4], [0.6]]).log()
    loss = grpo_loss(logps, torch.zeros_like(logps), logps, torch.tensor([1.0, -1.0]), torch.ones_like(logps), 0.1, 0.2)
    torch.testing.assert_close(loss, torch.tensor(-0.2))


def test_grpo_masks_tokens_and_weights_completions_equally() -> None:
    logps = torch.zeros(2, 2, requires_grad=True)
    old_logps = logps.detach().clone()
    mask = torch.tensor([[1, 0], [1, 1]])
    advantages = torch.tensor([1.0, -1.0])
    loss = grpo_loss(logps, old_logps, old_logps, advantages, mask, 0.1, 0.2)
    loss.backward()
    torch.testing.assert_close(logps.grad, torch.tensor([[-0.5, 0.0], [0.25, 0.25]]))
