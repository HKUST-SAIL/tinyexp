"""Check GRPO clipping and completion-only gradients without model dependencies."""

import torch

from tinyexp.examples.language_models.minimind.minimind_grpo_exp import grpo_loss


def test_grpo_clips_ratios_and_averages_over_unmasked_tokens_per_completion() -> None:
    logps = torch.tensor([[1.4, 1.0, 1.0], [0.6, 1.0, 1.0]]).log().requires_grad_()
    old_logps = torch.zeros_like(logps)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    advantages = torch.tensor([1.0, -1.0])
    loss = grpo_loss(logps, old_logps, logps.detach(), advantages, mask, 0.1, 0.2)
    torch.testing.assert_close(loss, torch.tensor(-1 / 12))
    (gradient,) = torch.autograd.grad(loss, logps)
    torch.testing.assert_close(gradient, torch.tensor([[0.0, -0.25, 0.0], [0.0, 1 / 6, 1 / 6]]))
