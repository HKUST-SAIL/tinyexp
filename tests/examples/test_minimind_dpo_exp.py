"""Check the DPO preference margin and response-only gradients on CPU."""

import math

import torch

from tinyexp.examples.language_models.minimind.minimind_dpo_exp import dpo_loss


def test_dpo_loss_uses_reference_margin_and_masks_prompt_gradients() -> None:
    reference = torch.tensor([[-8.0, -1.0], [-4.0, -2.0]])
    policy = torch.tensor([[-2.0, -0.5], [-8.0, -2.5]], requires_grad=True)
    mask = torch.tensor([[0, 1], [0, 1]])
    beta = 0.15

    torch.testing.assert_close(dpo_loss(reference, reference, mask, beta), torch.tensor(math.log(2)))
    loss = dpo_loss(reference, policy, mask, beta)
    torch.testing.assert_close(loss, torch.tensor(math.log1p(math.exp(-beta))))
    (gradient,) = torch.autograd.grad(loss, policy)
    expected = beta / (1 + math.exp(beta))
    torch.testing.assert_close(gradient, torch.tensor([[0.0, -expected], [0.0, expected]]))
