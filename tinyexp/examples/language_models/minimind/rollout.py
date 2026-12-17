"""Synchronous PyTorch sampling shared by the MiniMind online RL examples.

Adapted from MiniMind's Apache-2.0 trainer/rollout_engine.py at 96de892.
"""

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from tinyexp.tiny_engine.accelerator import AcceleratorProtocol

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass
class RolloutResult:
    """Action mask and old log probabilities align with the same suffix of tokens."""

    tokens: torch.Tensor
    attention_mask: torch.Tensor
    action_mask: torch.Tensor
    old_logps: torch.Tensor
    completions: list[str]

    @property
    def completion_ids(self) -> torch.Tensor:
        return self.tokens[:, -self.action_mask.size(1) :]


@dataclass
class RolloutEngine:
    model: torch.nn.Module
    tokenizer: "PreTrainedTokenizerBase"
    accelerator: AcceleratorProtocol
    do_sample: bool = True

    @torch.no_grad()
    def rollout(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, max_new_tokens: int, num_generations: int = 1
    ) -> RolloutResult:
        if num_generations > 1:
            input_ids = input_ids.repeat_interleave(num_generations, dim=0)
            attention_mask = attention_mask.repeat_interleave(num_generations, dim=0)
        with self.accelerator.autocast():
            tokens = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=self.do_sample,
                temperature=0.8,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            ).clone()
            ids = tokens[:, input_ids.size(1) :]
            full_mask = torch.cat([attention_mask, torch.ones_like(ids)], dim=1)
            # As in MiniMind, score the sampled tokens under the unfiltered policy.
            logits = self.model(tokens, attention_mask=full_mask, logits_to_keep=ids.size(1) + 1).logits
            old_logps = torch.stack(
                [
                    row.log_softmax(-1).gather(1, targets.unsqueeze(1)).squeeze(1)
                    for row, targets in zip(logits[:, :-1], ids)
                ]
            )
        # Finished rows repeat EOS until the last row finishes. Score the first EOS only.
        eos = ids.eq(self.tokenizer.eos_token_id)
        action_mask = eos.cumsum(1) - eos.long() == 0
        completions = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
        return RolloutResult(tokens, full_mask, action_mask, old_logps, completions)
