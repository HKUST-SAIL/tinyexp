"""Single-GPU DPO for MiniMind-3 Dense with a frozen SFT reference.

Modes : train | help
Run   :
    python -m tinyexp.examples.language_models.minimind.minimind_dpo_exp mode=help
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync --with transformers==4.57.6 --with datasets==3.6.0 python -m tinyexp.examples.language_models.minimind.minimind_dpo_exp launcher=mp output_root=/tmp/tinyexp-dpo-smoke
Env   : Leave dataloader_cfg.data_path unset to smoke-test on assets/minimind/dpo_smoke.jsonl (4 pairs, 1 epoch).
        The tokenizer is bundled. The default full_sft_768.pth uses the Hugging Face cache. Once cached, set
        HF_HUB_OFFLINE=1. Use model_cfg.pretrain_path for local SFT weights and dataloader_cfg.data_path for DPO JSONL.
        For upstream batch and sequence limits, set dataloader_cfg.train_batch_size_per_device=4 and
        dataloader_cfg.max_seq_len=1024.
Needs : tinyexp[pytorch], transformers==4.57.6, datasets==3.6.0 and one BF16 CUDA GPU
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt}

Adapted from MiniMind's Apache-2.0 train_dpo.py at 96de892 (Dense, one optimizer update per batch).
"""

# SPDX-License-Identifier: Apache-2.0

import math
import random
from copy import deepcopy
from dataclasses import dataclass, field
from importlib.resources import files
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from tinyexp import TinyExp, store_and_run_exp
from tinyexp.examples.language_models.minimind.minimind_grpo_exp import Exp as GRPOExp
from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp as SFTExp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.exp_mixins import CheckpointCfgMixin, LoggerCfgMixin
from tinyexp.tiny_engine.accelerator import DDPAccelerator

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def _token_log_probs(model: torch.nn.Module, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(model(tokens).logits, dim=-1).gather(2, targets.unsqueeze(2)).squeeze(-1)


def dpo_loss(
    ref_log_probs: torch.Tensor, policy_log_probs: torch.Tensor, mask: torch.Tensor, beta: float
) -> torch.Tensor:
    # The first half of each batch is chosen and the second half is rejected.
    chosen_ref, rejected_ref = (ref_log_probs * mask).sum(dim=1).chunk(2)
    chosen_policy, rejected_policy = (policy_log_probs * mask).sum(dim=1).chunk(2)
    log_ratio = (chosen_policy - rejected_policy) - (chosen_ref - rejected_ref)
    return -F.logsigmoid(beta * log_ratio).mean()


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    accelerator_cfg: SFTExp.AcceleratorCfg = field(default_factory=SFTExp.AcceleratorCfg)
    model_cfg: GRPOExp.ModelCfg = field(default_factory=GRPOExp.ModelCfg)

    @dataclass
    class DataloaderCfg(SFTExp.DataloaderCfg):
        train_batch_size_per_device: int = 2
        max_seq_len: int = 128

        def build_train_dataset(self, tokenizer: "PreTrainedTokenizerBase") -> Dataset:
            from tinyexp.examples.language_models.minimind.dataset import DPODataset

            data_path = self.data_path or str(files("tinyexp.examples") / "assets" / "minimind" / "dpo_smoke.jsonl")
            return DPODataset(data_path, tokenizer, self.max_seq_len)

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class OptimizerCfg(SFTExp.OptimizerCfg):
        lr: float = 4e-8

    optimizer_cfg: OptimizerCfg = field(default_factory=OptimizerCfg)

    @dataclass
    class TrainCfg:
        epochs: int = 1
        seed: int = 42
        beta: float = 0.15

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        if self.mode != "train":
            raise UnknownExperimentModeError(self.mode, allowed=("train", "help"))
        if self.train_cfg.epochs < 1 or self.dataloader_cfg.max_seq_len < 2:
            raise ValueError("DPO requires at least one epoch and two tokens per sequence")  # noqa: TRY003
        if self.resume_from:
            raise ValueError("DPO starts from model_cfg.pretrain_path")  # noqa: TRY003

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
        model = self.model_cfg.build_model().to(accelerator.device)
        reference = deepcopy(model).eval().requires_grad_(False)
        optimizer = accelerator.prepare_optimizer(self.optimizer_cfg.build_optimizer(model))
        steps_per_epoch = math.ceil(len(dataset) / self.dataloader_cfg.train_batch_size_per_device)
        total_steps = self.train_cfg.epochs * steps_per_epoch
        step = 0
        for epoch in range(self.train_cfg.epochs):
            random.seed(self.train_cfg.seed + epoch)
            torch.manual_seed(self.train_cfg.seed + epoch)
            for pair_tokens, pair_mask in self.dataloader_cfg.build_train_dataloader(dataset):
                step += 1
                tokens = pair_tokens.transpose(0, 1).flatten(0, 1).to(accelerator.device)
                x, y = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
                mask = pair_mask.transpose(0, 1).flatten(0, 1)[:, 1:].contiguous().to(accelerator.device)
                lr = self.optimizer_cfg.lr_at_step(step, total_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with accelerator.autocast():
                    with torch.no_grad():
                        ref_log_probs = _token_log_probs(reference, x, y)
                    policy_log_probs = _token_log_probs(model, x, y)
                    loss = dpo_loss(ref_log_probs, policy_log_probs, mask, self.train_cfg.beta)
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                accelerator.optimizer_step(optimizer)
                logger.info(f"step={step} loss={loss.item():.4f} lr={lr:.8f}")
        self.checkpoint_cfg.save_checkpoint(
            run_dir=run_dir,
            name=self.checkpoint_cfg.last_ckpt_name,
            model=model,
            optimizer=optimizer,
            epoch=self.train_cfg.epochs - 1,
            global_step=step,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
        )


if __name__ == "__main__":
    store_and_run_exp(Exp)
