"""Single-GPU MiniMind-3 Dense (64M) SFT using the upstream dataset and training recipe.

Modes : train | help
Run   :
    python -m tinyexp.examples.language_models.minimind.minimind_sft_exp mode=help
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync --with transformers==4.57.6 --with datasets==3.6.0 python -m tinyexp.examples.language_models.minimind.minimind_sft_exp launcher=mp output_root=/tmp/tinyexp-sft-smoke
Env   : Leave dataloader_cfg.data_path unset to smoke-test on assets/minimind/sft_smoke.jsonl (4 chats, 5 epochs).
        The tokenizer is bundled. The default pretrain_768.pth uses the Hugging Face cache. Once cached, set
        HF_HUB_OFFLINE=1. For local inputs, set model_cfg.pretrain_path or dataloader_cfg.data_path (SFT JSONL).
        To resume, set resume_from to last.ckpt and reuse the original data and training settings.
Needs : tinyexp[pytorch], transformers==4.57.6, datasets==3.6.0 and one BF16 CUDA GPU
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt}. Saves every train_cfg.save_interval steps and at the end.
"""

import math
import random
from dataclasses import dataclass, field
from importlib.resources import files
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader, Dataset

from tinyexp import TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.exp_mixins import CheckpointCfgMixin, LoggerCfgMixin
from tinyexp.tiny_engine.accelerator import AcceleratorProtocol, DDPAccelerator

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass
class MiniMindModelCfg:
    def build_model(self) -> torch.nn.Module:
        from tinyexp.examples.language_models.minimind.model import MiniMindConfig, MiniMindForCausalLM

        return MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False))

    def build_tokenizer(self) -> "PreTrainedTokenizerBase":
        from transformers import AutoTokenizer

        assets = files("tinyexp.examples") / "assets" / "minimind"
        return AutoTokenizer.from_pretrained(str(assets), local_files_only=True)


def backward_batch(
    model: torch.nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]], accelerator: AcceleratorProtocol
) -> tuple[torch.Tensor, int]:
    # MiniMind shifts labels internally. Weight the microbatch means by actual targets, including in a short tail.
    counts = [int((labels[:, 1:] != -100).sum()) for _, labels in batches]
    total = sum(counts)
    if not total:
        raise ValueError("Batch has no supervised tokens. Check max_seq_len and data format.")  # noqa: TRY003
    loss = torch.zeros((), device=accelerator.device)
    for (tokens, labels), count in zip(batches, counts):
        if count:
            batch_loss = model(tokens.to(accelerator.device), labels=labels.to(accelerator.device)).loss
            weighted_loss = batch_loss * (count / total)
            accelerator.backward(weighted_loss)
            loss += weighted_loss.detach()
    return loss, total


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    @dataclass
    class AcceleratorCfg:
        mixed_precision: str = "bf16"

        def build_accelerator(self) -> DDPAccelerator:
            return DDPAccelerator(mixed_precision=self.mixed_precision)

    accelerator_cfg: AcceleratorCfg = field(default_factory=AcceleratorCfg)

    @dataclass
    class ModelCfg(MiniMindModelCfg):
        pretrain_path: str = ""

        def build_model(self, *, default_weight: str = "pretrain_768.pth") -> torch.nn.Module:
            weight_path = self.pretrain_path
            if not weight_path:
                from huggingface_hub import hf_hub_download

                weight_path = hf_hub_download(
                    "jingyaogong/minimind-3-pytorch",
                    default_weight,
                    revision="edba70ec15e06bc4280fbb96ac3383d73a7eab91",
                )
            model = super().build_model()
            is_tinyexp_checkpoint = Path(weight_path).suffix == ".ckpt"
            weights = torch.load(weight_path, map_location="cpu", weights_only=not is_tinyexp_checkpoint)
            model.load_state_dict(weights["model_state_dict"] if is_tinyexp_checkpoint else weights)
            return model

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class DataloaderCfg:
        train_batch_size_per_device: int = 4
        data_path: str = ""
        max_seq_len: int = 768

        def build_train_dataset(self, tokenizer: "PreTrainedTokenizerBase") -> Dataset:
            from tinyexp.examples.language_models.minimind.dataset import SFTDataset

            data_path = self.data_path or str(files("tinyexp.examples") / "assets" / "minimind" / "sft_smoke.jsonl")
            return SFTDataset(data_path, tokenizer, max_length=self.max_seq_len)

        def build_train_dataloader(self, dataset: Dataset, skip_batches: int = 0) -> DataLoader:
            # Recreate the epoch permutation without reprocessing skipped examples on resume.
            indices = torch.randperm(len(dataset)).tolist()[skip_batches * self.train_batch_size_per_device :]
            return DataLoader(dataset, batch_size=self.train_batch_size_per_device, sampler=indices, pin_memory=True)

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class OptimizerCfg:
        lr: float = 1e-5

        def build_optimizer(self, model: torch.nn.Module) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr)

        def lr_at_step(self, step: int, total_steps: int) -> float:
            # MiniMind's default cosine schedule uses one-based steps and a 10% floor.
            return self.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / total_steps)))

    optimizer_cfg: OptimizerCfg = field(default_factory=OptimizerCfg)

    @dataclass
    class TrainCfg:
        epochs: int = 5
        seed: int = 42
        save_interval: int = 1000
        accumulation_steps: int = 1

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        if self.mode != "train":
            raise UnknownExperimentModeError(self.mode, allowed=("train", "help"))
        if self.train_cfg.epochs < 1 or self.train_cfg.save_interval < 1:
            raise ValueError("train_cfg.epochs and train_cfg.save_interval must be positive")  # noqa: TRY003
        if self.train_cfg.accumulation_steps < 1 or self.dataloader_cfg.train_batch_size_per_device < 1:
            raise ValueError("Batch size and accumulation_steps must be positive")  # noqa: TRY003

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
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(self.train_cfg.seed)

        tokenizer = self.model_cfg.build_tokenizer()
        dataset = self.dataloader_cfg.build_train_dataset(tokenizer)
        model = self.model_cfg.build_model().to(accelerator.device)
        parameter_count = sum(param.numel() for param in model.parameters())
        logger.info(f"MiniMind-3 Dense: {parameter_count:,} parameters on {torch.cuda.get_device_name()}")
        optimizer = self.optimizer_cfg.build_optimizer(model)
        model, optimizer = accelerator.prepare(model, optimizer)
        model_to_save = accelerator.unwrap_model(model)
        scaler = accelerator._scaler if self.accelerator_cfg.mixed_precision == "fp16" else None
        accumulation = self.train_cfg.accumulation_steps
        batch_size = self.dataloader_cfg.train_batch_size_per_device
        steps_per_epoch = math.ceil(len(dataset) / (batch_size * accumulation))
        total_steps = self.train_cfg.epochs * steps_per_epoch
        schedule = {"total_steps": total_steps, "accumulation_steps": accumulation, "batch_size": batch_size}
        step = 0
        rng_state = None
        if self.resume_from:
            checkpoint = self.checkpoint_cfg.load_checkpoint(
                self.resume_from, model=model_to_save, optimizer=optimizer, scaler=scaler, map_location="cpu"
            )
            step = checkpoint["global_step"]
            extra_state = checkpoint.get("extra_state", {})
            rng_state = extra_state.get("rng_state")
            if any(extra_state.get(k, v) != v for k, v in schedule.items()) or not 0 <= step <= total_steps:
                raise ValueError("Checkpoint and run have different training schedules")  # noqa: TRY003
            del checkpoint
            logger.info(f"Resuming after step {step}/{total_steps}")

        start_epoch, skip_steps = divmod(step, steps_per_epoch)
        if skip_steps and rng_state is None:
            raise ValueError("A mid-epoch checkpoint must contain RNG state")  # noqa: TRY003
        for epoch in range(start_epoch, self.train_cfg.epochs):
            random.seed(self.train_cfg.seed + epoch)
            torch.manual_seed(self.train_cfg.seed + epoch)
            loader = iter(self.dataloader_cfg.build_train_dataloader(dataset, skip_steps * accumulation))
            if skip_steps:
                self.checkpoint_cfg.restore_rng_state(rng_state)
                skip_steps = 0
            while batches := list(islice(loader, accumulation)):
                step += 1
                lr = self.optimizer_cfg.lr_at_step(step, total_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                loss, target_count = backward_batch(model, batches, accelerator)
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                accelerator.optimizer_step(optimizer)
                logger.info(f"step={step} loss={loss.item():.4f} lr={lr:.8f} tokens={target_count}")
                if step % self.train_cfg.save_interval == 0 or step == total_steps:
                    self.checkpoint_cfg.save_checkpoint(
                        run_dir=run_dir,
                        name=self.checkpoint_cfg.last_ckpt_name,
                        model=model_to_save,
                        optimizer=optimizer,
                        scaler=scaler,
                        epoch=epoch,
                        global_step=step,
                        exp_name=self.exp_name,
                        exp_class=self.exp_class,
                        extra_state={"rng_state": self.checkpoint_cfg.capture_rng_state(), **schedule},
                    )


if __name__ == "__main__":
    store_and_run_exp(Exp)
