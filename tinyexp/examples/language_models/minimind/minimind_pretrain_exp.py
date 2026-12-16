"""Pretrain MiniMind-3 Dense (64M) from scratch and compare held-out text loss before and after training.

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp mode=help
    CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp launcher=mp
    python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp mode=eval
Env   : Bundled tokenizer and separate train/validation texts. Override dataloader_cfg.data_path and
        dataloader_cfg.val_path with local JSONL files containing a text field. For resume, keep the same
        data and training settings. Each step is one update over train_cfg.accumulation_steps microbatches.
Needs : tinyexp[pytorch], transformers==4.57.6, datasets==3.6.0. One BF16 CUDA GPU for training, CPU for eval.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt}. Eval reads resume_from or last.ckpt. For SFT, pass
        the checkpoint as model_cfg.pretrain_path.
"""

import math
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader, Dataset

from tinyexp import store_and_run_exp
from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp as SFTExp
from tinyexp.examples.language_models.minimind.minimind_sft_exp import MiniMindModelCfg
from tinyexp.exceptions import UnknownExperimentModeError

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader) -> tuple[float, int]:
    model.eval()
    loss_sum, targets = 0.0, 0
    for inputs, labels in loader:
        count = int((labels[:, 1:] != -100).sum())
        loss_sum += model(inputs, labels=labels).loss.item() * count
        targets += count
    return loss_sum / targets, targets


@dataclass(repr=False)
class Exp(SFTExp):
    ModelCfg = MiniMindModelCfg
    model_cfg: MiniMindModelCfg = field(default_factory=MiniMindModelCfg)
    prompt: str = "太阳从东方"

    @dataclass
    class DataloaderCfg(SFTExp.DataloaderCfg):
        max_seq_len: int = 128
        val_path: str = ""

        def build_train_dataset(self, tokenizer: "PreTrainedTokenizerBase") -> Dataset:
            from tinyexp.examples.language_models.minimind.dataset import PretrainDataset

            path = self.data_path or str(files("tinyexp.examples") / "assets" / "minimind" / "pretrain_smoke.jsonl")
            return PretrainDataset(path, tokenizer, self.max_seq_len)

        def build_val_dataloader(self, tokenizer: "PreTrainedTokenizerBase") -> DataLoader:
            from tinyexp.examples.language_models.minimind.dataset import PretrainDataset

            path = self.val_path or str(files("tinyexp.examples") / "assets" / "minimind" / "pretrain_val.jsonl")
            dataset = PretrainDataset(path, tokenizer, self.max_seq_len)
            return DataLoader(dataset, batch_size=self.train_batch_size_per_device)

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class OptimizerCfg(SFTExp.OptimizerCfg):
        lr: float = 5e-4

    optimizer_cfg: OptimizerCfg = field(default_factory=OptimizerCfg)

    @dataclass
    class TrainCfg(SFTExp.TrainCfg):
        epochs: int = 2

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        if self.mode == "train":
            super().run()
        elif self.mode == "eval":
            self._compare()
        else:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))

    def _compare(self) -> None:
        run_dir = self.get_run_dir()
        logger = self.logger_cfg.build_logger(save_dir=run_dir)
        checkpoint = self.resume_from or str(Path(run_dir) / self.checkpoint_cfg.last_ckpt_name)
        tokenizer = self.model_cfg.build_tokenizer()
        loader = self.dataloader_cfg.build_val_dataloader(tokenizer)
        torch.manual_seed(self.train_cfg.seed)
        model = self.model_cfg.build_model()
        prefix = tokenizer(self.prompt, add_special_tokens=False).input_ids
        inputs = torch.tensor([[tokenizer.bos_token_id, *prefix]])
        for path in (None, checkpoint):
            if path:
                self.checkpoint_cfg.load_checkpoint(path, model=model, map_location="cpu")
            loss, count = evaluate(model, loader)
            output = model.generate(inputs, do_sample=False, max_new_tokens=48, eos_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(output[0, inputs.size(1) :], skip_special_tokens=True)
            logger.info(
                f"{path or 'random'} tokens={count} val_loss={loss:.4f} ppl={math.exp(loss):.2f} {self.prompt!r} -> {text!r}"
            )


if __name__ == "__main__":
    store_and_run_exp(Exp)
