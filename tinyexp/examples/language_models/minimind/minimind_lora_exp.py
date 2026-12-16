"""Single-GPU LoRA fine-tuning of MiniMind-3 Dense from SFT weights.

Modes : train | merge | help
Run   :
    python -m tinyexp.examples.language_models.minimind.minimind_lora_exp mode=help
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync --with transformers==4.57.6 --with datasets==3.6.0 python -m tinyexp.examples.language_models.minimind.minimind_lora_exp launcher=mp output_root=/tmp/tinyexp-lora-smoke
    uv run --no-sync --with transformers==4.57.6 --with datasets==3.6.0 python -m tinyexp.examples.language_models.minimind.minimind_lora_exp mode=merge output_root=/tmp/tinyexp-lora-smoke resume_from=/tmp/tinyexp-lora-smoke/minimind_lora_exp/last.ckpt
Env   : Leave dataloader_cfg.data_path unset to use assets/minimind/sft_smoke.jsonl (4 chats, 1 epoch).
        The default full_sft_768.pth uses the Hugging Face cache. Set HF_HUB_OFFLINE=1 once cached.
        Use model_cfg.pretrain_path for local SFT weights. Reuse the same base weights and LoRA settings for resume or merge.
Needs : tinyexp[pytorch], transformers==4.57.6, datasets==3.6.0 and one BF16 CUDA GPU for training
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt} for training, merged.pth in the same directory for CPU merge.
        last.ckpt stores adapter and training state. merged.pth is a full model state dict.

Adapted from MiniMind's Apache-2.0 train_lora.py and model_lora.py at 96de892.
"""

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch
from torch import nn

from tinyexp import store_and_run_exp
from tinyexp.examples.language_models.minimind.minimind_grpo_exp import Exp as GRPOExp
from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp as SFTExp
from tinyexp.exceptions import UnknownExperimentModeError


class LoRA(nn.Module):
    def __init__(self, size: int, rank: int, alpha: Optional[float]) -> None:
        super().__init__()
        scaling = (rank if alpha is None else alpha) / rank
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        self.A = nn.Linear(size, rank, bias=False)
        self.B = nn.Linear(rank, size, bias=False)
        nn.init.normal_(self.A.weight, std=0.02)
        nn.init.zeros_(self.B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x)) * self.scaling


def apply_lora(model: nn.Module, rank: int, alpha: Optional[float]) -> None:
    model.requires_grad_(False)
    # Snapshot the layers before adding the adapter's own linear projections.
    for layer in list(model.modules()):
        if isinstance(layer, nn.Linear) and layer.in_features == layer.out_features:
            adapter = LoRA(layer.in_features, rank, alpha).to(layer.weight.device)
            layer.add_module("lora", adapter)

            def forward(x: torch.Tensor, base_forward=layer.forward, adapter=adapter) -> torch.Tensor:
                return base_forward(x) + adapter(x)

            layer.forward = forward


def _adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value for name, value in model.state_dict().items() if "lora" in name.split(".")}


@torch.no_grad()
def merged_lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    weights = {name: value for name, value in model.state_dict().items() if "lora" not in name.split(".")}
    for name, layer in model.named_modules():
        if hasattr(layer, "lora"):
            adapter = layer.lora
            delta = (adapter.B.weight.float() @ adapter.A.weight.float()) * adapter.scaling
            key = f"{name}.weight" if name else "weight"
            weights[key] = (layer.weight.float() + delta).to(layer.weight.dtype)
    return weights


@dataclass(repr=False)
class Exp(SFTExp):
    @dataclass
    class ModelCfg(GRPOExp.ModelCfg):
        rank: int = 16
        alpha: Optional[float] = None

        def build_model(self) -> nn.Module:
            if self.rank < 1:
                raise ValueError("model_cfg.rank must be positive")  # noqa: TRY003
            model = super().build_model()
            apply_lora(model, self.rank, self.alpha)
            return model

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class DataloaderCfg(SFTExp.DataloaderCfg):
        train_batch_size_per_device: int = 2
        max_seq_len: int = 128

    dataloader_cfg: DataloaderCfg = field(default_factory=DataloaderCfg)

    @dataclass
    class OptimizerCfg(SFTExp.OptimizerCfg):
        lr: float = 1e-4

        def build_optimizer(self, model: nn.Module) -> torch.optim.AdamW:
            return torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=self.lr)

    optimizer_cfg: OptimizerCfg = field(default_factory=OptimizerCfg)

    @dataclass
    class TrainCfg(SFTExp.TrainCfg):
        epochs: int = 1

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    @dataclass
    class CheckpointCfg(SFTExp.CheckpointCfg):
        def save_checkpoint(self, *, model: nn.Module, extra_state: Optional[dict] = None, **kwargs) -> str:
            state = {**(extra_state or {}), "adapter_state_dict": _adapter_state(model)}
            return super().save_checkpoint(extra_state=state, **kwargs)

        def load_checkpoint(self, path: str, *, model: nn.Module, **kwargs) -> dict:
            checkpoint = super().load_checkpoint(path, **kwargs)
            adapter = checkpoint["extra_state"]["adapter_state_dict"]
            if adapter.keys() != _adapter_state(model).keys():
                raise ValueError("Checkpoint adapter keys do not match the LoRA model")  # noqa: TRY003
            model.load_state_dict(adapter, strict=False)
            return checkpoint

    checkpoint_cfg: CheckpointCfg = field(default_factory=CheckpointCfg)

    def run(self) -> None:
        if self.mode == "train":
            super().run()
        elif self.mode == "merge":
            if not self.resume_from:
                raise ValueError("Merge requires resume_from to point to a LoRA checkpoint")  # noqa: TRY003
            model = self.model_cfg.build_model()
            self.checkpoint_cfg.load_checkpoint(self.resume_from, model=model, map_location="cpu")
            run_dir = Path(self.get_run_dir())
            run_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=run_dir) as tmp_dir:
                temp_path = Path(tmp_dir) / "merged.pth"
                torch.save(merged_lora_state(model), temp_path)
                temp_path.replace(run_dir / "merged.pth")
        else:
            raise UnknownExperimentModeError(self.mode, allowed=("train", "merge", "help"))


if __name__ == "__main__":
    store_and_run_exp(Exp)
