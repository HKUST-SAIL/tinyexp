"""Train a class-conditional Improved MeanFlow (iMF) DiT on native 32x32 images.

Modes : train | sample | help
Run   :
    python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=help
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.meanflow.meanflow_exp output_root=/tmp/tinyexp-imf-smoke dataloader_cfg.demo_data=true model_cfg.width=32 model_cfg.depth=2 train_cfg.epochs=1
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.meanflow.meanflow_exp output_root=/tmp/tinyexp-imf-smoke dataloader_cfg.demo_data=true model_cfg.width=32 model_cfg.depth=2 train_cfg.epochs=2 resume_from=/tmp/tinyexp-imf-smoke/meanflow_exp/last.ckpt
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample output_root=/tmp/tinyexp-imf-smoke 'sample_cfg.classes=[circle,triangle]' sample_cfg.steps=1 sample_cfg.filename=one.png
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample output_root=/tmp/tinyexp-imf-smoke 'sample_cfg.classes=[circle,triangle]' sample_cfg.steps=5 sample_cfg.filename=five.png
    python -m tinyexp.examples.image_generation.meanflow.meanflow_exp device=cuda output_root=/tmp/tinyexp-imf-cifar10
    python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda output_root=/tmp/tinyexp-imf-cifar10 sample_cfg.steps=1 sample_cfg.filename=one.png
    python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample device=cuda output_root=/tmp/tinyexp-imf-cifar10 sample_cfg.steps=5 sample_cfg.filename=five.png
    python -m tinyexp.examples.image_generation.meanflow.meanflow_exp mode=sample output_root=/tmp/tinyexp-imf-reference sample_cfg.upstream_weights=/tmp/tinyexp-imf-reference/step_0200000.pt sample_cfg.steps=1 sample_cfg.cfg_scale=2
Env   : One process with launcher=mp. The CPU smoke uses bundled shapes. CIFAR-10 downloads on first use.
        The two velocity heads share a small patch transformer. Sampling uses the EMA and one forward per interval.
        CFG is a model input during training and sampling. Use 0 for the null class or a scale from 1 to 7.5.
        Set model_cfg.reference=true to train the checkpoint-compatible MFDiT. For sampling a raw upstream
        CIFAR-10 state_dict, sample_cfg.upstream_weights reads its dimensions from the file.
Needs : tinyexp[pytorch]. CPU for shapes or a CUDA GPU for CIFAR-10.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,samples.png}. Each grid row holds one class.

The objective follows haidog-yaqub/MeanFlow at 787c2400784942d7bd00b6d7736bd8d9252d05fa (MIT).
TinyExp uses its own smaller DiT, FP32, constant LR and EMA with the shared CIFAR-10 training budget.
"""

# The adapted iMF objective and sampler are distributed under the upstream MIT License.
# Copyright (c) 2025 Jiarui Hai
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tinyexp import store_and_run_exp
from tinyexp.examples.image_generation.ddpm_exp import IMAGE_SIZE, ImageGenerationExp
from tinyexp.examples.image_generation.meanflow.dit import ReferenceDiT

MAX_CFG = 7.5


class DiTBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.modulate = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        nn.init.zeros_(self.modulate[-1].weight)
        nn.init.zeros_(self.modulate[-1].bias)

    def forward(self, tokens, condition):
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = self.modulate(condition).chunk(6, dim=-1)
        batch, patches, width = tokens.shape
        hidden = self.norm(tokens) * (1 + scale) + shift
        q, k, v = self.qkv(hidden).reshape(batch, patches, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        # Explicit attention supports forward-mode differentiation on both CPU and CUDA.
        attention = ((q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)).softmax(dim=-1)
        hidden = (attention @ v).transpose(1, 2).reshape_as(tokens)
        tokens = tokens + gate * self.proj(hidden)
        return tokens + mlp_gate * self.mlp(self.norm(tokens) * (1 + mlp_scale) + mlp_shift)


class MeanFlowDiT(nn.Module):
    def __init__(self, classes: int, width: int, depth: int, heads: int, patch: int):
        super().__init__()
        self.null_class = classes
        self.patch = patch
        self.embed = nn.Conv2d(3, width, patch, stride=patch)
        self.position = nn.Parameter(torch.randn(1, (IMAGE_SIZE // patch) ** 2, width) * 0.02)
        self.label = nn.Embedding(classes + 1, width)
        self.register_buffer("frequency", 1000 * torch.exp(-math.log(10000) * torch.arange(0, width, 2) / width))
        self.condition = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(DiTBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.average = nn.Linear(width, 3 * patch**2)
        self.instant = nn.Linear(width, 3 * patch**2)
        for head in (self.average, self.instant):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def unpatch(self, pixels):
        side = IMAGE_SIZE // self.patch
        return (
            pixels.reshape(-1, side, side, self.patch, self.patch, 3)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(-1, 3, IMAGE_SIZE, IMAGE_SIZE)
        )

    def forward(self, images, t, r, labels, guidance):
        angles = torch.stack((t, r, guidance / MAX_CFG), dim=1)[:, :, None] * self.frequency
        condition = self.condition(torch.cat((angles.cos(), angles.sin()), dim=-1).flatten(1)) + self.label(labels)
        condition = condition[:, None, :]
        tokens = self.embed(images).flatten(2).transpose(1, 2) + self.position
        for block in self.blocks:
            tokens = block(tokens, condition)
        shift, scale = self.final_modulation(condition).chunk(2, dim=-1)
        tokens = self.norm(tokens) * (1 + scale) + shift
        return self.unpatch(self.average(tokens)), self.unpatch(self.instant(tokens))


def adaptive_l2(error: torch.Tensor) -> torch.Tensor:
    squared = error.square().flatten(1).mean(1)
    return ((1 / (squared.detach() + 0.01)) * squared).mean()


def imf_loss(model, images, labels, *, class_dropout: float) -> torch.Tensor:
    batch, device = len(labels), images.device
    reference = isinstance(model, ReferenceDiT)
    if reference:
        draws = np.random.randn(batch, 2).astype(np.float32) - 0.4
        times = torch.from_numpy(1 / (1 + np.exp(-draws))).to(device)
        r, t = times.sort(dim=1).values.unbind(1)
    else:
        r, t = (torch.randn(2, batch, device=device) - 0.4).sigmoid().sort(dim=0).values
    w = torch.ones_like(t)
    count = int(0.75 * batch)
    if count or not reference:
        guided = torch.randperm(batch, device=device)[:count]
        w[guided] = torch.empty(count, device=device).uniform_(1, MAX_CFG)
    # The pinned trainer draws image noise before label dropout. Preserve the old compact RNG stream.
    if reference:
        noise = torch.randn_like(images)
    drop = torch.rand(batch, device=device) < class_dropout
    labels = labels.masked_fill(drop, model.null_class)
    w = w.masked_fill(drop, 1)
    if not reference:
        noise = torch.randn_like(images)
    time = t[:, None, None, None]
    z = (1 - time) * images + time * noise
    return imf_objective(model, z, t, r, labels, w, noise - images)


def imf_objective(model, z, t, r, labels, w, velocity) -> torch.Tensor:
    with torch.no_grad():
        _, tangent = model(z, t, r, labels, w)
        _, uncond = model(z, t, r, torch.full_like(labels, model.null_class), torch.ones_like(w))
        target = velocity + (1 - 1 / w[:, None, None, None]) * (tangent - uncond)

    def velocities(z, t, r):
        return model(z, t, r, labels, w)

    average, derivative, instant = torch.func.jvp(
        velocities, (z, t, r), (tangent, torch.ones_like(t), torch.zeros_like(r)), has_aux=True
    )
    estimate = average + (t - r)[:, None, None, None] * derivative.detach()
    return adaptive_l2(estimate - target) + adaptive_l2(instant - target)


@dataclass(repr=False)
class Exp(ImageGenerationExp):
    method = "meanflow"

    @dataclass
    class ModelCfg:
        width: int = 128
        depth: int = 4
        heads: int = 4
        patch: int = 4
        reference: bool = False

        def build_model(self, num_classes, device):
            if (
                min(self.width, self.depth, self.heads, self.patch) < 1
                or self.width % 2
                or self.width % self.heads
                or IMAGE_SIZE % self.patch
            ):
                message = "Use positive dimensions, even width divisible by heads, and a patch dividing 32"
                raise ValueError(message)
            if self.reference:
                if self.width % 4:
                    raise ValueError("Reference DiT width must be divisible by four")  # noqa: TRY003
                return ReferenceDiT(num_classes, self.width, self.depth, self.heads, self.patch).to(device)
            return MeanFlowDiT(num_classes, self.width, self.depth, self.heads, self.patch).to(device)

    model_cfg: ModelCfg = field(default_factory=ModelCfg)

    @dataclass
    class TrainCfg(ImageGenerationExp.TrainCfg):
        lr: float = 1e-4
        grad_clip: float = 5.0

        def build_optimizer(self, model):
            return torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=0)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    @dataclass
    class SampleCfg(ImageGenerationExp.SampleCfg):
        steps: int = 1
        cfg_scale: float = 4.25
        upstream_weights: str = ""

    sample_cfg: SampleCfg = field(default_factory=SampleCfg)

    def _load_image_checkpoint(self, path: str) -> dict:
        checkpoint = super()._load_image_checkpoint(path)
        checkpoint["extra_state"][self.method]["model_cfg"].setdefault("reference", False)
        return checkpoint

    def sample_state(self, run_dir: Path):
        path = self.sample_cfg.upstream_weights
        if not path:
            return super().sample_state(run_dir)
        if self.resume_from:
            raise ValueError("Choose either upstream_weights or resume_from")  # noqa: TRY003
        weights = torch.load(path, map_location="cpu", weights_only=True)
        # Upstream saves only the model state_dict. Class order is fixed by CIFAR-10.
        classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
        required = {"x_embedder.proj.weight", "blocks.0.attn.q_norm.weight", "y_embedder.embedding.weight"}
        if not isinstance(weights, dict) or not required.issubset(weights):
            message = "upstream_weights expects the raw MFDiT state_dict saved by the reference trainer"
            raise ValueError(message)
        width, channels, patch, patch_w = weights["x_embedder.proj.weight"].shape
        if channels != 3 or patch != patch_w or weights["y_embedder.embedding.weight"].shape != (11, width):
            message = "Expected a CIFAR-10 MFDiT with RGB input, square patches and ten classes plus the null class"
            raise ValueError(message)
        head_width = weights["blocks.0.attn.q_norm.weight"].numel()
        depth = sum(key.endswith(".attn.qkv.weight") for key in weights)
        config = {"width": width, "depth": depth, "heads": width // head_width, "patch": patch, "reference": True}
        return {"model_cfg": config, "class_names": classes}, weights, f"upstream weights from {path}"

    def train(self, device: torch.device, run_dir: Path, logger) -> None:
        if self.sample_cfg.upstream_weights:
            raise ValueError("upstream_weights requires mode=sample")  # noqa: TRY003
        if self.model_cfg.reference:
            np.random.seed(self.train_cfg.seed % 2**32)
        loss = partial(imf_loss, class_dropout=self.train_cfg.class_dropout)
        self.train_with_loss(device, run_dir, logger, loss, "adaptive iMF loss")

    @torch.no_grad()
    def sample_images(self, model, labels, generator, recipe, logger) -> torch.Tensor:
        cfg = self.sample_cfg
        if cfg.steps < 1 or (cfg.cfg_scale != 0 and not 1 <= cfg.cfg_scale <= MAX_CFG):
            raise ValueError("Use positive sample_cfg.steps and CFG scale 0 or in [1, 7.5]")  # noqa: TRY003
        if cfg.cfg_scale == 0:
            labels = torch.full_like(labels, model.null_class)
        w = torch.full_like(labels, cfg.cfg_scale or 1, dtype=torch.float32)
        z = torch.randn((len(labels), 3, IMAGE_SIZE, IMAGE_SIZE), generator=generator, device=labels.device)
        grid = torch.linspace(1, 0, cfg.steps + 1, device=labels.device)
        for t, r in zip(grid[:-1], grid[1:]):
            average, _ = model(z, t.expand_as(w), r.expand_as(w), labels, w)
            z = z - (t - r) * average
        return z.clamp(-1, 1).add(1).mul(0.5)


if __name__ == "__main__":
    store_and_run_exp(Exp)
