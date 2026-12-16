"""Train a class-conditional velocity field on 32x32 RGB images and sample it with Euler integration.

Modes : train | sample | help
Run   :
    python -m tinyexp.examples.image_generation.flow_matching_exp mode=help
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.flow_matching_exp output_root=/tmp/tinyexp-flow-smoke dataloader_cfg.demo_data=true model_cfg.base_channels=8 train_cfg.epochs=1
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.flow_matching_exp output_root=/tmp/tinyexp-flow-smoke dataloader_cfg.demo_data=true model_cfg.base_channels=8 train_cfg.epochs=2 resume_from=/tmp/tinyexp-flow-smoke/flow_matching_exp/last.ckpt
    OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample output_root=/tmp/tinyexp-flow-smoke 'sample_cfg.classes=[circle,triangle]' sample_cfg.steps=4
    python -m tinyexp.examples.image_generation.flow_matching_exp device=cuda output_root=/tmp/tinyexp-flow-cifar10
    python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample device=cuda output_root=/tmp/tinyexp-flow-cifar10 sample_cfg.cfg_scale=1 sample_cfg.filename=cifar10-cfg1.png
    python -m tinyexp.examples.image_generation.flow_matching_exp mode=sample device=cuda output_root=/tmp/tinyexp-flow-cifar10 sample_cfg.cfg_scale=3 sample_cfg.filename=cifar10-cfg3.png
Env   : One process with launcher=mp. Training uses the DDPM U-Net, per-image label dropout and EMA.
        The CPU recipe uses five bundled shapes. CIFAR-10 downloads to dataloader_cfg.data_root on first use.
        The sampler reads class names and EMA weights from last.ckpt or resume_from. Each row is one class.
        sample_cfg.steps controls Euler integration from 0 to 1 (default 32). CFG 0 uses the null class,
        CFG 1 uses the requested class, and CFG 3 combines both predictions. The default sampling seed is 42.
Needs : tinyexp[pytorch]. CPU for the smoke run or one CUDA GPU for CIFAR-10.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,samples.png}. Use sample_cfg.filename to keep both grids.

The linear path follows TorchCFM's independent ConditionalFlowMatcher with sigma=0 (MIT):
https://github.com/atong01/conditional-flow-matching/blob/df912a8417e345a1aa2a141644963919e37c9a3a/torchcfm/conditional_flow_matching.py
"""

from dataclasses import dataclass, field
from pathlib import Path

import torch

from tinyexp import store_and_run_exp
from tinyexp.examples.image_generation.ddpm_exp import IMAGE_SIZE, ImageGenerationExp, UNet, guided_prediction


def flow_training_batch(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noise = torch.randn_like(images)
    times = torch.rand(len(images), device=images.device)
    t = times[:, None, None, None]
    inputs = t * images + (1 - t) * noise
    return inputs, times, images - noise


@torch.no_grad()
def euler_sample(
    model: UNet, labels: torch.Tensor, steps: int, cfg_scale: float, generator: torch.Generator
) -> torch.Tensor:
    if steps < 1:
        raise ValueError("sample_cfg.steps must be positive")  # noqa: TRY003
    images = torch.randn((len(labels), 3, IMAGE_SIZE, IMAGE_SIZE), device=labels.device, generator=generator)
    for step in range(steps):
        times = torch.full_like(labels, step / steps, dtype=images.dtype)
        velocity = guided_prediction(model, images, times, labels, cfg_scale)
        images = images + velocity / steps
    return images.clamp(-1, 1).add(1).mul(0.5)


@dataclass(repr=False)
class Exp(ImageGenerationExp):
    method = "flow_matching"

    @dataclass
    class SampleCfg(ImageGenerationExp.SampleCfg):
        steps: int = 32

    sample_cfg: SampleCfg = field(default_factory=SampleCfg)

    def train(self, device: torch.device, run_dir: Path, logger) -> None:
        self.train_model(device, run_dir, logger, flow_training_batch)

    def sample_images(self, model, labels, generator, recipe, logger) -> torch.Tensor:
        cfg = self.sample_cfg
        logger.info(f"Sampling with {cfg.steps} Euler steps")
        return euler_sample(model, labels, cfg.steps, cfg.cfg_scale, generator)


if __name__ == "__main__":
    store_and_run_exp(Exp)
