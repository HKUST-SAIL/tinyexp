"""Optional Clean-FID evaluation of TinyExp CIFAR-10 EMA checkpoints.

See docs/experiments/image-generation/sampling.md.
"""

import argparse
import logging
from pathlib import Path

import torch

from tinyexp.examples.image_generation.ddpm_exp import Exp as DDPM
from tinyexp.examples.image_generation.flow_matching_exp import Exp as FlowMatching
from tinyexp.examples.image_generation.meanflow.meanflow_exp import Exp as MeanFlow

PRESETS = {"ddpm": DDPM, "flow_matching": FlowMatching, "imf-1": MeanFlow, "imf-5": MeanFlow}
NUM_IMAGES = 50_000
BATCH_SIZE = 50


def evaluate(preset: str, checkpoint: Path, device: torch.device) -> float:
    try:
        from cleanfid import fid
    except ModuleNotFoundError as exc:
        if exc.name != "cleanfid":
            raise
        message = (
            "Install the optional clean-fid dependencies first; "
            "see docs/experiments/image-generation/sampling.md#optional-fid-50k"
        )
        raise SystemExit(message) from exc

    exp = PRESETS[preset](resume_from=str(checkpoint))
    recipe, weights, _ = exp.sample_state(checkpoint.parent)
    if recipe["dataset"] != "cifar10" or len(recipe["class_names"]) != 10:
        raise ValueError("Expected a TinyExp CIFAR-10 checkpoint with ten classes")  # noqa: TRY003

    cfg = exp.sample_cfg
    if preset == "imf-5":
        cfg.steps = 5
    steps = recipe["diffusion_cfg"]["noise_steps"] if preset == "ddpm" else cfg.steps
    model = exp.ModelCfg(**recipe["model_cfg"]).build_model(10, device).eval()
    model.load_state_dict(weights)
    labels = torch.arange(10, device=device).repeat_interleave(BATCH_SIZE // 10)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    logger = logging.getLogger(__name__)

    @torch.no_grad()
    def generate(_latents: torch.Tensor) -> torch.Tensor:
        # TinyExp draws its own initial (and DDPM reverse-step) noise. Advance one RNG across batches.
        images = exp.sample_images(model, labels, rng, recipe, logger)
        return images.mul(255).add_(0.5).clamp_(0, 255).to(dtype=torch.uint8, device="cpu")

    print(f"{preset} EMA: {checkpoint}, steps={steps}, CFG={cfg.cfg_scale}, seed={cfg.seed}, batch={BATCH_SIZE}")
    return fid.compute_fid(
        gen=generate,
        mode="clean",
        dataset_name="cifar10",
        dataset_res=32,
        dataset_split="train",
        num_gen=NUM_IMAGES,
        batch_size=BATCH_SIZE,
        device=device,
        use_dataparallel=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=PRESETS)
    parser.add_argument("checkpoint", type=Path, help="Trusted TinyExp EMA export or last.ckpt for this recipe")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint: {args.checkpoint}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu only if prepared for a long evaluation")
    score = evaluate(args.preset, args.checkpoint, torch.device(args.device))
    print(f"{args.preset} Clean-FID ({NUM_IMAGES} generated vs. CIFAR-10 train): {score:.4f}")
