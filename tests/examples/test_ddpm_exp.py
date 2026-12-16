"""Check DDPM against dome272 and exercise checkpoint resume and standalone sampling on CPU."""

import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Optional

import pytest
import torch
from dome272_ddpm import EMA
from dome272_ddpm import Diffusion as ReferenceDiffusion
from PIL import Image
from torch import nn
from torch.nn import functional as F

from tinyexp.examples.image_generation.ddpm_exp import IMAGE_SIZE, Exp, UNet
from tinyexp.examples.image_generation.flow_matching_exp import Exp as FlowExp
from tinyexp.examples.image_generation.meanflow.meanflow_exp import Exp as MeanFlowExp

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def single_threaded_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


def _geometry_exp(tmp_path: Path, name: str, experiment=Exp):
    exp = experiment(output_root=str(tmp_path), exp_name=name)
    exp.dataloader_cfg.demo_data = True
    exp.dataloader_cfg.num_workers = 0
    if experiment is MeanFlowExp:
        exp.model_cfg.width = 32
        exp.model_cfg.depth = 2
    else:
        exp.model_cfg.base_channels = 8
    if experiment is Exp:
        exp.diffusion_cfg.noise_steps = 8
    return exp


def test_forward_schedule_and_noise_match_dome272() -> None:
    cfg = Exp.DiffusionCfg()
    actual = cfg.build_diffusion(CPU)
    reference = ReferenceDiffusion(device=CPU)
    torch.testing.assert_close(actual.beta, reference.beta, rtol=0, atol=0)
    torch.testing.assert_close(actual.alpha_bar, reference.alpha_hat, rtol=0, atol=0)

    torch.manual_seed(17)
    images = torch.rand(5, 3, IMAGE_SIZE, IMAGE_SIZE).mul(2).sub(1)
    timesteps = torch.tensor([0, 1, 500, 998, 999])
    expected, noise = reference.noise_images(images, timesteps)
    observed = actual.add_noise(images, timesteps, noise)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def _gradients(model: UNet) -> dict[str, torch.Tensor]:
    return {name: param.grad.detach().clone() for name, param in model.named_parameters()}


def test_training_matches_dome272(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exp = _geometry_exp(tmp_path, "ddpm_parity")
    exp.dataloader_cfg.batch_size = 2
    exp.train_cfg.epochs = 3
    exp.train_cfg.class_dropout = 0.4  # Exercise mixed masks even on the five-image dataset.

    actual_losses, actual_grads = [], []
    mse_loss = F.mse_loss
    build_optimizer = exp.train_cfg.build_optimizer

    def capture_loss(*args, **kwargs):
        loss = mse_loss(*args, **kwargs)
        actual_losses.append(loss.detach())
        return loss

    def capture_gradients(model: UNet) -> torch.optim.Optimizer:
        optimizer = build_optimizer(model)
        step = optimizer.step

        def step_with_trace(*args, **kwargs):
            actual_grads.append(_gradients(model))
            return step(*args, **kwargs)

        optimizer.step = step_with_trace
        return optimizer

    with monkeypatch.context() as patch:
        patch.setattr(F, "mse_loss", capture_loss)
        patch.setattr(exp.train_cfg, "build_optimizer", capture_gradients)
        exp.run()
    checkpoint = exp.checkpoint_cfg.load_checkpoint(str(tmp_path / "ddpm_parity" / "last.ckpt"), map_location=CPU)

    torch.manual_seed(exp.train_cfg.seed)
    loader = exp.dataloader_cfg.build_train_dataloader(CPU)
    model = exp.model_cfg.build_model(len(loader.dataset.classes), CPU)
    ema_model = deepcopy(model).eval().requires_grad_(False)
    ema = EMA(exp.train_cfg.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=exp.train_cfg.lr)
    reference = ReferenceDiffusion(noise_steps=exp.diffusion_cfg.noise_steps, img_size=IMAGE_SIZE, device=CPU)
    expected_losses, expected_grads = [], []
    saw_timestep_zero, saw_mixed_mask = False, False
    for _ in range(exp.train_cfg.epochs):
        for images, labels in loader:
            # Match TinyExp's zero-based timesteps and per-example dropout. The noise, loss and EMA
            # then use the reference recipe with EMA warmup set to zero.
            timesteps = torch.randint(0, reference.noise_steps, (len(images),))
            noised, noise = reference.noise_images(images, timesteps)
            drop = torch.rand(len(images)) < exp.train_cfg.class_dropout
            saw_timestep_zero |= (timesteps == 0).any().item()
            saw_mixed_mask |= (drop.any() & ~drop.all()).item()
            labels[drop] = model.null_class
            loss = nn.MSELoss()(model(noised, timesteps, labels), noise)
            optimizer.zero_grad()
            loss.backward()
            expected_losses.append(loss.detach())
            expected_grads.append(_gradients(model))
            optimizer.step()
            ema.step_ema(ema_model, model, step_start_ema=0)

    assert saw_timestep_zero and saw_mixed_mask
    assert checkpoint["epoch"] == 2
    assert checkpoint["global_step"] == len(actual_losses) == len(expected_losses) == 9
    torch.testing.assert_close(torch.stack(actual_losses), torch.stack(expected_losses), rtol=0, atol=0)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
    torch.testing.assert_close(checkpoint["model_state_dict"], model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(checkpoint["optimizer_state_dict"], optimizer.state_dict(), rtol=0, atol=0)
    actual_ema = checkpoint["extra_state"]["ema_state_dict"]
    expected_ema = ema_model.state_dict()
    torch.testing.assert_close(actual_ema, expected_ema, rtol=0, atol=2e-7)
    ema_error = max((actual_ema[name] - expected).abs().max().item() for name, expected in expected_ema.items())
    print(
        f"Training ({checkpoint['global_step']} updates): losses, gradients, model and AdamW exact; EMA max {ema_error:.3g}"
    )


class _TracedModel(nn.Module):
    def __init__(self, model: UNet, timestep_offset: int = 0) -> None:
        super().__init__()
        self.model = model
        self.null_class = model.null_class
        self.timestep_offset = timestep_offset
        self.calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def forward(self, images: torch.Tensor, timesteps: torch.Tensor, labels: Optional[torch.Tensor]) -> torch.Tensor:
        timesteps = timesteps - self.timestep_offset
        if labels is None:
            labels = torch.full_like(timesteps, self.null_class)
        self.calls.append((images.clone(), timesteps.clone(), labels.clone()))
        return self.model(images, timesteps, labels)


@pytest.mark.parametrize(("noise_steps", "cfg_scale"), [(32, 0.0), (32, 1.0), (32, 3.0), (1000, 3.0)])
def test_reverse_trajectory_matches_dome272(noise_steps: int, cfg_scale: float) -> None:
    torch.manual_seed(42)
    model = Exp.ModelCfg(base_channels=8).build_model(5, CPU).eval()
    actual_model, reference_model = _TracedModel(model), _TracedModel(deepcopy(model), timestep_offset=1)
    cfg = Exp.DiffusionCfg(noise_steps=noise_steps)
    actual = cfg.build_diffusion(CPU)
    reference = ReferenceDiffusion(noise_steps=cfg.noise_steps, img_size=IMAGE_SIZE, device=CPU)
    # The upstream loop uses indices T..1. Prefix a clean sentinel so that every noisy state
    # maps to TinyExp's T-1..0, including the final update with no Gaussian draw.
    reference.beta = torch.cat((torch.zeros(1), reference.beta))
    reference.alpha = 1 - reference.beta
    reference.alpha_hat = reference.alpha.cumprod(dim=0)
    reference.noise_steps += 1

    labels = torch.tensor([0, 4] if noise_steps == 32 else [4])
    torch.manual_seed(17)
    expected = reference.sample(
        reference_model,
        len(labels),
        labels if cfg_scale else None,
        cfg_scale if cfg_scale > 1 else 0,
    )
    generator = torch.Generator().manual_seed(17)
    observed = actual.sample(actual_model, labels, cfg_scale, generator)
    assert torch.equal(generator.get_state(), torch.get_rng_state())

    calls_per_step = 2 if cfg_scale > 1 else 1
    assert len(actual_model.calls) == len(reference_model.calls) == cfg.noise_steps * calls_per_step
    max_latent_error = 0.0
    for index, ((latent, timestep, used_labels), (ref_latent, ref_timestep, ref_labels)) in enumerate(
        zip(actual_model.calls, reference_model.calls)
    ):
        expected_timestep = cfg.noise_steps - 1 - index // calls_per_step
        assert timestep.tolist() == [expected_timestep] * len(labels)
        assert torch.equal(timestep, ref_timestep)
        assert torch.equal(used_labels, ref_labels)
        torch.testing.assert_close(latent, ref_latent, rtol=0, atol=3e-5)
        max_latent_error = max(max_latent_error, (latent - ref_latent).abs().max().item())

    torch.testing.assert_close(observed, reference.last_sample, rtol=0, atol=3e-5)
    sample_error = (observed - reference.last_sample).abs().max().item()
    pixel_error = ((observed * 255).to(torch.uint8).short() - expected.short()).abs().max().item()
    assert pixel_error <= 1
    print(
        f"Sampling ({noise_steps} steps, CFG={cfg_scale:g}): "
        f"latent max {max_latent_error:.3g}, image max {sample_error:.3g}, uint8 max {pixel_error}"
    )


def test_geometry_training_improves_fixed_noise_prediction(tmp_path: Path) -> None:
    exp = _geometry_exp(tmp_path, "ddpm_geometry")
    exp.diffusion_cfg.noise_steps = 100
    exp.diffusion_cfg.beta_end = 0.1
    exp.train_cfg.epochs = 240
    exp.train_cfg.save_every = exp.train_cfg.epochs

    torch.manual_seed(exp.train_cfg.seed)
    dataset = exp.dataloader_cfg.build_train_dataloader(CPU).dataset
    images, labels = zip(*dataset)
    evaluation_steps = torch.tensor([9, 29, 59, 89])
    images = torch.stack(images).repeat(len(evaluation_steps), 1, 1, 1)
    labels = torch.tensor(labels).repeat(len(evaluation_steps))
    timesteps = evaluation_steps.repeat_interleave(len(dataset))
    generator = torch.Generator().manual_seed(2026)
    noise = torch.randn(images.shape, generator=generator)
    noisy = exp.diffusion_cfg.build_diffusion(CPU).add_noise(images, timesteps, noise)
    model = exp.model_cfg.build_model(len(dataset.classes), CPU).eval()

    with torch.no_grad():
        initial_loss = F.mse_loss(model(noisy, timesteps, labels), noise).item()
    exp.run()
    path = tmp_path / "ddpm_geometry" / "last.ckpt"
    checkpoint = exp.checkpoint_cfg.load_checkpoint(str(path), map_location=CPU)
    assert checkpoint["global_step"] == exp.train_cfg.epochs
    model.load_state_dict(checkpoint["extra_state"]["ema_state_dict"])
    with torch.no_grad():
        fitted_loss = F.mse_loss(model(noisy, timesteps, labels), noise).item()
        permuted = (labels + 1) % len(dataset.classes)
        permuted_loss = F.mse_loss(model(noisy, timesteps, permuted), noise).item()
    print(
        f"Geometry fixed-noise MSE: initial {initial_loss:.4f}, EMA {fitted_loss:.4f}, permuted labels {permuted_loss:.4f}"
    )
    assert fitted_loss < 0.85 * initial_loss
    assert fitted_loss < permuted_loss


@pytest.mark.parametrize(
    ("experiment", "reference"),
    [(Exp, False), (FlowExp, False), (MeanFlowExp, False), (MeanFlowExp, True)],
    ids=["ddpm", "flow_matching", "meanflow", "meanflow_reference"],
)
def test_image_resume_and_sample(tmp_path: Path, experiment, reference) -> None:
    train = _geometry_exp(tmp_path, "resumed", experiment)
    if reference:
        train.model_cfg.reference = True
    train.train_cfg.epochs = 1
    train.run()
    checkpoint_path = str(tmp_path / "resumed" / "last.ckpt")
    first = train.checkpoint_cfg.load_checkpoint(checkpoint_path, map_location=CPU)

    train.resume_from = checkpoint_path
    train.train_cfg.epochs = 2
    train.run()
    resumed = train.checkpoint_cfg.load_checkpoint(checkpoint_path, map_location=CPU)

    baseline = _geometry_exp(tmp_path, "uninterrupted", experiment)
    if reference:
        baseline.model_cfg.reference = True
    baseline.train_cfg.epochs = 2
    baseline.run()
    uninterrupted = baseline.checkpoint_cfg.load_checkpoint(
        str(tmp_path / "uninterrupted" / "last.ckpt"), map_location=CPU
    )

    assert first["global_step"] == 1
    assert resumed["global_step"] == uninterrupted["global_step"] == 2
    for key in ("model_state_dict", "optimizer_state_dict"):
        torch.testing.assert_close(resumed[key], uninterrupted[key], rtol=0, atol=0)
    torch.testing.assert_close(
        resumed["extra_state"]["ema_state_dict"], uninterrupted["extra_state"]["ema_state_dict"], rtol=0, atol=0
    )

    for filename in ("first.png", "repeat.png"):
        result = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                experiment.__module__,
                "mode=sample",
                f"output_root={tmp_path}",
                "exp_name=samples",
                f"resume_from={checkpoint_path}",
                "sample_cfg.classes=[circle,triangle]",
                "sample_cfg.samples_per_class=2",
                *(["sample_cfg.steps=4"] if experiment is FlowExp else []),
                f"sample_cfg.filename={filename}",
            ],
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        if experiment is FlowExp:
            assert "8 model forwards" in result.stderr
        elif experiment is MeanFlowExp:
            assert "1 model forwards" in result.stderr
        else:
            assert "with 8 denoising steps" in result.stderr

    sample_dir = tmp_path / "samples"
    with Image.open(sample_dir / "first.png") as image:
        # Two 32x32 images in each direction with 2-pixel grid padding.
        assert image.format == "PNG"
        assert image.mode == "RGB"
        assert image.size == (70, 70)
    assert (sample_dir / "first.png").read_bytes() == (sample_dir / "repeat.png").read_bytes()
