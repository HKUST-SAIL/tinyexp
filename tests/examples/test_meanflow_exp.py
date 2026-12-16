"""Compare the iMF loss and gradients to a field with a known directional derivative."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from tinyexp.examples.image_generation.meanflow.meanflow_exp import Exp, imf_loss, imf_objective


class AffineVelocity(nn.Module):
    null_class = 2

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.3))
        self.b = nn.Parameter(torch.tensor(0.7))

    def forward(self, z, t, r, labels, w):
        average = self.a * z + (t + 2 * r)[:, None, None, None]
        instant = self.b * z + (labels + w)[:, None, None, None]
        return average, instant


def test_guided_imf_loss_and_gradients():
    model = AffineVelocity()
    z = torch.linspace(-1, 1, 16).reshape(2, 2, 2, 2)
    t, r = torch.tensor([0.7, 0.9]), torch.tensor([0.2, 0.4])
    labels, w = torch.tensor([1, model.null_class]), torch.tensor([3.0, 1.0])
    v = -2 * z
    loss = imf_objective(model, z, t, r, labels, w, v)
    average, instant = model(z, t, r, labels, w)
    uncond = model.b * z + model.null_class + 1
    target = (v + (1 - 1 / w[:, None, None, None]) * (instant - uncond)).detach()
    # du/dz * v_c + du/dt with r fixed. The target and derivative are stopped during training.
    dv = (model.a * instant + 1).detach()
    residuals = (average + (t - r)[:, None, None, None] * dv - target, instant - target)
    errors = [residual.square().flatten(1).mean(1) for residual in residuals]
    expected = sum((error / (error.detach() + 0.01)).mean() for error in errors)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, tuple(model.parameters())), torch.autograd.grad(expected, tuple(model.parameters()))
    )


@pytest.mark.parametrize("steps", [1, 5])
def test_sampling_integrates_average_velocity(steps, tmp_path):
    class ConstantVelocity(nn.Module):
        def forward(self, z, t, r, labels, w):
            intervals.append((t[0], r[0]))
            return torch.full_like(z, 0.25), torch.zeros_like(z)

    exp = Exp(output_root=str(tmp_path))
    exp.sample_cfg.steps = steps
    intervals = []
    labels = torch.tensor([0])
    samples = exp.sample_images(ConstantVelocity(), labels, torch.Generator().manual_seed(42), {}, None)
    grid = torch.linspace(1, 0, steps + 1)
    torch.testing.assert_close(
        torch.stack([torch.stack(pair) for pair in intervals]), torch.stack((grid[:-1], grid[1:]), dim=1)
    )
    start = torch.randn(samples.shape, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(samples, ((start - 0.25).clamp(-1, 1) + 1) / 2)


def test_upstream_objective_and_sampler():
    upstream = pytest.importorskip("meanflow").MeanFlow(channels=3, num_classes=2, cfg_ratio=0, cfg_scale=4.25)
    # Fix times and guidance on both sides of the upstream loss; retain its own JVP and gradient path.
    t, r, w = torch.tensor([0.9, 0.7]), torch.tensor([0.3, 0.1]), torch.tensor([2.0, 4.25])
    upstream.sample_t_r = lambda batch, device: (t, r, w)

    class UpstreamModel(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, z, t, r, y, w, return_v=True, use_flash_attention=False):
            velocities = self.model(z, t, r, y, w)
            return velocities if return_v else velocities[0]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Exp.ModelCfg(width=32, depth=2).build_model(2, torch.device("cpu"))
        # The two zero-initialized heads would otherwise give a trivial JVP.
        for head in (model.average, model.instant):
            nn.init.normal_(head.weight, std=0.02)
        reference = UpstreamModel(deepcopy(model))
        labels = torch.tensor([0, 1])
        raw = torch.rand(2, 3, 32, 32)
        clean = 2 * raw - 1
        torch.manual_seed(17)
        expected, _ = upstream.loss(reference, raw, labels)
        torch.manual_seed(17)
        noise = torch.randn_like(clean)
        time = t[:, None, None, None]
        loss = imf_objective(model, (1 - time) * clean + time * noise, t, r, labels, w, noise - clean)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        expected.backward()
        gradients = [(p.grad, q.grad) for p, q in zip(model.parameters(), reference.parameters())]
        for actual, ref in gradients:
            torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-5)
        print(
            f"Loss delta: {(loss - expected).abs().item():.3g}, gradient max: {max((a-b).abs().max().item() for a,b in gradients):.3g}"
        )

        del upstream.sample_t_r  # Use the upstream sampler with its fixed 4.25 guidance.
        exp = Exp()
        for steps in (1, 5):
            exp.sample_cfg.steps = steps
            torch.manual_seed(17)
            expected = upstream.sample_each_class(reference, 1, sample_steps=steps, device="cpu")
            actual = exp.sample_images(model.eval(), labels, torch.Generator().manual_seed(17), {}, None)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
            print(f"{steps}-step image max: {(actual - expected).abs().max().item():.3g}")


def test_independent_upstream_training_and_raw_weights(tmp_path):
    upstream_dit = pytest.importorskip("models.dit").MFDiT
    upstream_flow = pytest.importorskip("meanflow").MeanFlow(channels=3, num_classes=10, cfg_scale=[1, 7.5])
    exp = Exp(output_root=str(tmp_path))
    cfg = Exp.ModelCfg(reference=True, width=32, depth=2, heads=4, patch=4)
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            ref = upstream_dit(in_channels=3, dim=32, depth=2, num_heads=4, patch_size=4, num_classes=10, max_cfg=7.5)
            torch.manual_seed(42)
            actual = cfg.build_model(10, torch.device("cpu"))
            torch.testing.assert_close(actual.state_dict(), ref.state_dict(), rtol=0, atol=1e-7)
            # Activate both heads and all attention gates so the test exercises their gradients immediately.
            for layer in (
                ref.final_layer_u.linear,
                ref.final_layer_v.linear,
                *(b.adaLN_modulation[-1] for b in ref.blocks),
            ):
                nn.init.normal_(layer.weight, std=0.02)
            actual.load_state_dict(ref.state_dict(), strict=True)
            optim = exp.train_cfg.build_optimizer(actual)
            upstream_optim = torch.optim.AdamW(ref.parameters(), lr=1e-4, weight_decay=0)
            raw = torch.rand(8, 3, 32, 32)
            labels = torch.arange(8)
            for step in range(3):
                np.random.seed(17 + step)
                torch.manual_seed(17 + step)
                expected, _ = upstream_flow.loss(ref, raw, labels)
                np.random.seed(17 + step)
                torch.manual_seed(17 + step)
                observed = imf_loss(actual, raw * 2 - 1, labels, class_dropout=0.1)
                torch.testing.assert_close(observed, expected, atol=1e-6, rtol=0)
                for net, optimizer, loss in ((ref, upstream_optim, expected), (actual, optim, observed)):
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    optimizer.step()
                grad_max, param_max = 0.0, 0.0
                for name, param in actual.named_parameters():
                    peer = ref.get_parameter(name)
                    grad_max = max(grad_max, (param.grad - peer.grad).abs().max().item())
                    param_max = max(param_max, (param.detach() - peer.detach()).abs().max().item())
                print(
                    f"step {step + 1}: loss delta {abs((observed - expected).item()):.3g}, gradient {grad_max:.3g}, weight {param_max:.3g}"
                )
                assert grad_max < 1e-5 and param_max < 1e-5

            path = tmp_path / "reference.pt"
            torch.save(ref.state_dict(), path)
            exp.sample_cfg.upstream_weights = str(path)
            recipe, weights, _ = exp.sample_state(tmp_path)
            restored = Exp.ModelCfg(**recipe["model_cfg"]).build_model(10, torch.device("cpu")).eval()
            restored.load_state_dict(weights)
            for steps in (1, 5):
                torch.manual_seed(17)
                expected = upstream_flow.sample_each_class(ref, 1, sample_steps=steps, device="cpu")
                exp.sample_cfg.steps = steps
                observed = exp.sample_images(
                    restored, torch.arange(10), torch.Generator().manual_seed(17), recipe, None
                )
                torch.testing.assert_close(observed, expected, atol=1e-6, rtol=0)
                print(f"{steps}-step independent image max: {(observed - expected).abs().max().item():.3g}")
    finally:
        np.random.set_state(numpy_state)
