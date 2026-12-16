"""Check the independent linear CFM path and the forward Euler sampler on CPU."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from tinyexp.examples.image_generation.flow_matching_exp import IMAGE_SIZE, Exp, euler_sample, flow_training_batch


def test_training_batch_matches_linear_path() -> None:
    images = torch.linspace(-1, 1, 2 * 3 * 4 * 4).reshape(2, 3, 4, 4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        noise = torch.randn_like(images)
        torch.manual_seed(17)
        inputs, times, velocity = flow_training_batch(images)
    assert times.shape == (2,) and times[0] != times[1]
    assert ((times >= 0) & (times < 1)).all()
    t = times[:, None, None, None]
    torch.testing.assert_close(inputs, (1 - t) * noise + t * images)
    torch.testing.assert_close(velocity, images - noise)


@pytest.mark.parametrize(("steps", "scale"), [(1, 1.0), (4, 0.0), (4, 1.0), (4, 3.0)])
def test_euler_integrates_guided_constant_velocity(steps: int, scale: float) -> None:
    class ConstantField(nn.Module):
        null_class = 2

        def forward(self, x, t, labels):
            times.append(t.clone())
            speed = torch.where(labels == self.null_class, 0.0, (1 + labels) / 8)
            return speed[:, None, None, None].expand_as(x)

    labels = torch.tensor([0, 1])
    noise = torch.randn((2, 3, IMAGE_SIZE, IMAGE_SIZE), generator=torch.Generator().manual_seed(42))
    times = []
    samples = euler_sample(ConstantField(), labels, steps, scale, torch.Generator().manual_seed(42))
    speed = scale * (1 + labels[:, None, None, None]) / 8
    torch.testing.assert_close(samples, ((noise + speed).clamp(-1, 1) + 1) / 2)
    calls = 1 if scale in (0, 1) else 2
    expected_times = (torch.arange(steps) / steps).repeat_interleave(calls)
    torch.testing.assert_close(torch.stack(times), expected_times[:, None].expand(-1, len(labels)))


def test_upstream_parity() -> None:
    matcher = pytest.importorskip("torchcfm.conditional_flow_matching").ConditionalFlowMatcher(sigma=0)
    odeint = pytest.importorskip("torchdiffeq").odeint
    labels = torch.tensor([0, 1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Exp.ModelCfg(base_channels=8).build_model(2, torch.device("cpu"))
        reference = deepcopy(model)
        optimizers = [torch.optim.AdamW(net.parameters(), lr=3e-4) for net in (model, reference)]
        images = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE) * 2 - 1
        torch.manual_seed(17)
        x, t, v = flow_training_batch(images)
        torch.manual_seed(17)
        noise = torch.randn_like(images)
        ref_t, ref_x, ref_v = matcher.sample_location_and_conditional_flow(noise, images, t=torch.rand(len(images)))
        torch.testing.assert_close(t, ref_t, atol=0, rtol=0)
        torch.testing.assert_close(v, ref_v, atol=0, rtol=0)
        torch.testing.assert_close(x, ref_x, atol=5e-7, rtol=0)
        losses = []
        for net, opt, inputs, times, target in zip((model, reference), optimizers, (x, ref_x), (t, ref_t), (v, ref_v)):
            loss = nn.functional.mse_loss(net(inputs, times, labels), target)
            loss.backward()
            losses.append(loss.detach())
            opt.step()
        torch.testing.assert_close(*losses, atol=1e-6, rtol=0)
        grad_error = max(
            (a.grad - b.grad).abs().max().item() for a, b in zip(model.parameters(), reference.parameters())
        )
        weight_error = max(
            (a - b).detach().abs().max().item() for a, b in zip(model.parameters(), reference.parameters())
        )
        assert grad_error < 1e-5 and weight_error < 1e-5
        print(
            f"path max {(x - ref_x).abs().max():.3g}, loss delta {abs(losses[0] - losses[1]):.3g}, "
            f"gradient max {grad_error:.3g}, AdamW parameter max {weight_error:.3g}"
        )

        # Use identical updated weights to isolate the solver comparison from the optimizer comparison.
        model.eval()
        for scale in (1.0, 3.0):
            _compare_euler(odeint, model, images, labels, scale)


@torch.no_grad()
def _compare_euler(odeint, model, images, labels, scale):
    def field(time, latent):
        times = time.expand(len(labels))
        cond = model(latent, times, labels)
        if scale == 1:
            return cond
        uncond = model(latent, times, torch.full_like(labels, model.null_class))
        return uncond + scale * (cond - uncond)

    steps = 32
    start = torch.randn(images.shape, generator=torch.Generator().manual_seed(17))
    trajectory = odeint(field, start, torch.linspace(0, 1, steps + 1), method="euler")
    latents = []

    def record_input(_model, args):
        latent, _, used_labels = args
        if torch.equal(used_labels, labels):
            latents.append(latent)

    with model.register_forward_pre_hook(record_input):
        actual = euler_sample(model, labels, steps, scale, torch.Generator().manual_seed(17))
    observed = torch.stack(latents)
    torch.testing.assert_close(observed, trajectory[:-1], atol=5e-6, rtol=0)
    expected = (trajectory[-1].clamp(-1, 1) + 1) / 2
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=0)
    print(
        f"CFG {scale:g}: trajectory max {(observed - trajectory[:-1]).abs().max():.3g}, "
        f"final image max {(actual - expected).abs().max():.3g}"
    )
