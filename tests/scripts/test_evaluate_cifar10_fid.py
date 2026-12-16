import sys
from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_cifar10_fid as evaluation


@pytest.mark.parametrize(
    "preset, steps, guidance",
    [("ddpm", 1000, 3.0), ("flow_matching", 32, 3.0), ("imf-1", 1, 4.25), ("imf-5", 5, 4.25)],
)
def test_fid_sampling_protocol(tmp_path, monkeypatch, preset, steps, guidance):
    exp = evaluation.PRESETS[preset]
    recipe = {
        "dataset": "cifar10",
        "class_names": list(range(10)),
        "model_cfg": {},
        "diffusion_cfg": {"noise_steps": 1000},
    }
    path = tmp_path / "last.ckpt"
    torch.save({"extra_state": {exp.method: recipe, "ema_state_dict": {"weight": torch.ones(1, 1)}}}, path)
    monkeypatch.setattr(exp.ModelCfg, "build_model", lambda self, classes, device: torch.nn.Linear(1, 1, bias=False))

    def sample(self, model, labels, generator, recipe, logger):
        assert not model.training and model.weight.item() == 1.0
        assert self.sample_cfg.cfg_scale == guidance
        assert (recipe["diffusion_cfg"]["noise_steps"] if preset == "ddpm" else self.sample_cfg.steps) == steps
        assert labels.bincount().tolist() == [5] * 10
        assert generator.initial_seed() == 42
        images = torch.rand(50, 3, 32, 32, generator=generator)
        images[0, :, 0, 0] = torch.tensor([0.0, 0.5, 1.0])
        return images

    def compute_fid(gen, **kwargs):
        assert kwargs["mode"] == "clean"
        assert kwargs["dataset_name"] == "cifar10" and kwargs["dataset_res"] == 32
        assert kwargs["dataset_split"] == "train"
        assert kwargs["num_gen"] == 50_000 and kwargs["batch_size"] == 50
        first = gen(None)
        assert first.dtype == torch.uint8 and first[0, :, 0, 0].tolist() == [0, 128, 255]
        assert not torch.equal(first, gen(None))
        return first

    monkeypatch.setattr(exp, "sample_images", sample)
    monkeypatch.setitem(sys.modules, "cleanfid", SimpleNamespace(fid=SimpleNamespace(compute_fid=compute_fid)))
    first = evaluation.evaluate(preset, path, torch.device("cpu"))
    assert torch.equal(first, evaluation.evaluate(preset, path, torch.device("cpu")))


def test_rejects_shape_checkpoint_before_feature_extraction(tmp_path, monkeypatch):
    path = tmp_path / "last.ckpt"
    torch.save({"extra_state": {"ddpm": {"dataset": "imagenet_smoke"}, "ema_state_dict": {}}}, path)
    monkeypatch.setitem(sys.modules, "cleanfid", SimpleNamespace(fid=None))
    with pytest.raises(ValueError, match="CIFAR-10"):
        evaluation.evaluate("ddpm", path, torch.device("cpu"))


def test_missing_optional_dependency_points_to_setup(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cleanfid", None)
    with pytest.raises(SystemExit, match="docs/experiments/image-generation/sampling.md#optional-fid-50k"):
        evaluation.evaluate("ddpm", tmp_path / "ddpm-ema.ckpt", torch.device("cpu"))
