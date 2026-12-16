"""Check frozen weights, adapter checkpoint round-trip, and LoRA merging on CPU."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from tinyexp.examples.language_models.minimind.minimind_lora_exp import Exp, apply_lora, merged_lora_state


def test_lora_updates_only_adapters_and_merges_after_reload(tmp_path: Path) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        model = deepcopy(base)
        apply_lora(model, rank=2, alpha=1.0)
        inputs = torch.randn(3, 4)
    torch.testing.assert_close(model(inputs), base(inputs), rtol=0, atol=0)

    optimizer = Exp.OptimizerCfg().build_optimizer(model)
    model(inputs).square().mean().backward()
    optimizer.step()
    assert model[0].lora.B.weight.count_nonzero()
    for name, value in base.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)

    cfg = Exp.CheckpointCfg()
    path = cfg.save_checkpoint(run_dir=str(tmp_path), name=cfg.last_ckpt_name, model=model, optimizer=optimizer)
    restored = deepcopy(base)
    apply_lora(restored, rank=2, alpha=None)
    checkpoint = cfg.load_checkpoint(path, model=restored, map_location="cpu")
    assert set(checkpoint["extra_state"]["adapter_state_dict"]) == {
        "0.lora.A.weight",
        "0.lora.B.weight",
        "0.lora.scaling",
    }
    assert "model_state_dict" not in checkpoint
    torch.testing.assert_close(restored(inputs), model(inputs), rtol=0, atol=0)
    base.load_state_dict(merged_lora_state(restored))
    torch.testing.assert_close(base(inputs), restored(inputs))
