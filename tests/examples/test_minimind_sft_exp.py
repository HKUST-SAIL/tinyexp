"""Regression tests for MiniMind's epoch ordering and one-based cosine schedule."""

import pytest
import torch

from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp


def test_dataloader_preserves_epoch_order_when_resuming() -> None:
    dataset = range(5)
    cfg = Exp.DataloaderCfg(train_batch_size_per_device=2)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42)).tolist()
    expected = [order[:2], order[2:4], order[4:]]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        batches = list(cfg.build_train_dataloader(dataset).batch_sampler)
        torch.manual_seed(42)
        resumed_batches = list(cfg.build_train_dataloader(dataset, skip_batches=1).batch_sampler)
    assert batches == expected
    assert resumed_batches == expected[1:]


def test_learning_rate_uses_one_based_steps_and_ten_percent_floor() -> None:
    cfg = Exp.OptimizerCfg(lr=1e-5)
    assert [cfg.lr_at_step(step, 4) for step in range(1, 5)] == pytest.approx(
        [8.681980515e-6, 5.5e-6, 2.318019485e-6, 1e-6], abs=1e-14
    )
