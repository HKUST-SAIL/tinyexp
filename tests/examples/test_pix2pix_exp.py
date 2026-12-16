"""Offline pix2pix regression tests and optional comparisons against the pinned upstream checkout."""

import hashlib
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tinyexp.examples.image_generation import pix2pix_exp as pix


@pytest.fixture(autouse=True)
def single_threaded_cpu():
    threads, python_rng = torch.get_num_threads(), random.getstate()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)
        random.setstate(python_rng)


def test_facades_direction_and_shared_geometry(tmp_path):
    # The halves have identical geometry, but store the signal in different RGB channels.
    pixels = np.random.default_rng(13).integers(0, 256, (256, 256), dtype=np.uint8)
    photo = np.zeros((256, 256, 3), dtype=np.uint8)
    photo[:, :, 0] = pixels
    pair = Image.fromarray(np.concatenate((photo, photo[:, :, ::-1]), axis=1))
    for split in ("train", "test"):
        (tmp_path / split).mkdir()
        pair.save(tmp_path / split / "1.png")
        label, target = pix.Facades(str(tmp_path), training=split == "train")[0]
        torch.testing.assert_close(label[2], target[0], rtol=0, atol=0)
        assert label[2].std() > 0.1 and torch.all(label[:2] == -1) and torch.all(target[1:] == -1)


def test_nested_pairs_are_not_silently_omitted(tmp_path):
    directory = tmp_path / "train"
    (directory / "a").mkdir(parents=True)
    names = ["a.jpg", "a/b.ppm", "c.BMP", "d.tiff"]
    for name in names:
        Image.new("RGB", (512, 256)).save(directory / name)
    pairs = pix.Facades(str(tmp_path), training=True)
    assert pairs.paths == [directory / name for name in names]


def test_resume_detects_replaced_file_even_at_same_batch_count(tmp_path):
    directory = tmp_path / "facades/train"
    directory.mkdir(parents=True)
    pair = directory / "1.png"
    Image.new("RGB", (512, 256)).save(pair)
    exp = pix.Exp(output_root=str(tmp_path), exp_name="trained")
    exp.dataloader_cfg.data_root = str(directory.parent)
    exp.dataloader_cfg.batch_size = 3
    exp.run()
    pair.rename(directory / "2.png")
    exp.exp_name = "changed"
    exp.resume_from = str(tmp_path / "trained/last.ckpt")
    exp.train_cfg.epochs = 2
    with pytest.raises(ValueError, match="Training file list"):
        exp.run()
    assert not (tmp_path / "changed/last.ckpt").exists()

    legacy = exp.checkpoint_cfg.load_checkpoint(exp.resume_from, map_location="cpu")
    del legacy["extra_state"]["train_files"]
    exp.resume_from = str(tmp_path / "legacy.ckpt")
    torch.save(legacy, exp.resume_from)
    (directory / "2.png").rename(pair)
    (directory / "nested").mkdir()
    shutil.copyfile(pair, directory / "nested/3.png")
    with pytest.raises(ValueError, match="Training file list"):
        exp.run()  # The old loader omitted nested files; batch count alone cannot detect this.


@pytest.mark.parametrize(("field", "value"), [("lr", math.inf), ("lambda_l1", math.nan), ("lambda_l1", -1.0)])
def test_invalid_objective_does_not_save_a_checkpoint(tmp_path, field, value):
    exp = pix.Exp(output_root=str(tmp_path), exp_name="invalid")
    setattr(exp.train_cfg, field, value)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        exp.run()
    assert not (tmp_path / "invalid/last.ckpt").exists()


def test_alternating_updates_against_offline_reference():
    # Golden values from 2a7afba's Pix2PixModel.optimize_parameters, using these 1x1 layers
    # to isolate D/G ordering, detach, the weighted L1 term and Adam without downloads or random masks.
    g = torch.nn.Conv2d(1, 1, 1, bias=False).double()
    d = torch.nn.Conv2d(2, 1, 1, bias=False).double()
    with torch.no_grad():
        g.weight.fill_(0.5)
        d.weight.copy_(torch.tensor([0.0, 1.0]).reshape_as(d.weight))
    cfg = pix.Exp.TrainCfg(lr=0.1, lambda_l1=3.0)
    opt_g, opt_d = cfg.build_optimizer(g), cfg.build_optimizer(d)
    for src, expected in [
        (1.0, [0.5333821488922222, 0.75, 0.5759394198788436, 0.9740769841801067]),
        (-0.5, [0.7537501837681566, 1.350000000570786, 0.5650706689578949, 0.6302581911425008]),
    ]:
        labels = torch.full((1, 1, 1, 1), src, dtype=torch.float64)
        losses = pix.train_step(g, d, opt_g, opt_d, labels, torch.full_like(labels, 0.25), cfg.lambda_l1)
        assert losses.tolist() == pytest.approx(expected, abs=1e-12, rel=0)
    assert g.weight.item() == pytest.approx(0.30853846741544827, abs=1e-12, rel=0)
    assert d.weight.flatten().tolist() == pytest.approx([-0.13781474590318762, 0.9332478644459298], abs=1e-12, rel=0)


def run_cli(*overrides):
    subprocess.run(  # noqa: S603
        [sys.executable, "-m", "tinyexp.examples.image_generation.pix2pix_exp", *overrides],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
        timeout=90,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )


def assert_training_states_equal(resumed, full):
    for key in ("model_state_dict", "optimizer_state_dict"):
        torch.testing.assert_close(resumed[key], full[key], atol=0, rtol=0)
    for key in ("discriminator", "optimizer_d"):
        torch.testing.assert_close(resumed["extra_state"][key], full["extra_state"][key], atol=0, rtol=0)


def test_resume_and_standalone_edit(tmp_path):
    exp = pix.Exp(output_root=str(tmp_path), exp_name="split")
    exp.model_cfg.base_channels = 4
    exp.dataloader_cfg.batch_size = 2
    exp.train_cfg.constant_epochs = 1
    exp.run()
    checkpoint_path = tmp_path / "split/last.ckpt"
    exp.resume_from = str(checkpoint_path)
    exp.train_cfg.epochs = 2
    exp.run()
    split = exp.checkpoint_cfg.load_checkpoint(str(checkpoint_path), map_location="cpu")
    exp.exp_name, exp.resume_from = "continuous", ""
    exp.run()
    full = exp.checkpoint_cfg.load_checkpoint(str(tmp_path / "continuous/last.ckpt"), map_location="cpu")
    assert split["global_step"] == full["global_step"] == 4
    assert split["epoch"] == full["epoch"] == 1
    assert_training_states_equal(split, full)

    exp.mode = "edit"
    exp.run()
    images = tmp_path / "continuous"
    with Image.open(images / "comparison.png") as comparison:
        assert comparison.size == (768, 256)
    original = (images / "edited.png").read_bytes()
    run_cli("mode=edit", f"output_root={tmp_path}", "exp_name=reloaded", f"resume_from={checkpoint_path}")
    assert (tmp_path / "reloaded/edited.png").read_bytes() == original
    # Same generator and source through the two public edit paths, without a paired dataset on disk.
    label, _ = pix.Facades("", training=False)[0]
    pixels = ((label + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    Image.fromarray(pixels).save(tmp_path / "label.png")
    exp.edit_cfg.label_path = str(tmp_path / "label.png")
    exp.edit_cfg.generator_path = str(tmp_path / "generator.pth")
    torch.save(split["model_state_dict"], exp.edit_cfg.generator_path)
    exp.dataloader_cfg.data_root = str(tmp_path / "does-not-exist")
    exp.run()
    assert (images / "edited.png").read_bytes() == original
    with Image.open(images / "comparison.png") as comparison:
        assert comparison.size == (512, 256)


def test_resume_inside_decay_in_a_fresh_process(tmp_path, monkeypatch):
    exp = pix.Exp(output_root=str(tmp_path), exp_name="continuous")
    exp.model_cfg.base_channels = 4
    exp.dataloader_cfg.batch_size = 3  # Four samples: the final batch has one pair.
    exp.train_cfg.constant_epochs, exp.train_cfg.epochs = 1, 4
    midway = tmp_path / "after-epoch-2.ckpt"
    save = exp.checkpoint_cfg.save_checkpoint

    def save_and_keep_midway(**kwargs):
        path = save(**kwargs)
        if kwargs["epoch"] == 1:
            shutil.copyfile(path, midway)
        return path

    monkeypatch.setattr(exp.checkpoint_cfg, "save_checkpoint", save_and_keep_midway)
    exp.run()
    run_cli(
        f"output_root={tmp_path}",
        "exp_name=resumed",
        f"resume_from={midway}",
        "model_cfg.base_channels=4",
        "dataloader_cfg.batch_size=3",
        "train_cfg.constant_epochs=1",
        "train_cfg.epochs=4",
    )
    full, resumed = [
        exp.checkpoint_cfg.load_checkpoint(str(tmp_path / name / "last.ckpt"), map_location="cpu")
        for name in ("continuous", "resumed")
    ]
    assert full["epoch"] == resumed["epoch"] == 3 and full["global_step"] == resumed["global_step"] == 8
    assert_training_states_equal(resumed, full)
    rng, reference_rng = resumed["extra_state"]["rng_state"], full["extra_state"]["rng_state"]
    assert rng["python"] == reference_rng["python"] and torch.equal(rng["torch"], reference_rng["torch"])
    exp.exp_name, exp.resume_from = "invalid", str(midway)
    for epochs, error in [(1, "completed 2 epochs"), (5, "same schedule after decay")]:
        exp.train_cfg.epochs = epochs
        with pytest.raises(ValueError, match=error):
            exp.run()
    assert not (tmp_path / "invalid/last.ckpt").exists()


@pytest.fixture
def upstream(monkeypatch):
    checkout = os.environ.get("PIX2PIX_UPSTREAM")
    if not checkout:
        pytest.skip("Set PIX2PIX_UPSTREAM to a checkout of junyanz/pytorch-CycleGAN-and-pix2pix at 2a7afba")
    monkeypatch.syspath_prepend(checkout)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    # These modules all come from the upstream checkout, even when data/ exists locally.
    # isort: off
    from data import create_dataset
    from data.aligned_dataset import AlignedDataset
    from models import networks
    from models.pix2pix_model import Pix2PixModel
    from util.util import tensor2im

    # isort: on

    return SimpleNamespace(
        loader=create_dataset, dataset=AlignedDataset, model=Pix2PixModel, networks=networks, tensor2im=tensor2im
    )


def reference_options(root, training):
    return SimpleNamespace(
        dataroot=str(root),
        phase="train" if training else "test",
        direction="BtoA",
        input_nc=3,
        output_nc=3,
        max_dataset_size=float("inf"),
        preprocess="resize_and_crop",
        load_size=286 if training else 256,
        crop_size=256,
        no_flip=not training,
    )


def training_pairs(tmp_path, count):
    if count == 400:
        if not os.environ.get("FACADES_ROOT"):
            pytest.skip("Set FACADES_ROOT to compare a complete Facades training epoch")
        root = Path(os.environ["FACADES_ROOT"])
        assert pix.Facades(str(root), training=True).paths == sorted(root / "train" / f"{i}.jpg" for i in range(1, 401))
        return root
    root = tmp_path / "facades"
    (root / "train").mkdir(parents=True)
    for index in range(1, count + 1):
        if os.environ.get("FACADES_ROOT"):
            (root / f"train/{index}.jpg").symlink_to(Path(os.environ["FACADES_ROOT"]).resolve() / f"train/{index}.jpg")
        else:
            rng = np.random.default_rng(index)
            Image.fromarray(rng.integers(0, 256, (256, 512, 3), dtype=np.uint8)).save(root / f"train/{index}.png")
    return root


def tensor_digest(tensors):
    """Keep exact per-step comparisons without retaining an epoch of activations or gradients."""
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(f"{tensor.shape}:{tensor.dtype};".encode())
        digest.update(memoryview(tensor.detach().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def test_all_200_learning_rates_match_upstream(upstream):
    cfg = pix.Exp.TrainCfg(epochs=200)
    optimizer = cfg.build_optimizer(torch.nn.Linear(1, 1))
    options = SimpleNamespace(lr_policy="linear", epoch_count=1, n_epochs=100, n_epochs_decay=100)
    scheduler = upstream.networks.get_scheduler(optimizer, options)
    for epoch in range(200):
        assert cfg.learning_rate(epoch) == optimizer.param_groups[0]["lr"], epoch
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == 0


@pytest.mark.parametrize(
    ("count", "width", "batch_size", "epochs"),
    [
        pytest.param(2, 8, 1, 3, id="six-updates"),
        pytest.param(1, 64, 1, 1, id="original-width"),
        pytest.param(400, 8, 3, 1, id="complete-facades-epoch"),
    ],
)
def test_training_matches_upstream(upstream, tmp_path, monkeypatch, count, width, batch_size, epochs):
    root = training_pairs(tmp_path, count)
    exp = pix.Exp(output_root=str(tmp_path), exp_name="parity")
    exp.dataloader_cfg.data_root = str(root)
    exp.dataloader_cfg.batch_size = batch_size
    exp.model_cfg.base_channels = width
    exp.train_cfg.constant_epochs, exp.train_cfg.epochs = 1, epochs
    trace = []
    step = pix.train_step

    def capture(g, d, opt_g, opt_d, labels, photos, lambda_l1):
        losses = step(g, d, opt_g, opt_d, labels, photos, lambda_l1)
        gradients = [tensor_digest(p.grad for p in model.parameters()) for model in (g, d)]
        trace.append((tensor_digest((labels, photos)), opt_g.param_groups[0]["lr"], losses, gradients))
        return losses

    monkeypatch.setattr(pix, "train_step", capture)
    exp.run()
    ckpt = torch.load(tmp_path / "parity/last.ckpt", map_location="cpu", mmap=True, weights_only=False)
    random.seed(exp.train_cfg.seed)
    torch.manual_seed(exp.train_cfg.seed)
    opt = reference_options(root, training=True)
    vars(opt).update(
        isTrain=True,
        device=torch.device("cpu"),
        name="ref",
        checkpoints_dir=str(tmp_path),
        dataset_mode="aligned",
        batch_size=batch_size,
        num_threads=0,
        serial_batches=False,
        ngf=width,
        ndf=width,
        netG="unet_256",
        netD="basic",
        n_layers_D=3,
        norm="batch",
        no_dropout=False,
        init_type="normal",
        init_gain=0.02,
        gan_mode="vanilla",
        lambda_L1=100.0,
        lr=0.0002,
        beta1=0.5,
        lr_policy="linear",
        epoch_count=1,
        n_epochs=1,
        n_epochs_decay=epochs - 1,
        continue_train=False,
        verbose=False,
    )
    loader = upstream.loader(opt)
    reference = upstream.model(opt)
    reference.setup(opt)
    i = 0
    for epoch in range(epochs):
        for batch in loader:
            inputs, lr, losses, gradients = trace[i]
            reference.set_input(batch)
            assert inputs == tensor_digest((reference.real_A, reference.real_B)), f"B-to-A inputs at step {i + 1}"
            assert reference.optimizer_G.param_groups[0]["lr"] == reference.optimizer_D.param_groups[0]["lr"] == lr
            reference.optimize_parameters()
            expected = torch.stack([getattr(reference, f"loss_{name}") for name in reference.loss_names])
            torch.testing.assert_close(losses, expected, rtol=0, atol=0)
            for model, digest in zip((reference.netG, reference.netD), gradients):
                assert (
                    tensor_digest(p.grad for p in model.parameters()) == digest
                ), f"{type(model).__name__} gradients at step {i + 1}"
            i += 1
        # TinyExp stores the last LR used and computes the next LR at epoch entry.
        if epoch + 1 < epochs:
            for scheduler in reference.schedulers:
                scheduler.step()
    assert i == ckpt["global_step"] == epochs * math.ceil(count / batch_size)
    extra = ckpt["extra_state"]
    torch.testing.assert_close(ckpt["model_state_dict"], reference.netG.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(extra["discriminator"], reference.netD.state_dict(), rtol=0, atol=0)
    for saved, optimizer in (
        (ckpt["optimizer_state_dict"], reference.optimizer_G),
        (extra["optimizer_d"], reference.optimizer_D),
    ):
        expected = optimizer.state_dict()
        # Upstream's LambdaLR adds this scheduler-only key; TinyExp computes the same LR at epoch entry.
        expected["param_groups"][0].pop("initial_lr")
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_published_generator_on_facades(upstream, tmp_path):
    root, weights_path = os.environ.get("FACADES_ROOT"), os.environ.get("FACADES_GENERATOR")
    if not root or not weights_path:
        pytest.skip("Set FACADES_ROOT and FACADES_GENERATOR to the Facades dataset and released generator weights")
    digest = hashlib.sha256()
    with open(weights_path, "rb") as weights_file:
        for chunk in iter(lambda: weights_file.read(1024 * 1024), b""):
            digest.update(chunk)
    assert (
        digest.hexdigest() == "f0f0d1cc1400b5d38f1f712ded5e90e438ffe03ceb6289374ec2dcfa146e05a6"
    ), "Not the released Facades weights"
    pairs = pix.Facades(root, training=False)
    reference_pairs = upstream.dataset(reference_options(root, training=False))
    assert pairs.paths == sorted(Path(root) / "test" / f"{i}.jpg" for i in range(1, 107))
    assert len(pairs) == len(reference_pairs) == 106
    ours = pix.Generator(64).eval()
    reference = upstream.networks.UnetGenerator(3, 3, 8, 64, use_dropout=True).eval()
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    ours.load_state_dict(weights)
    reference.load_state_dict(weights)
    del weights
    exp = pix.Exp(output_root=str(tmp_path), exp_name="released", mode="edit")
    exp.dataloader_cfg.data_root, exp.edit_cfg.generator_path = root, weights_path
    exp.run()
    for index in range(len(pairs)):
        label, photo = pairs[index]
        batch = reference_pairs[index]
        torch.testing.assert_close(label, batch["B"], rtol=0, atol=0)
        torch.testing.assert_close(photo, batch["A"], rtol=0, atol=0)
        expected = reference(batch["B"][None])
        torch.testing.assert_close(ours(label[None]), expected, rtol=0, atol=0)
        if index == 0:
            expected_pixels = upstream.tensor2im(expected)
            with Image.open(tmp_path / "released/edited.png") as img:
                np.testing.assert_array_equal(np.array(img), expected_pixels)
            panels = [upstream.tensor2im(batch["B"][None]), expected_pixels, upstream.tensor2im(batch["A"][None])]
            with Image.open(tmp_path / "released/comparison.png") as img:
                np.testing.assert_array_equal(np.array(img), np.concatenate(panels, axis=1))
