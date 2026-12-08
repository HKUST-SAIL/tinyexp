"""CPU checks for DINO's training objective, teacher update, raw-image cache and k-NN vote."""

from importlib.resources import files
from shutil import copyfile
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from tinyexp.examples.self_supervised import dinov1_exp as dino
from tinyexp.tiny_engine.accelerator import CPUAccelerator


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("num_crops", [2, 4])
def test_cross_view_loss_and_stop_gradient(num_crops):
    rng = torch.Generator().manual_seed(17)
    teacher = torch.randn(2, 3, 7, generator=rng, requires_grad=True)
    student = torch.randn(num_crops, 3, 7, generator=rng, requires_grad=True)
    center = torch.randn(1, 7, generator=rng)
    loss = dino.dino_loss(student.flatten(0, 1), teacher.flatten(0, 1), center, num_crops, 0.1, 0.04)

    targets = ((teacher.detach() - center) / 0.04).softmax(-1)
    # Each global view has one target (the opposite view); each local view contributes two targets.
    expected = F.cross_entropy(student[0] / 0.1, targets[1]) + F.cross_entropy(student[1] / 0.1, targets[0])
    for local in student[2:]:
        expected += 2 * F.cross_entropy(local / 0.1, targets.mean(0))
    expected /= 2 * (num_crops - 1)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(student.grad, torch.autograd.grad(expected, student)[0])
    assert teacher.grad is None


def test_one_unlabeled_step_updates_teacher_and_center(tmp_path, monkeypatch):
    (tmp_path / "train").mkdir()
    source = files("tinyexp.examples") / "assets/imagenet_smoke/train/circle/circle.jpg"
    copyfile(source, tmp_path / "train/image.jpg")
    exp = dino.Exp(
        exp_name="dino",
        output_root=str(tmp_path),
        launcher="mp",
        accelerator_cfg=dino.Exp.AcceleratorCfg(accelerator="cpu"),
        model_cfg=dino.Exp.ModelCfg(
            image_size=32, depth=1, embed_dim=12, num_heads=2, hidden_dim=16, bottleneck_dim=8, out_dim=8
        ),
        dataloader_cfg=dino.Exp.DataloaderCfg(
            data_root=str(tmp_path), batch_size_per_device=1, num_workers=0, local_size=16, local_crops=1
        ),
        train_cfg=dino.Exp.TrainCfg(epochs=1, warmup_epochs=0, lr_per_img=0.01, teacher_momentum=0.5),
    )
    original_loss = dino.dino_loss
    teacher_means = []

    def record_logits(student, teacher, center, num_crops, *temps):
        assert (len(student), len(teacher), num_crops) == (3, 2, 3)
        assert student.requires_grad and not teacher.requires_grad
        teacher_means.append(teacher.mean(0, keepdim=True))
        return original_loss(student, teacher, center, num_crops, *temps)

    monkeypatch.setattr(dino, "dino_loss", record_logits)
    with torch.random.fork_rng(devices=[]):
        # Recreate the student's initial weight using the same seed as run().
        torch.manual_seed(exp.seed)
        initial = exp.model_cfg.build_model().last_layer.weight.detach()
        exp.run()
    ckpt = exp.checkpoint_cfg.load_checkpoint(tmp_path / "dino/last.ckpt")
    assert ckpt["global_step"] == len(teacher_means) == 1
    torch.testing.assert_close(ckpt["extra_state"]["center"], 0.1 * teacher_means[0])
    student = ckpt["model_state_dict"]["last_layer.weight"]
    assert not torch.equal(student, initial)
    torch.testing.assert_close(ckpt["extra_state"]["teacher"]["last_layer.weight"], (initial + student) / 2)


def test_cache_reuses_raw_image_bytes(tmp_path):
    source = files("tinyexp.examples") / "assets/imagenet_smoke/train/circle/circle.jpg"
    path = tmp_path / "image.jpg"
    copyfile(source, path)
    cache = {}
    loader = dino.RedisImageLoader(dino.Exp.RedisCfg())
    loader.client = SimpleNamespace(safe_get=cache.get, safe_set=cache.__setitem__)
    pixels = loader(str(path)).tobytes()
    assert list(cache.values()) == [path.read_bytes()]
    path.unlink()
    assert loader(str(path)).tobytes() == pixels


def test_knn_weights_cosine_neighbors_instead_of_counting_labels(monkeypatch):
    # For a horizontal query, the single matching vector must beat 19 larger, vertical vectors.
    train_features = torch.tensor([[0.0, 30.0]] * 20 + [[0.1, 0.0]])
    train_labels = torch.tensor([0] * 20 + [1])
    dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    dataset.targets, dataset.classes = train_labels.tolist(), ["vertical", "horizontal"]
    train = torch.utils.data.DataLoader(dataset, batch_size=4)
    val = [(torch.tensor([[0.01, 0.001], [0.0, 0.001]]), torch.tensor([1, 0]))]
    exp = dino.Exp(model_cfg=dino.Exp.ModelCfg(embed_dim=2))
    monkeypatch.setattr(
        exp, "_evaluation_inputs", lambda *args, **kwargs: (torch.nn.Identity(), exp.model_cfg, train, val)
    )
    messages = []
    exp.knn_eval(CPUAccelerator(), SimpleNamespace(info=messages.append))
    assert messages == ["Weighted 20-NN (T=0.07): top-1 100.00% (2/2; bank 21)"]
