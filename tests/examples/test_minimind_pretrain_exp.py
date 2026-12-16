"""Offline MiniMind pretraining checks with the bundled tokenizer and a small CPU model."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from tinyexp.examples.language_models.minimind.minimind_pretrain_exp import Exp, evaluate
from tinyexp.examples.language_models.minimind.minimind_sft_exp import Exp as SFTExp
from tinyexp.examples.language_models.minimind.minimind_sft_exp import backward_batch
from tinyexp.tiny_engine.accelerator import CPUAccelerator


def test_pretrain_labels_and_truncation(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    pytest.importorskip("transformers")
    tokenizer = Exp.ModelCfg().build_tokenizer()
    path = tmp_path / "train.jsonl"
    path.write_text('{"text":"A"}\n{"text":"The quick brown fox jumps over the lazy dog."}\n', encoding="utf-8")
    dataset = Exp.DataloaderCfg(data_path=str(path), max_seq_len=6).build_train_dataset(tokenizer)
    ids, labels = dataset[0]
    expected = [tokenizer.bos_token_id, *tokenizer("A", add_special_tokens=False).input_ids, tokenizer.eos_token_id]
    assert ids.tolist() == expected + [tokenizer.pad_token_id] * (6 - len(expected))
    assert labels.tolist() == expected + [-100] * (6 - len(expected))
    ids, labels = dataset[1]
    assert labels.tolist() == ids.tolist()
    assert len(ids) == 6 and labels[-1] == tokenizer.eos_token_id


def test_accumulation_eval_and_sft_handoff(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from tinyexp.examples.language_models.minimind import model as mm

    config = mm.MiniMindConfig(hidden_size=32, num_hidden_layers=1, vocab_size=16, max_position_embeddings=16)
    monkeypatch.setattr(mm, "MiniMindConfig", lambda **kwargs: config)
    model = Exp.ModelCfg().build_model()
    ids = torch.tensor([[1, 3, 2, 0, 0], [1, 4, 5, 6, 2], [1, 7, 2, 0, 0]])
    labels = ids.masked_fill(ids == 0, -100)
    loader = DataLoader(TensorDataset(ids, labels), batch_size=2)
    logits = model(ids).logits
    expected = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 16), labels[:, 1:].reshape(-1))
    expected.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    loss, count = backward_batch(model, list(loader), CPUAccelerator())
    assert count == 8
    torch.testing.assert_close(loss, expected)
    for param, grad in zip(model.parameters(), grads):
        torch.testing.assert_close(param.grad, grad)
    score, count = evaluate(model, loader)
    assert count == 8 and score == pytest.approx(expected.item())
    Exp.OptimizerCfg().build_optimizer(model).step()
    path = Exp.CheckpointCfg().save_checkpoint(run_dir=str(tmp_path), name="last.ckpt", model=model)
    loaded = SFTExp.ModelCfg(pretrain_path=path).build_model()
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), atol=0, rtol=0)


def test_resume_mid_epoch_with_partial_accumulation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class ToyLM(torch.nn.Embedding):
        def forward(self, tokens, labels):
            logits = super().forward(tokens[:, 0])
            return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits, labels[:, 1]))

    exp = Exp(output_root=str(tmp_path), exp_name="full")
    exp.dataloader_cfg.train_batch_size_per_device = 2
    exp.train_cfg = Exp.TrainCfg(epochs=1, accumulation_steps=2, save_interval=1)
    ids = torch.arange(10).view(5, 2)
    monkeypatch.setattr(exp.dataloader_cfg, "build_train_dataset", lambda tokenizer: TensorDataset(ids, ids))
    monkeypatch.setattr(exp.model_cfg, "build_tokenizer", lambda: None)
    monkeypatch.setattr(exp.model_cfg, "build_model", lambda: ToyLM(10, 10))
    monkeypatch.setattr(exp.accelerator_cfg, "build_accelerator", CPUAccelerator)
    monkeypatch.setattr(CPUAccelerator, "clip_grad_norm_", staticmethod(torch.nn.utils.clip_grad_norm_), raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu")
    save = exp.checkpoint_cfg.save_checkpoint

    def save_step(**kwargs):
        kwargs["name"] = f"step{kwargs['global_step']}.ckpt"
        return save(**kwargs)

    monkeypatch.setattr(exp.checkpoint_cfg, "save_checkpoint", save_step)
    exp.run()
    exp.exp_name = "resumed"
    exp.resume_from = str(tmp_path / "full" / "step1.ckpt")
    exp.run()
    full, resumed = [
        exp.checkpoint_cfg.load_checkpoint(str(tmp_path / name / "step2.ckpt")) for name in ("full", "resumed")
    ]
    for key in ("model_state_dict", "optimizer_state_dict"):
        torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
