"""Core CPU checks for next-character prediction, context and training continuity."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from tinyexp.examples.language_models.tiny_gpt_exp import CONTEXT, Exp, TinyGPT, evaluate


@pytest.fixture(autouse=True)
def cpu_threads(monkeypatch):
    threads = torch.get_num_threads()
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            yield
    finally:
        torch.set_num_threads(threads)


def test_future_characters_cannot_change_prefix_predictions():
    model = TinyGPT(vocab_size=3, width=8, heads=2, layers=2)
    logits = model(torch.tensor([[0, 1, 2, 0, 0], [0, 1, 2, 1, 1]]))
    torch.testing.assert_close(logits[0, :3], logits[1, :3])
    assert not torch.equal(logits[0, 3:], logits[1, 3:])


@torch.no_grad()
def test_playground_context_probabilities_and_attention(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("The browser parity check needs Node.js")
    safetensors = pytest.importorskip("safetensors.torch")
    alphabet = "Alice "
    models = {step: TinyGPT(len(alphabet), 64, 4, 2).eval() for step in (0, 750, 1500)}
    safetensors.save_file(
        {f"{step}.{k}": v for step, model in models.items() for k, v in model.state_dict().items()},
        tmp_path / "model.safetensors",
        metadata={"alphabet": alphabet},
    )
    source = Path(__file__).resolve().parents[2] / "docs/play"
    (tmp_path / "package.json").write_text('{"type":"module"}')
    (tmp_path / "tiny-gpt").mkdir()
    for name in ("tiny-gpt/model.js", "transformer.js"):
        shutil.copyfile(source / name, tmp_path / name)
    probe = """
        import {readFileSync} from 'node:fs';
        import {loadModel} from './tiny-gpt/model.js';
        const {predict} = loadModel(Uint8Array.from(readFileSync('model.safetensors')).buffer);
        for (const [step, context, temperature] of [[0, 1, 1], [750, 8, 0.6], [1500, 64, 2]]) {
            const text = 'Alice '.repeat(12);
            const {probabilities, heads} = predict({text, step, context, temperature});
            console.log(JSON.stringify([step, context, temperature, [...probabilities], heads.map(h => [...h])]));
        }
    """
    output = subprocess.check_output(  # noqa: S603 - fixed, local parity probe
        [node, "--input-type=module", "-e", probe], cwd=tmp_path, text=True, timeout=30
    )
    history = torch.tensor([[alphabet.index(c) for c in ("Alice " * 12)[-CONTEXT:]]])
    assert len(output.splitlines()) == 3
    for line in output.splitlines():
        step, context, temperature, probs, heads = json.loads(line)
        model = models[step]
        logits = model.next_logits(history, context)[0] / temperature
        torch.testing.assert_close(torch.tensor(probs), logits.softmax(-1))
        x = model.token(history[:, -context:]) + model.position[-context:]
        expected = []
        for block in model.blocks:
            q, k, _ = block.qkv(block.norm(x)).view(context, 3, 4, 16).permute(1, 2, 0, 3)
            expected.append(((q[:, -1:] @ k.transpose(1, 2)) / 4).softmax(-1).squeeze(1))
            x = block(x)
        torch.testing.assert_close(torch.tensor(heads, dtype=x.dtype), torch.cat(expected))


@torch.no_grad()
def test_bpc_scores_the_same_targets_at_the_same_positions():
    model = TinyGPT(vocab_size=2, width=8, heads=1, layers=1)
    train = torch.tensor([0, 1, 0, 1])
    test = torch.tensor([0] * CONTEXT + [1, 0])
    bigram, short, full = evaluate(model, train, test, short_context=8)
    # The two correct transitions have smoothed probabilities 3/4 and 2/3.
    assert bigram == pytest.approx(0.5)
    for score, length in ((short, 8), (full, CONTEXT)):
        costs = []
        for index in (CONTEXT, CONTEXT + 1):
            history = test[index - length : index].unsqueeze(0)
            logits = model(history, offset=CONTEXT - length)[0, -1]
            costs.append(-logits.softmax(-1)[test[index]].log2().item())
        assert score == pytest.approx(sum(costs) / 2)


def test_short_sample_ignores_prompt_before_last_two_characters():
    model = TinyGPT(vocab_size=3, width=8, heads=1, layers=1)
    first = Exp(prompt="aaabc").sample(model, "abc", context=2)
    second = Exp(prompt="cccbc").sample(model, "abc", context=2)
    assert first[5:] == second[5:] and len(first) > 5


def test_resume_reproduces_training_and_respects_zero_lr(tmp_path):
    def train(name, steps, resume_from="", lr=0.003):
        exp = Exp(output_root=str(tmp_path), exp_name=name, resume_from=resume_from)
        exp.model_cfg = Exp.ModelCfg(width=8, heads=2, layers=1)
        exp.train_cfg = Exp.TrainCfg(steps=steps, batch_size=2, lr=lr)
        exp.run()
        return exp.checkpoint_cfg.load_checkpoint(str(tmp_path / name / "last.ckpt"))["model_state_dict"]

    initial = train("start", 2, lr=0.001)
    checkpoint = str(tmp_path / "start" / "last.ckpt")
    direct = train("direct", 4, lr=0.001)
    resumed = train("resumed", 4, checkpoint)
    frozen = train("frozen", 4, checkpoint, lr=0.0)
    torch.testing.assert_close(resumed, direct, atol=0, rtol=0)
    torch.testing.assert_close(frozen, initial, atol=0, rtol=0)
    assert any(not torch.equal(initial[key], resumed[key]) for key in initial)
