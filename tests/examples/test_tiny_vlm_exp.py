"""Check TinyVLM's supervision, causal decoding and checkpoint evaluation on CPU."""

import pytest
import torch

from tinyexp.examples.vision_language.clip_exp import draw_batch, tokenize
from tinyexp.examples.vision_language.tiny_vlm_exp import (
    EOS,
    PAD,
    PROMPTS,
    WORDS,
    Exp,
    TinyVLM,
    answer_loss,
    answers,
    generate,
)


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


def test_loss_scores_only_answer_words_and_eos_and_trains_vision():
    model = TinyVLM(width=16, heads=2, layers=1)
    pairs = tokenize(["blue circle"])
    image = draw_batch(pairs, torch.Generator().manual_seed(42))
    loss = answer_loss(model, image, PROMPTS[None], answers(pairs))
    # Score each correct next word in isolation, without padding or any future words.
    costs = []
    for prompt, answer in zip(PROMPTS, ("blue", "circle", "blue circle")):
        prefix = prompt[None, None]
        for word in [*answer.split(), "<eos>"]:
            token = WORDS.index(word)
            costs.append(-model(image, prefix)[0, 0, -1].log_softmax(-1)[token])
            prefix = torch.cat([prefix, torch.tensor([[[token]]])], dim=-1)
    torch.testing.assert_close(loss, torch.stack(costs).mean())
    loss.backward()
    assert model.vision[0].weight.grad.abs().sum() > 0
    assert model.projector.weight.grad.abs().sum() > 0


def test_generation_feeds_back_predictions_and_stops_each_answer_at_eos():
    blue, circle = WORDS.index("blue"), WORDS.index("circle")

    def decoder(images, text):
        step = text.size(-1) - PROMPTS.size(-1)
        if step == 1:
            assert text[0, :, -1].tolist() == [blue, circle, blue]
        next_words = [[blue, circle, blue], [EOS, EOS, circle], [blue, circle, EOS]][step]
        logits = torch.zeros(1, 3, 1, len(WORDS))
        logits[0, torch.arange(3), 0, next_words] = 1
        return logits

    result = generate(decoder, None, PROMPTS[None])
    assert result.tolist() == [[[blue, EOS, PAD], [circle, EOS, PAD], [blue, circle, EOS]]]


def test_eval_restores_custom_model_and_reproduces_predictions(tmp_path):
    train = Exp(output_root=str(tmp_path), exp_name="train")
    train.model_cfg = Exp.ModelCfg(width=16, heads=2, layers=1)
    train.train_cfg.steps = 2
    train.run()
    checkpoint = str(tmp_path / "train" / "last.ckpt")
    Exp(mode="eval", output_root=str(tmp_path), exp_name="eval", seed=99, resume_from=checkpoint).run()
    assert (tmp_path / "train" / "predictions.png").read_bytes() == (tmp_path / "eval" / "predictions.png").read_bytes()
