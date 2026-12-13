import ast
import inspect
import json
import sys
from pathlib import Path

import pytest
import torch

from scripts import minimind_arithmetic as lab
from scripts.minimind_arithmetic import ArithmeticReward, grade, problems, prompt, training_data


def test_splits_partition_all_problems():
    splits = problems()
    assert splits == problems()
    assert {k: len(v) for k, v in splits.items()} == {"train": 512, "validation": 80, "test": 128}
    assert set().union(*splits.values()) == {(a, b) for a in range(10, 90) for b in range(1, 10)}


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("43", (True, True)),
        ("42", (False, True)),
        ("Answer: 43", (True, False)),
        (" 答案是 43。 ", (True, False)),
        ("43.", (True, False)),
        ("43\n", (True, False)),
        ("答案不是43。", (False, False)),
        ("\u221243", (False, False)),
        ("43%", (False, False)),
        ("\uff14\uff12或43", (False, False)),
        ("43..", (False, False)),
        ("43e0", (False, False)),
        ("43 or 45", (False, False)),
        ("043", (False, False)),
        ("-43", (False, False)),
        ("43.5", (False, False)),
        ("", (False, False)),
    ],
)
def test_numeric_credit_and_strict_format_are_separate(reply, expected):
    assert grade(reply, 43) == expected


def test_standalone_notebook_uses_the_same_grader():
    # Colab cannot import scripts/ from the wheel. Compare the function bodies without executing notebook code.
    path = Path(__file__).resolve().parents[2] / "notebooks" / "minimind_arithmetic.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells if any(s.startswith("def grade(") for s in c["source"]))
    notebook = next(
        node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "grade"
    )
    script = ast.parse(inspect.getsource(grade)).body[0]
    assert [ast.dump(node) for node in notebook.body] == [ast.dump(node) for node in script.body]


@pytest.mark.parametrize("method", ["dpo", "ppo", "grpo"])
def test_branches_share_sft_but_write_separately(tmp_path, method):
    direct = lab.build_experiment(method, tmp_path, False)
    branch = lab.build_experiment(method, tmp_path, True)
    sft = lab.build_experiment("sft", tmp_path, False)
    assert isinstance(sft.model_cfg, lab.GRPO.ModelCfg)
    assert direct.model_cfg.pretrain_path == sft.model_cfg.pretrain_path == ""
    assert Path(branch.model_cfg.pretrain_path) == Path(sft.get_run_dir()) / "last.ckpt"
    assert Path(branch.get_run_dir()) == tmp_path / f"sft_{method}"
    assert Path(direct.get_run_dir()) == tmp_path / method
    if method != "dpo":
        assert isinstance(branch.reward_cfg, ArithmeticReward)
        assert branch.rollout_cfg.max_gen_len == lab.MAX_REPLY


def test_eval_counts_first_eos_and_writes_each_reply(tmp_path, monkeypatch, capsys):
    class Batch:
        input_ids = torch.tensor([[11, 12]] * 3)
        attention_mask = torch.ones_like(input_ids)

        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 2

        def __call__(self, texts, **kwargs):
            return Batch()

        def decode(self, tokens, *, skip_special_tokens):
            assert skip_special_tokens
            return "".join(str(token) for token in tokens if token != self.eos_token_id)

    class Model(torch.nn.Module):
        def cuda(self):
            return self

        def generate(self, input_ids, **kwargs):
            assert not self.training and not kwargs["do_sample"] and kwargs["max_new_tokens"] == 3
            return torch.cat((input_ids, torch.tensor([[4, 2, 2], [4, 3, 2], [4, 3, 5]])), dim=1)

    def load(config):
        assert Path(config.pretrain_path) == tmp_path / "sft_ppo" / "last.ckpt"
        return Model()

    monkeypatch.setattr(lab, "MAX_REPLY", 3)
    monkeypatch.setattr(lab, "problems", lambda: {"test": [(36, 7), (42, 1), (51, 2)]})
    monkeypatch.setattr(lab, "prompt", lambda *args: "question")
    monkeypatch.setattr(lab.GRPO.ModelCfg, "build_tokenizer", lambda self: Tokenizer())
    monkeypatch.setattr(lab.GRPO.ModelCfg, "build_model", load)
    lab.evaluate("sft_ppo", tmp_path, "test")
    path = tmp_path / "sft_ppo" / "test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["generated_tokens"] for r in rows] == [2, 3, 3]
    assert [r["hit_token_limit"] for r in rows] == [False, False, True]
    assert [r["reply"] for r in rows] == ["4", "43", "435"]
    assert [r["both"] for r in rows] == [False, True, False]
    assert "1/3 (33.3%)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args, message",
    [
        (["sft"], "BF16-capable CUDA GPU"),
        (["dpo", "--after-sft"], "sft/last.ckpt"),
        (["grpo", "--after-sft", "--split", "test"], "sft_grpo/last.ckpt"),
        (["sft", "--after-sft"], "requires dpo, ppo or grpo"),
    ],
)
def test_cli_explains_missing_prerequisites(tmp_path, monkeypatch, capsys, args, message):
    monkeypatch.setattr(sys, "argv", ["minimind_arithmetic", *args, "--root", str(tmp_path)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="2"):
        lab.main()
    assert message in capsys.readouterr().err.replace("\\", "/")


def test_reward_repeats_the_right_question_per_group():
    score = ArithmeticReward().build_reward(torch.device("cpu"))
    rewards = score(["计算 36 + 7", "计算 36 + 8"], ["43", "44", "Answer: 44", ""], 2)
    assert rewards.tolist() == [3, 1, 2, 0]


def test_same_prompts_and_response_only_labels():
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": False, "add_generation_prompt": True, "open_thinking": False}
            return messages[0]["content"] + "assistant:"

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return list(map(ord, text))

    tokenizer = Tokenizer()
    prompts = training_data("ppo", tokenizer)
    assert prompts == training_data("grpo", tokenizer)
    sft = training_data("sft", tokenizer)
    dpo = training_data("dpo", tokenizer)
    for i, (a, b) in enumerate(problems()["train"][:4]):
        assert prompts[i] == prompt(tokenizer, a, b)
        prefix = list(map(ord, prompts[i]))
        answer = [*map(ord, str(a + b)), tokenizer.eos_token_id]
        ids, targets = sft[i]
        assert ids[: len(prefix)].tolist() == prefix
        assert targets[: len(prefix)].eq(-100).all()
        assert targets[targets != -100].tolist() == answer
        pair, mask = dpo[i]
        assert pair[:, : len(prefix)].tolist() == [prefix, prefix]
        assert not mask[:, : len(prefix)].any()
        assert pair[0][mask[0]].tolist() == answer
        negative = pair[1][mask[1]].tolist()
        assert negative[-1] == tokenizer.eos_token_id
        assert grade("".join(map(chr, negative[:-1])), a + b) == (bool(i % 2), not i % 2)
