from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.compare_minimind import Exp, compare


@pytest.mark.parametrize("eos, stop", [(True, "EOS"), (False, "limit")])
def test_compare_uses_same_prompt_and_only_decodes_reply(monkeypatch, capsys, eos, stop):
    loaded = []

    def generate(*, input_ids, do_sample, max_new_tokens, eos_token_id):
        assert input_ids.tolist() == [[11, 12]]
        assert not do_sample and max_new_tokens == 48 and eos_token_id == 2
        reply = [42, 2] if eos else [42] * max_new_tokens
        return torch.cat((input_ids, torch.tensor([reply])), dim=1)

    def build_model(self, *, default_weight=None):
        loaded.append(self.pretrain_path or default_weight)
        return SimpleNamespace(eval=lambda: None, generate=generate)

    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, *, add_generation_prompt, open_thinking, tokenize):
            assert add_generation_prompt and not open_thinking and not tokenize
            return messages[0]["content"] + "assistant\n<think>\n\n</think>\n\n"

        def __call__(self, text, *, add_special_tokens, return_tensors):
            assert not add_special_tokens and return_tensors == "pt"
            assert text == prompt + "assistant\n" + ("" if strip else block)
            return SimpleNamespace(input_ids=torch.tensor([[11, 12]]))

        def decode(self, ids, *, skip_special_tokens):
            assert skip_special_tokens and ids.tolist() == ([42, 2] if eos else [42] * 48)
            return "answer"

    monkeypatch.setattr(Exp.ModelCfg, "build_tokenizer", lambda self: Tokenizer())
    monkeypatch.setattr(Exp.ModelCfg, "build_model", build_model)
    block = "<think>\n\n</think>\n\n"
    prompt = "question" + block
    for strip in (False, True):
        loaded.clear()
        compare([prompt], [Path("trial.ckpt")], strip_empty_think=strip)
        assert loaded == ["pretrain_768.pth", "full_sft_768.pth", "trial.ckpt"]
        assert capsys.readouterr().out.count(f"{stop}] 'answer'") == 3
