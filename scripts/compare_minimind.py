"""Compare MiniMind's published base/SFT weights and optional trusted TinyExp checkpoints on CPU."""

import argparse
from pathlib import Path

import torch

from tinyexp.examples.minimind.minimind_sft_exp import Exp

PROMPTS = ("请只回答一个数字：3 加 5 等于几？", "把“早上好”翻译成英文。", "用一句话解释为什么会下雨。")  # noqa: RUF001


def compare(prompts: list[str], checkpoints: list[Path], *, strip_empty_think: bool = False) -> None:
    config = Exp.ModelCfg()
    tokenizer = config.build_tokenizer()
    inputs = []
    for prompt in prompts:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            open_thinking=False,
            tokenize=False,
        )
        if strip_empty_think:
            # Only change the assistant prefix, never the user's text.
            text = text.removesuffix("<think>\n\n</think>\n\n")
        inputs.append(tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids)
    for weight in ["pretrain_768.pth", "full_sft_768.pth", *checkpoints]:
        if isinstance(weight, Path):
            model = Exp.ModelCfg(pretrain_path=str(weight)).build_model()
        else:
            model = config.build_model(default_weight=weight)
        model.eval()
        print(f"\n{weight}")
        for prompt, ids in zip(prompts, inputs):
            output = model.generate(
                input_ids=ids, do_sample=False, max_new_tokens=48, eos_token_id=tokenizer.eos_token_id
            )
            reply = output[0, ids.shape[1] :]
            text = tokenizer.decode(reply, skip_special_tokens=True)
            stop = "EOS" if reply[-1].item() == tokenizer.eos_token_id else "limit"
            print(f"{prompt} [{len(reply)} tokens, {stop}] {text!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path, help="Trusted full-model .ckpt files, not LoRA adapters")
    parser.add_argument("--prompt", help="Replace the three example questions with your own prompt")
    parser.add_argument("--strip-empty-think", action="store_true", help="Omit the empty assistant thinking block")
    args = parser.parse_args()
    for path in args.checkpoints:
        if path.suffix != ".ckpt" or not path.is_file():
            parser.error(f"Expected an existing TinyExp .ckpt file: {path}")
    torch.set_num_threads(1)
    compare([args.prompt] if args.prompt else list(PROMPTS), args.checkpoints, strip_empty_think=args.strip_empty_think)
