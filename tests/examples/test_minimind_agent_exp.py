"""Offline CPU regressions and optional comparisons against MiniMind 96de892.

Point MINIMIND_TRAINER_DIR at the upstream trainer/ directory containing train_agent.py,
rollout_engine.py and trainer_utils.py. The tests verify all three hashes before execution.
Run from the TinyExp root with transformers==4.57.6 installed:

    MINIMIND_TRAINER_DIR=/path/to/minimind/trainer OMP_NUM_THREADS=2 python -m pytest -qs tests/examples/test_minimind_agent_exp.py

Set MINIMIND_GPU_PARITY=1 as well for eight BF16 updates on one CUDA GPU with full_sft_768.pth.
Both policies replay fixed actions with the upstream GRPO rewards. The forced wrong answer can
produce large KL penalties, so compare the two updates rather than interpreting the loss as convergence.
"""

import hashlib
import json
import os
import random
import re
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tinyexp.examples.language_models.minimind.minimind_agent_exp import MULTIPLY, Exp
from tinyexp.examples.language_models.minimind.rollout import RolloutEngine
from tinyexp.tiny_engine.accelerator import CPUAccelerator

CALL = '<tool_call>\n{"name": "multiply", "arguments": {"a": 12, "b": 7}}\n</tool_call>'


class _Actor(nn.Module):
    def __init__(self, tokenizer, answers):
        super().__init__()
        self.tokenizer = tokenizer
        self.answers = iter(answers)
        self.inputs = []
        self.scores = nn.Parameter(torch.linspace(-1, 1, len(tokenizer)))

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, **kwargs):
        self.inputs.append(input_ids.tolist())
        eos = self.tokenizer.eos_token_id
        ids = [[*self.tokenizer.encode(next(self.answers), add_special_tokens=False), eos] for _ in input_ids]
        padded = nn.utils.rnn.pad_sequence([torch.tensor(row) for row in ids], batch_first=True, padding_value=eos)
        return torch.cat([input_ids, padded[:, :max_new_tokens].to(input_ids.device)], dim=1)

    def forward(self, tokens, attention_mask, logits_to_keep=0):
        return SimpleNamespace(logits=self.scores.expand(*tokens[:, -logits_to_keep:].shape, -1))


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("transformers")
    return Exp.ModelCfg().build_tokenizer()


def test_grouped_rollout_includes_first_eos_only(tokenizer):
    model = _Actor(tokenizer, ["1", "12345", "2", "3"])
    inputs = torch.tensor([[0, 4], [5, 6]])
    result = RolloutEngine(model, tokenizer, CPUAccelerator()).rollout(
        inputs, inputs.ne(0).long(), num_generations=2, max_new_tokens=20
    )
    assert model.inputs == [[[0, 4], [0, 4], [5, 6], [5, 6]]]
    assert result.completions == ["1", "12345", "2", "3"]
    for row, mask, text in zip(result.completion_ids, result.action_mask, result.completions):
        assert row[mask].tolist() == [*tokenizer.encode(text, add_special_tokens=False), tokenizer.eos_token_id]
    assert not result.old_logps.requires_grad


def test_tool_context_is_visible_but_only_actions_are_scored(tmp_path, tokenizer):
    exp = Exp(output_root=str(tmp_path))
    exp.rollout_cfg.num_generations = 2
    task = exp.dataloader_cfg.build_train_dataset(tokenizer)[0]
    model = _Actor(tokenizer, [CALL, "84", "0"])
    engine = RolloutEngine(model, tokenizer, CPUAccelerator())
    result, rewards = exp._sample(engine, [task], exp.reward_cfg.build_reward(engine.accelerator.device))
    assert rewards.tolist() == [3.0, 0.0]
    assert model.inputs[0] == model.inputs[2] == [task["prompt_ids"]]
    assert "<tool_response>\n84\n</tool_response>" in tokenizer.decode(model.inputs[1][0])
    assert result.tokens[0, : len(model.inputs[1][0])].tolist() == model.inputs[1][0]
    assert result.attention_mask[0].all() and not result.attention_mask[1, -1]
    actions = result.tokens[:, 1:][result.action_mask]
    expected = []
    for text in (CALL, "84", "0"):
        expected.extend(tokenizer.encode(text, add_special_tokens=False))
    assert actions.tolist() == expected
    torch.testing.assert_close(result.old_logps[result.action_mask], model.scores.log_softmax(0)[actions])
    # Sampled EOS keeps its log probability even though it is excluded from the policy loss.
    context = ~result.action_mask & result.tokens[:, 1:].ne(tokenizer.eos_token_id)
    assert not result.old_logps[context].any()


def test_agent_limits_stop_before_another_generation(tmp_path, tokenizer):
    exp = Exp(output_root=str(tmp_path))
    prompt = [1, 4]
    model = _Actor(tokenizer, [CALL, CALL, CALL])
    engine = RolloutEngine(model, tokenizer, CPUAccelerator())
    score = exp.reward_cfg.build_reward(engine.accelerator.device)
    exp.rollout_cfg.max_turns = 1
    turn_limit = exp.rollout_cfg.rollout_single(engine, prompt, 512)
    exp.rollout_cfg.max_turns = 3
    no_observation_space = exp.rollout_cfg.rollout_single(engine, prompt, len(turn_limit.tokens) + 1)
    truncated = exp.rollout_cfg.rollout_single(engine, prompt, 4)
    assert len(truncated.tokens) == 4
    assert truncated.generated_tokens == 2
    assert turn_limit.turns == [CALL]
    assert turn_limit.generated_tokens == len(turn_limit.tokens) - len(prompt)
    for trace in (turn_limit, no_observation_space, truncated):
        assert trace.unfinished and not trace.observations
        assert score(trace, "84") == -1.0


def test_grpo_learns_from_action_after_tool_eos(tmp_path, tokenizer):
    exp = Exp(output_root=str(tmp_path))
    exp.rollout_cfg.num_generations = 2
    task = exp.dataloader_cfg.build_train_dataset(tokenizer)[0]
    actor = _Actor(tokenizer, [CALL, "84", CALL, "85"])
    reference = _Actor(tokenizer, [])
    accelerator = CPUAccelerator()
    reward = exp.reward_cfg.build_reward(accelerator.device)
    loss, mean_reward, _, _, _ = exp._step(actor, reference, reward, tokenizer, [task], accelerator)
    loss.backward()
    assert mean_reward == 2.0
    correct = tokenizer.encode("84", add_special_tokens=False)[-1]
    incorrect = tokenizer.encode("85", add_special_tokens=False)[-1]
    assert actor.scores.grad[correct] < 0 < actor.scores.grad[incorrect]


def test_repeated_calls_earn_credit_once_and_invalid_calls_receive_feedback(tmp_path, tokenizer):
    exp = Exp(output_root=str(tmp_path))
    exp.rollout_cfg.num_generations = 2
    task = exp.dataloader_cfg.build_train_dataset(tokenizer)[0]
    bad_call = '<tool_call>{"name": "other", "arguments": {"a": 12, "b": 7}}</tool_call>'
    actor = _Actor(tokenizer, [CALL] * 3 + [bad_call] * 3)
    engine = RolloutEngine(actor, tokenizer, CPUAccelerator())
    _, scores = exp._sample(engine, [task], exp.reward_cfg.build_reward(engine.accelerator.device))
    assert scores.tolist() == [0.0, -1.0]
    assert "Invalid call" in tokenizer.decode(actor.inputs[-1][0])


def _upstream_step(directory, actor, reference, tokenizer, tasks):
    # MiniMind 96de892. Verify the complete files before running the original training code,
    # without importing the distributed launcher or downloading datasets and reward models.
    def source(name, digest):
        raw = (Path(directory) / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Expected MiniMind 96de892 version of {name}")  # noqa: TRY003
        return raw.decode().splitlines(keepends=True)

    engine = source("rollout_engine.py", "04ccde11243c17e992f1d7b1fc11483e437b20a1404099c3ccd9cff5850a8502")
    utils = source("trainer_utils.py", "098690fa8e1fd2925815962376cfb80b7f46aea887a7f466c478ea72884576e2")
    agent = source("train_agent.py", "e0f26eaff2cb4774b3b97d0ff69315cc803fbdb3ac376f4d242a93d2622b7fc8")
    scope = {"json": json, "random": random.Random(42), "re": re, "F": nn.functional}  # noqa: S311
    # TorchRolloutEngine, rep_penalty, and the tool, rollout and reward functions.
    exec("".join(engine[10:96] + utils[238:244] + agent[70:237]), scope)  # noqa: S102
    device = next(actor.parameters()).device
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    scope.update(
        MOCK_RESULTS={"multiply": lambda args: args["a"] * args["b"]},
        CHECK_ARGS={"multiply": lambda args: set(args) == {"a", "b"}},
        batch={
            "messages": [task["messages"] for task in tasks],
            "tools": [[MULTIPLY] for _ in tasks],
            "gt": [[task["gt"]] for task in tasks],
        },
        args=SimpleNamespace(
            num_generations=3,
            max_gen_len=128,
            max_total_len=1024,
            thinking_ratio=0,
            device=device,
            debug_mode=False,
            loss_type="grpo",
            beta=0.1,
            epsilon=0.2,
            accumulation_steps=1,
        ),
        tokenizer=tokenizer,
        model=actor,
        ref_model=reference,
        lm_config=actor.config,
        rollout_engine=scope["TorchRolloutEngine"](actor, tokenizer, device=device, autocast_ctx=autocast),
        autocast_ctx=autocast,
        reward_model=None,
    )
    # The body of rl_train_epoch from batch unpacking through loss.backward(), before clipping.
    exec(dedent("".join(agent[241:328])), scope)  # noqa: S102
    return scope


def _compare_rollout(exp, actor, tokenizer, tasks, accelerator, ref):
    reward = exp.reward_cfg.build_reward(accelerator.device)
    result, rewards = exp._sample(RolloutEngine(actor, tokenizer, accelerator), tasks, reward)
    assert result.completions == ref["completions"]
    assert torch.equal(result.tokens, ref["input_ids"])
    assert torch.equal(result.attention_mask, ref["full_mask"])
    torch.testing.assert_close(result.old_logps, ref["old_per_token_logps"], rtol=0, atol=0)
    assert torch.equal(result.action_mask, ref["completion_mask"])
    # The multiplication example and MiniMind score tool use differently. Hold rewards fixed for the comparison.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(exp, "_sample", lambda *_: (result, ref["rewards"]))
        loss, *_ = exp._step(actor, ref["ref_model"], None, tokenizer, tasks, accelerator)
    # CUDA mean() upstream and sum() / valid_count here can round the last FP32 bit differently.
    torch.testing.assert_close(loss, ref["loss"], rtol=torch.finfo(torch.float32).eps, atol=0)
    return loss, rewards


@pytest.mark.skipif(not os.getenv("MINIMIND_TRAINER_DIR"), reason="requires pinned upstream trainer sources")
def test_live_minimind_agent_parity(tmp_path, tokenizer):
    from tinyexp.examples.language_models.minimind.model import MiniMindConfig, MiniMindForCausalLM

    exp = Exp(output_root=str(tmp_path))
    exp.rollout_cfg.num_generations = 3
    tasks = exp.dataloader_cfg.build_train_dataset(tokenizer)[:2]
    second_call = '<tool_call>\n{"name": "multiply", "arguments": {"a": 23, "b": 9}}\n</tool_call>'
    answers = [CALL, "84", CALL, "85", "0", second_call, second_call, "207", "207", ""]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        config = MiniMindConfig(hidden_size=32, num_hidden_layers=1, max_position_embeddings=1024)
        actor = MiniMindForCausalLM(config)
        reference = MiniMindForCausalLM(config).requires_grad_(False)
    upstream_actor = deepcopy(actor)
    upstream_replay = _Actor(tokenizer, answers)
    replay = _Actor(tokenizer, answers)
    upstream_actor.generate = upstream_replay.generate
    actor.generate = replay.generate
    ref = _upstream_step(os.environ["MINIMIND_TRAINER_DIR"], upstream_actor, reference, tokenizer, tasks)
    accelerator = CPUAccelerator()
    loss, rewards = _compare_rollout(exp, actor, tokenizer, tasks, accelerator, ref)
    loss.backward()
    assert rewards.tolist() == [3.0, 1.0, 0.0, 3.0, 2.0, 0.0]
    assert ref["rewards"].tolist() == [3.0, 0.5, -0.5, 2.0, -0.5, -0.5]
    assert replay.inputs == upstream_replay.inputs
    max_error = 0.0
    for param, upstream_param in zip(actor.parameters(), upstream_actor.parameters()):
        torch.testing.assert_close(param.grad, upstream_param.grad)
        max_error = max(max_error, (param.grad - upstream_param.grad).abs().max().item())
    print(f"loss={loss.item():.8f} upstream_loss={ref['loss'].item():.8f} max_gradient_error={max_error:.3g}")

    # Exercise stochastic generation as well as replay, starting immediately after the tool observation.
    prefix = torch.tensor(replay.inputs[1])
    attention = torch.ones_like(prefix)
    upstream_engine = ref["TorchRolloutEngine"](reference, tokenizer, device="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        expected = upstream_engine.rollout(prefix, attention, num_generations=2, max_new_tokens=8)
        torch.manual_seed(42)
        actual = RolloutEngine(reference, tokenizer, accelerator).rollout(
            prefix, attention, num_generations=2, max_new_tokens=8
        )
    assert torch.equal(actual.tokens, expected.output_ids)
    torch.testing.assert_close(actual.old_logps, expected.per_token_logps)


@pytest.mark.skipif(os.getenv("MINIMIND_GPU_PARITY") != "1", reason="opt-in GPU comparison with MiniMind SFT weights")
def test_minimind_agent_gpu_updates(tmp_path, tokenizer, request):
    directory = os.environ["MINIMIND_TRAINER_DIR"]
    exp = Exp(output_root=str(tmp_path))
    exp.rollout_cfg.num_generations = 3
    tasks = exp.dataloader_cfg.build_train_dataset(tokenizer)
    steps = 2 * len(tasks)
    accelerator = exp.accelerator_cfg.build_accelerator()
    request.addfinalizer(accelerator.destroy)
    actor = exp.model_cfg.build_model().to(accelerator.device).train()
    upstream = deepcopy(actor)
    reference = deepcopy(actor).eval().requires_grad_(False)
    optimizer = accelerator.prepare_optimizer(exp.optimizer_cfg.build_optimizer(actor))
    scheduler = exp.optimizer_cfg.build_scheduler(optimizer, steps)
    # Mirror train_agent.py:447-452 and :330-332, keeping the pre-clip norm for comparison.
    ref_optimizer = torch.optim.AdamW(upstream.parameters(), lr=3e-7)
    ref_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(ref_optimizer, T_max=steps, eta_min=3e-8)
    pairs = list(zip(actor.parameters(), upstream.parameters()))
    for step, task in enumerate(tasks * 2, 1):
        # The forced direct answer "1" stresses the exponential KL term as the policy moves away from it.
        a, b = map(int, re.findall(r"\d+", task["messages"][-1]["content"]))
        payload = json.dumps({"name": "multiply", "arguments": {"a": a, "b": b}})
        call = f"<tool_call>\n{payload}\n</tool_call>"
        answers = [call] * (1 if step <= len(tasks) else 2) + [task["gt"], call, "0", "1"]
        upstream.generate = _Actor(tokenizer, answers).generate
        actor.generate = _Actor(tokenizer, answers).generate
        ref = _upstream_step(directory, upstream, reference, tokenizer, [task])
        loss, _ = _compare_rollout(exp, actor, tokenizer, [task], accelerator, ref)
        optimizer.zero_grad(set_to_none=True)
        accelerator.backward(loss)
        grad_error = torch.stack([(p.grad - q.grad).abs().max() for p, q in pairs]).max().item()
        norm = accelerator.clip_grad_norm_(actor.parameters(), max_norm=1.0)
        ref_norm = nn.utils.clip_grad_norm_(upstream.parameters(), max_norm=1.0)
        accelerator.optimizer_step(optimizer)
        scheduler.step()
        ref_optimizer.step()
        ref_scheduler.step()
        ref_optimizer.zero_grad()

        errors = {
            "grad": grad_error,
            "param": torch.stack([(p.detach() - q.detach()).abs().max() for p, q in pairs]).max().item(),
        }
        for key in ("exp_avg", "exp_avg_sq"):
            diffs = [(optimizer.state[p][key] - ref_optimizer.state[q][key]).abs().max() for p, q in pairs]
            errors[key] = torch.stack(diffs).max().item()
        print(
            f"step={step} loss={loss.item():.9g}/{ref['loss'].item():.9g} "
            f"norm={norm.item():.9g}/{ref_norm.item():.9g} {errors}"
        )
        torch.testing.assert_close(norm, ref_norm, rtol=0, atol=0)
        assert torch.isfinite(loss)
        assert 0 < norm.item() < float("inf")
        assert scheduler.get_last_lr() == ref_scheduler.get_last_lr()
        assert all(optimizer.state[p]["step"].item() == ref_optimizer.state[q]["step"].item() == step for p, q in pairs)
        assert all(error == 0.0 for error in errors.values())
        # The upstream functions retain their execution globals, including the previous batch's CUDA tensors.
        ref.clear()
    assert any(not torch.equal(p, initial) for p, initial in zip(actor.parameters(), reference.parameters()))
