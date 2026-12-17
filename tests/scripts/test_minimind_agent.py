import json
from types import SimpleNamespace

import pytest
import torch

from scripts import minimind_agent as lab
from tinyexp.examples.language_models.minimind.minimind_agent_exp import execute_tool

ONE = lab.Problem("12 × 7", [("multiply", 12, 7)])  # noqa: RUF001
TWO = lab.Problem("(12 × 7) + 5", [*ONE.steps, ("add", 84, 5)])  # noqa: RUF001
THREE = lab.Problem("(12 × 7) + (23 × 9)", [*ONE.steps, ("multiply", 23, 9), ("add", 84, 207)])  # noqa: RUF001


def test_balanced_splits_hold_out_intermediate_and_final_results():
    splits = lab.problems()
    for split, count in (("sft", 32), ("grpo", 8), ("validation", 6), ("test", 16)):
        for level in (1, 2, 3):
            assert sum(len(p.steps) == level for p in splits[split]) == count
    values = [value for rows in splits.values() for p in rows for value in p.results]
    assert len(set(values)) == len(values)
    seen = set(values)
    paired = lab.paired_problems()
    assert len(paired) == 48
    for left, right in zip(paired[::2], paired[1::2]):
        x, y, total = left.results
        assert left.steps[:2] == right.steps[:2][::-1]
        assert right.results == [y, x, total] and total == x + y
        assert x != y and 100 <= min(x, y) <= max(x, y) < 1000
        assert seen.isdisjoint(left.results)
        seen.update(left.results)


def test_demonstrations_mask_tool_feedback_and_supervise_each_stop(tmp_path):
    pytest.importorskip("transformers")
    exp = lab.build_experiment("sft", tmp_path)
    tokenizer = exp.model_cfg.build_tokenizer()
    dataset = exp.dataloader_cfg.build_train_dataset(tokenizer)
    assert len(dataset) == len(lab.problems()["sft"])
    for (tokens, labels), problem in zip(dataset, lab.problems()["sft"]):
        targets = labels[labels != -100]
        assert torch.equal(tokens[labels != -100], targets)
        *calls, answer, tail = tokenizer.decode(targets).split(tokenizer.eos_token)
        assert [lab.parse_call(call) for call in calls] == problem.steps
        assert answer == str(problem.results[-1]) and not tail
        context = tokenizer.decode(tokens[labels == -100])
        assert '"name": "add"' in context
        for result in problem.results:
            assert f"<tool_response>\n{result}\n</tool_response>" in context


def test_grpo_branches_use_same_checkpoint_and_change_only_the_bonus(tmp_path):
    with_bonus = lab.build_experiment("sft_grpo", tmp_path)
    without = lab.build_experiment("sft_no_bonus", tmp_path)
    assert with_bonus.model_cfg == without.model_cfg == lab.Exp.ModelCfg(pretrain_path=str(tmp_path / "sft/last.ckpt"))
    assert lab.build_experiment("grpo", tmp_path).model_cfg.pretrain_path == ""
    trace = lab.Trajectory([], [], [], observations=["84"], answer="84", unfinished=False)
    assert with_bonus.reward_cfg.build_reward(torch.device("cpu"))(trace, "84") == 3
    assert without.reward_cfg.build_reward(torch.device("cpu"))(trace, "84") == 2
    assert with_bonus.rollout_cfg == without.rollout_cfg
    assert with_bonus.train_cfg == without.train_cfg
    assert with_bonus.optimizer_cfg == without.optimizer_cfg


def call(a, b, name="multiply"):
    data = {"name": name, "arguments": {"a": a, "b": b}}
    return f"<tool_call>{json.dumps(data)}</tool_call>"


def test_answer_alone_and_other_factors_do_not_solve_the_task():
    direct = lab.Trajectory([], [], [], answer="84", unfinished=False, turns=["84"])
    assert lab.summarize([lab.grade(direct, ONE)])["tool_call_valid_rate"] is None
    other = lab.Trajectory([], [], [], observations=["84"], answer="84", unfinished=False, turns=[call(21, 4), "84"])
    assert lab.grade(other, ONE)["tool_hit"]
    swapped = lab.Trajectory([], [], [], observations=["84"], answer="84", unfinished=False, turns=[call(7, 12), "84"])
    scores = lab.summarize([lab.grade(trace, ONE) for trace in (direct, other, swapped)])
    assert scores["final_answer_accuracy"] == 1
    assert scores["task_success_rate"] == 1 / 3


def test_only_executed_calls_count_and_invalid_calls_are_separate():
    first = call(12, 7)
    extra = call(84, 7)
    trace = lab.Trajectory([], [], [], turns=[first, extra, extra], observations=["84", "588"])
    row = lab.grade(trace, ONE)
    assert row["calls"] == 2 and row["redundant_calls"] == 1
    assert not row["completed"] and not row["success"]
    repeated = lab.Trajectory([], [], [], turns=[first, call(7, 12), first], observations=["84", "84"])
    invalid = lab.Trajectory([], [], [], turns=[call(True, 7), "84"], observations=["Invalid call."])
    scores = lab.summarize([row, lab.grade(repeated, ONE), lab.grade(invalid, ONE)])
    assert scores["tool_call_valid_rate"] == 4 / 5
    assert scores["redundant_calls"] == 2
    assert scores["intermediate_step_accuracy"] is None


def test_products_can_be_reordered_but_the_sum_requires_both_results():
    left, right, total = call(7, 12), call(9, 23), call(207, 84, "add")
    assert execute_tool(total).startswith("Invalid call")
    assert execute_tool(total, lab.TOOLS) == "291"
    rows = []
    for order in ([right, left, total], [right, total, left], [left, left, total]):
        observations = [execute_tool(turn, lab.TOOLS) for turn in order]
        trace = lab.Trajectory([], [], [], observations, "291", False, [*order, "291"])
        rows.append(lab.grade(trace, THREE))
    assert [row["success"] for row in rows] == [True, False, False]
    assert [row["redundant_calls"] for row in rows] == [0, 1, 2]
    assert lab.summarize(rows)["intermediate_step_accuracy"] == 5 / 6


def test_recorded_rewards_preserve_prompt_order_and_group_boundaries(tmp_path, monkeypatch):
    exp = lab.build_experiment("grpo", tmp_path)
    scores = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 2, 3, 2, 2])
    monkeypatch.setattr(lab.Exp, "_sample", lambda *args: (None, scores))
    prompts = [{"expression": p.expression, "level": len(p.steps)} for p in (THREE, ONE, TWO)]
    exp._sample(None, prompts, None)
    assert exp.rewards == [
        {**prompts[0], "scores": [1, 1, 1, 1]},
        {**prompts[1], "scores": [0, 0, 0, 0]},
        {**prompts[2], "scores": [2, 3, 2, 2]},
    ]
    assert not lab.build_experiment("sft_grpo", tmp_path).rewards


def test_paired_evaluation_requires_success_in_both_orders(tmp_path, monkeypatch):
    reverse = lab.three_step(23, 9, 12, 7)
    monkeypatch.setattr(lab, "paired_problems", lambda: [THREE, reverse])
    monkeypatch.setattr(lab.Exp.ModelCfg, "build_model", lambda self: torch.nn.Identity())
    monkeypatch.setattr(lab.Exp.ModelCfg, "build_tokenizer", lambda self: None)
    monkeypatch.setattr(lab.Problem, "prompt", lambda self, tokenizer: [])
    left, right, total = call(12, 7), call(23, 9), call(84, 207, "add")
    traces = iter(
        [
            lab.Trajectory([], [], [], ["84", "207", "291"], "291", False, [left, right, total, "291"]),
            lab.Trajectory([], [], [], ["207", "84"], "84", False, [right, left, "84"]),
        ]
    )
    monkeypatch.setattr(lab.CalculatorRollout, "rollout_single", lambda *args: next(traces))
    lab.evaluate("sft", tmp_path, "paired", "cpu")
    scores = json.loads((tmp_path / "sft/paired.json").read_text())
    assert scores["pairs"] == 1 and scores["both_orders"] == 0
    assert scores["task_success_rate"] == 0.5
    assert scores["both_products"] == 2 and scores["stopped_after_products"] == 1


def test_evaluation_uses_greedy_turns_and_saves_the_tool_exchange(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    tokenizer = lab.Exp.ModelCfg().build_tokenizer()
    responses = iter(
        [
            call(12, 7),
            "84",
            call(12, 7),
            call(84, 5, "add"),
            "89",
            call(23, 9),
            call(12, 7),
            call(84, 207, "add"),
            "291",
        ]
    )

    class Policy(torch.nn.Module):
        def generate(self, input_ids, do_sample, **kwargs):
            assert not do_sample and not self.training
            reply = next(responses)
            if reply.isdigit():
                assert f"<tool_response>\n{reply}\n</tool_response>" in tokenizer.decode(input_ids[0])
            ids = [*tokenizer.encode(reply, add_special_tokens=False), tokenizer.eos_token_id]
            return torch.cat([input_ids, torch.tensor([ids])], dim=1)

        def forward(self, tokens, attention_mask, logits_to_keep):
            return SimpleNamespace(logits=torch.zeros(1, logits_to_keep, len(tokenizer)))

    def load(config):
        assert config.pretrain_path == str(tmp_path / "grpo/last.ckpt")
        return Policy()

    monkeypatch.setattr(lab, "problems", lambda: {"test": [ONE, TWO, THREE]})
    monkeypatch.setattr(lab.Exp.ModelCfg, "build_model", load)
    lab.evaluate("grpo", tmp_path, "test", "cpu")
    rows = list(map(json.loads, (tmp_path / "grpo/test.jsonl").read_text().splitlines()))
    assert [r["observations"] for r in rows] == [["84"], ["84", "89"], ["207", "84", "291"]]
    for row in rows:
        assert row["generated_tokens"] == sum(
            len(tokenizer.encode(t, add_special_tokens=False)) + 1 for t in row["turns"]
        )
    scores = json.loads((tmp_path / "grpo/test.json").read_text())
    assert scores["task_success_rate"] == scores["by_level"]["3"]["task_success_rate"] == 1
