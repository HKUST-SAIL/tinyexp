"""CPU checks for DQN and an optional comparison with the PyTorch tutorial.

Download https://raw.githubusercontent.com/pytorch/tutorials/5277794075fd393cf24f139ac978f96bc06b5aa3/intermediate_source/reinforcement_q_learning.py
and set DQN_TUTORIAL to the local path. Only the pinned network and update run, on fixed
CartPole batches. The two experiments use different exploration and target sync schedules.
"""

import csv
import hashlib
import os
from collections import namedtuple
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from tinyexp.examples.reinforcement_learning import dqn_exp as dqn


def test_terminal_state_has_no_future_reward():
    model = nn.Linear(1, 2, bias=False)
    target = deepcopy(model)
    with torch.no_grad():
        model.weight.zero_()
        target.weight.copy_(torch.tensor([[1.0], [3.0]]))
    state = np.ones(1, dtype=np.float32)
    batch = [(state, 0, 1.0, state, True), (state, 1, 1.0, state, False)]
    loss = dqn.dqn_loss(model, target, batch, gamma=0.5)
    # Predictions are zero. The targets 1 and 2.5 give Huber losses of 0.5 and 2.
    assert loss.item() == 1.25
    loss.backward()
    assert target.weight.grad is None


@pytest.mark.parametrize("replay", [True, False])
def test_same_budget_and_reload_after_time_limits(tmp_path, monkeypatch, replay):
    exp = dqn.Exp()
    exp.train_cfg = exp.TrainCfg(updates=4, batch_size=8, capacity=24, replay=replay, target_interval=2)
    model = dqn.q_network()
    batches = []
    loss = dqn.dqn_loss

    def capture(model, target, batch, gamma):
        batches.append(batch)
        return loss(model, target, batch, gamma)

    monkeypatch.setattr(dqn, "dqn_loss", capture)
    with gym.make("CartPole-v1", max_episode_steps=1) as env, gym.make("CartPole-v1") as test_env:
        exp.train(env, test_env, model, tmp_path, Mock())
        assert [len(batch) for batch in batches] == [8] * 4
        # Every training step is truncated. Bootstrap from the state after the push, before resetting.
        for batch in batches:
            for state, _, _, next_state, terminated in batch:
                assert not terminated
                assert next_state[0] == pytest.approx(state[0] + 0.02 * state[1], abs=1e-7)
        unique = {state.tobytes() for batch in batches for state, *_ in batch}
        assert (len(unique) < 32) == replay
        restored = dqn.q_network()
        exp.checkpoint_cfg.load_checkpoint(str(tmp_path / "last.ckpt"), model=restored, map_location="cpu")
        with (tmp_path / "returns.csv").open() as file:
            row = list(csv.reader(file))[-1]
        assert dqn.evaluate(test_env, restored)[0] == list(map(int, row[2:]))


def test_pytorch_tutorial_updates(monkeypatch):
    path = os.getenv("DQN_TUTORIAL")
    if not path:
        pytest.skip("Set DQN_TUTORIAL to the pinned reinforcement_q_learning.py")
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "d0513808527578cf77596c79a3b0df234e0994fbff9b583726d1831c76e4ccb8"
    lines = raw.decode().splitlines(keepends=True)
    scope = {
        "torch": torch,
        "nn": nn,
        "F": nn.functional,
        "namedtuple": namedtuple,
        "device": "cpu",
        "BATCH_SIZE": 32,
        "GAMMA": 0.99,
    }
    exec("".join(lines[133:135] + lines[228:242] + lines[362:407]), scope)  # noqa: S102
    torch.manual_seed(42)
    reference = scope["DQN"](4, 2)
    torch.manual_seed(42)
    model = dqn.q_network()
    target = deepcopy(model)
    optimizer = dqn.Exp.TrainCfg().build_optimizer(model)
    upstream = torch.optim.AdamW(reference.parameters(), lr=0.001, amsgrad=True)
    scope.update(policy_net=reference, target_net=deepcopy(reference), optimizer=upstream)
    records = []
    smooth_l1 = nn.functional.smooth_l1_loss

    def capture(values, expected, **kwargs):
        loss = smooth_l1(values, expected, **kwargs)
        records.append((expected.flatten(), loss.detach()))
        return loss

    monkeypatch.setattr(nn.functional, "smooth_l1_loss", capture)
    with gym.make("CartPole-v1", max_episode_steps=20) as env:
        state, _ = env.reset(seed=42)
        env.action_space.seed(12)
        for _ in range(8):
            batch, transitions = [], []
            for _ in range(32):
                action = int(env.action_space.sample())
                following, reward, terminated, truncated, _ = env.step(action)
                batch.append((state, action, reward, following, terminated))
                transitions.append(
                    scope["Transition"](
                        torch.from_numpy(state)[None],
                        torch.tensor([[action]]),
                        None if terminated else torch.from_numpy(following)[None],
                        torch.tensor([reward]),
                    )
                )
                state = env.reset()[0] if terminated or truncated else following
            scope["memory"] = Mock(__len__=Mock(return_value=32), sample=Mock(return_value=transitions))
            scope["optimize_model"]()
            optimizer.zero_grad()
            dqn.dqn_loss(model, target, batch, 0.99).backward()
            nn.utils.clip_grad_value_(model.parameters(), 100)
            optimizer.step()
            torch.testing.assert_close(records[0], records[1])
            records.clear()
            for a, b in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(a.grad, b.grad)
                torch.testing.assert_close(a, b)
            torch.testing.assert_close(optimizer.state_dict()["state"], upstream.state_dict()["state"])
