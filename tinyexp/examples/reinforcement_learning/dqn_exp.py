"""Does replaying past experience help a cart balance a pole?

Modes : train | eval | help
Run   :
    python -m tinyexp.examples.reinforcement_learning.dqn_exp mode=help
    python -m tinyexp.examples.reinforcement_learning.dqn_exp
    python -m tinyexp.examples.reinforcement_learning.dqn_exp train_cfg.replay=false exp_name=fresh
    python -m tinyexp.examples.reinforcement_learning.dqn_exp mode=eval
Env   : Offline CartPole-v1. Evaluate greedy actions on ten fixed starts, separate from training.
Needs : tinyexp[rl], one CPU process (launcher=mp). No display or dataset required.
Out   : <output_root>/<exp_name>/{log.txt,last.ckpt,returns.csv,returns.png,cartpole.gif}.
        Eval reads last.ckpt or resume_from and reports the ten returns.
"""

import csv
import os
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from math import cos, sin
from pathlib import Path
from statistics import mean
from typing import Optional

import numpy as np

from tinyexp import CheckpointCfgMixin, LoggerCfgMixin, TinyExp, store_and_run_exp
from tinyexp.exceptions import UnknownExperimentModeError
from tinyexp.utils import optional_imports

with optional_imports("rl", "torch", "PIL"):
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw
    from torch import nn

EVAL_SEEDS = range(10000, 10010)
Transition = tuple[np.ndarray, int, float, np.ndarray, bool]


def q_network() -> nn.Sequential:
    # Position, velocity, angle and angular velocity -> value of pushing left or right.
    return nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))


@torch.no_grad()
def greedy_action(model: nn.Module, state: np.ndarray) -> int:
    return int(model(torch.from_numpy(state)).argmax())


def dqn_loss(model: nn.Module, target: nn.Module, batch: list[Transition], gamma: float) -> torch.Tensor:
    states, actions, rewards, next_states, terminated = zip(*batch)
    values = model(torch.from_numpy(np.stack(states))).gather(1, torch.tensor(actions)[:, None])
    with torch.no_grad():
        future = target(torch.from_numpy(np.stack(next_states))).amax(dim=1)
        # A time limit ends the episode but the pole may still be balanced.
        expected = torch.tensor(rewards) + gamma * future.masked_fill(torch.tensor(terminated), 0)
    return F.smooth_l1_loss(values.squeeze(1), expected)


def evaluate(env, model: Optional[nn.Module]) -> tuple[list[int], list[np.ndarray]]:
    """CartPole pays one per step. Keep the first episode's states for the animation."""
    returns, trace = [], []
    for seed in EVAL_SEEDS:
        state, _ = env.reset(seed=seed)
        env.action_space.seed(seed + 10000)
        states = [state]
        while True:
            action = env.action_space.sample() if model is None else greedy_action(model, state)
            state, _, terminated, truncated, _ = env.step(action)
            states.append(state)
            if terminated or truncated:
                break
        returns.append(len(states) - 1)
        if seed == EVAL_SEEDS.start:
            trace = states
    return returns, trace


def save_animation(path: Path, traces: dict[str, list[np.ndarray]]) -> None:
    frames = []
    last = max(map(len, traces.values())) - 1
    for step in [*range(0, last, 2), last]:
        image = Image.new("RGB", (260 * len(traces), 184), "#f4f7fb")
        draw = ImageDraw.Draw(image)
        for index, (label, states) in enumerate(traces.items()):
            left = index * 260
            t = min(step, len(states) - 1)
            position, _, angle, _ = states[t]
            x = left + 130 + round(43 * position)
            color = "#d45136" if t == len(states) - 1 and t < 500 else "#008578"
            draw.rounded_rectangle((left + 4, 4, left + 256, 179), 10, fill="white")
            draw.text((left + 16, 15), label, fill="#1c3351")
            draw.text((left + 186, 15), f"{t:3} / 500", fill=color)
            draw.line((left + 26, 145, left + 234, 145), fill="#94a6bc", width=2)
            for wheel in (x - 10, x + 10):
                draw.ellipse((wheel - 4, 136, wheel + 4, 144), fill="#1c3351")
            draw.rounded_rectangle((x - 17, 122, x + 17, 136), 4, fill="#1c3351")
            draw.line((x, 128, x + 82 * sin(angle), 128 - 82 * cos(angle)), fill=color, width=6)
            draw.ellipse((x - 3, 125, x + 3, 131), fill="white")
            draw.line((left + 26, 162, left + 26 + 208 * t / 500, 162), fill=color, width=4)
        frames.append(image)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[40] * (len(frames) - 1) + [1200], loop=0)


def save_returns(run_dir: Path, random_returns: list[int], scores: dict[int, list[int]]) -> None:
    with (run_dir / "returns.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["updates", "mean_return", *EVAL_SEEDS])
        writer.writerow(["random", mean(random_returns), *random_returns])
        for step, returns in scores.items():
            writer.writerow([step, mean(returns), *returns])

    image = Image.new("RGB", (560, 260), "white")
    draw = ImageDraw.Draw(image)
    draw.text((38, 8), "Mean return on 10 starts", fill="#1c3351")
    for value in range(0, 501, 100):
        y = 224 - value * 0.38
        draw.text((8, y - 6), str(value), fill="#1c3351")
        draw.line((38, y, 538, y), fill="#e1e9f2")
    baseline = 224 - mean(random_returns) * 0.38
    draw.line((38, baseline, 538, baseline), fill="#d45136", width=2)
    draw.text((450, 8), "Random", fill="#d45136")
    points = [(38 + 500 * step / max(scores), 224 - mean(values) * 0.38) for step, values in scores.items()]
    draw.line(points, fill="#008578", width=3)
    draw.text((38, 234), "0", fill="#1c3351")
    draw.text((238, 234), "DQN updates", fill="#1c3351")
    draw.text((506, 234), str(max(scores)), fill="#1c3351")
    image.save(run_dir / "returns.png")


@dataclass(repr=False)
class Exp(TinyExp, CheckpointCfgMixin, LoggerCfgMixin):
    seed: int = 42

    @dataclass
    class TrainCfg:
        updates: int = 3000
        batch_size: int = 32
        replay: bool = True
        capacity: int = 10000
        target_interval: int = 25
        gamma: float = 0.99
        lr: float = 0.001

        def build_optimizer(self, model: nn.Module) -> torch.optim.AdamW:
            return torch.optim.AdamW(model.parameters(), lr=self.lr, amsgrad=True)

    train_cfg: TrainCfg = field(default_factory=TrainCfg)

    def run(self) -> None:
        with optional_imports("rl", "gymnasium"):
            import gymnasium as gym

        if self.launcher != "mp" or int(os.getenv("WORLD_SIZE", "1")) != 1:
            raise ValueError("CartPole uses one process with launcher=mp")  # noqa: TRY003
        if "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        model = q_network()
        run_dir = Path(self.get_run_dir())
        logger = self.logger_cfg.build_logger(save_dir=str(run_dir))
        with gym.make("CartPole-v1") as test_env:
            if self.mode == "train":
                self.print_cfg(logger, show_overrided=False)
                with gym.make("CartPole-v1") as env:
                    self.train(env, test_env, model, run_dir, logger)
            elif self.mode == "eval":
                path = self.resume_from or str(run_dir / self.checkpoint_cfg.last_ckpt_name)
                self.checkpoint_cfg.load_checkpoint(path, model=model, map_location="cpu")
                returns, _ = evaluate(test_env, model)
                logger.info(f"{path} | mean return {mean(returns):.1f} | {returns}")
            else:
                raise UnknownExperimentModeError(self.mode, allowed=("train", "eval", "help"))

    def train(self, env, test_env, model: nn.Module, run_dir: Path, logger) -> None:
        cfg = self.train_cfg
        if self.resume_from:
            raise ValueError("Use mode=eval to load a DQN checkpoint")  # noqa: TRY003
        if min(cfg.updates, cfg.batch_size, cfg.target_interval) < 1 or (cfg.replay and cfg.capacity < cfg.batch_size):
            raise ValueError("Use positive counts and a replay capacity of at least one batch")  # noqa: TRY003
        if not 0 <= cfg.gamma <= 1:
            raise ValueError("train_cfg.gamma must be between 0 and 1")  # noqa: TRY003
        target = deepcopy(model)
        optimizer = cfg.build_optimizer(model)
        random_returns, random_trace = evaluate(test_env, None)
        logger.info(f"Random | mean return {mean(random_returns):.1f} | {random_returns}")
        scores = {0: evaluate(test_env, model)[0]}
        traces = {"Random": random_trace}
        state, _ = env.reset(seed=self.seed)
        explore = np.random.default_rng([self.seed, 1])
        sample = np.random.default_rng([self.seed, 2])
        memory = deque(maxlen=cfg.capacity if cfg.replay else cfg.batch_size)
        interval = max(1, cfg.updates // 10)
        for update in range(1, cfg.updates + 1):
            # Decay exploration over the first quarter of training, then keep 5% random actions.
            epsilon = max(0.05, 1 - 0.95 * 4 * (update - 1) / cfg.updates)
            for _ in range(cfg.batch_size):
                action = int(explore.integers(2)) if explore.random() < epsilon else greedy_action(model, state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                memory.append((state, action, reward, next_state, terminated))
                state = env.reset()[0] if terminated or truncated else next_state

            # Both runs collect one full batch per update. Without replay it replaces the previous batch.
            if cfg.replay:
                batch = [memory[i] for i in sample.choice(len(memory), cfg.batch_size, replace=False)]
            else:
                batch = list(memory)
            loss = dqn_loss(model, target, batch, cfg.gamma)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_value_(model.parameters(), 100)
            optimizer.step()
            if update % cfg.target_interval == 0:
                target.load_state_dict(model.state_dict())
            if update % interval == 0 or update == cfg.updates:
                scores[update], trace = evaluate(test_env, model)
                logger.info(f"Update {update} | mean return {mean(scores[update]):.1f} | {scores[update]}")
                if update in (5 * interval, cfg.updates):
                    traces[f"{update:,} updates"] = trace

        self.checkpoint_cfg.save_checkpoint(
            run_dir=str(run_dir),
            name=self.checkpoint_cfg.last_ckpt_name,
            model=model,
            global_step=cfg.updates,
            exp_name=self.exp_name,
            exp_class=self.exp_class,
        )
        save_returns(run_dir, random_returns, scores)
        save_animation(run_dir / "cartpole.gif", traces)


if __name__ == "__main__":
    store_and_run_exp(Exp)
