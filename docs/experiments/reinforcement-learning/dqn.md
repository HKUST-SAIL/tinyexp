# Balance a pole with DQN

[Single-file experiment](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/reinforcement_learning/dqn_exp.py) · [CartPole rules](https://gymnasium.farama.org/environments/classic_control/cart_pole/) · [DQN paper](https://doi.org/10.1038/nature14236)

**After a few pushes to the left, the pole starts tipping right. Which way should the cart push next?** The cart earns one point per step. Nobody tells it which push helped. Can it learn more by revisiting earlier attempts than by studying just the last 32 steps?

**When would you stop training?** Cover the right side of the return curves after update 2,100. Pick a winner, then uncover the last 900 updates. [The sampling branch](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/reinforcement_learning/dqn_exp.py#L193-L209) changes which experiences enter [the same loss](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/reinforcement_learning/dqn_exp.py#L51-L58). Both agents collect 32 new transitions per update, but only one can revisit an earlier fall. Does your choice survive a change to seed 45?

## Watch the cart lose its balance

DQN needs Gymnasium to simulate the cart. Use `rl` instead of `pytorch` to install both PyTorch and Gymnasium. Training runs offline on CPU without a display or a dataset.

[CPU-only setup for Linux or Windows](../../getting-started.md#cpu-only-pytorch) · [Installation guide](../../getting-started.md#from-pypi) (choose `rl`)

```bash
python -m pip install "tinyexp[rl]"
python -m tinyexp.examples.reinforcement_learning.dqn_exp
```

After about 18 seconds, open `output/dqn_exp/cartpole.gif`. All three carts start with the same position, velocity, pole angle and angular velocity. A cart turns red and freezes if the pole tips more than 12° or the cart travels more than 2.4 metres from the centre. Each episode ends after at most 500 steps.

![From the same start, random pushes last 10 steps, the policy after 1,500 updates lasts 89 and the final policy lasts 144](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/b154d9aec235c0433dbc40deba5e5acf733bab21/docs/dqn-cartpole.webp)

Watch the cart on the right. It balances much longer than the random policy, but drifts all the way to the left boundary. **The cart has to keep the pole upright and stay on the track.** The animation shows the first starting state. Across all ten starts, random pushes earned 19.4 points on average and the trained policy earned 147.7.

## Turn off experience replay

```bash
python -m tinyexp.examples.reinforcement_learning.dqn_exp train_cfg.replay=false exp_name=fresh
```

Both carts take 96,000 steps. Every 32 new steps, the model learns from a batch of 32 transitions. Each transition records the state before a push, the action, the reward, the next state and whether the cart failed.

- **With replay**, keep the latest 10,000 transitions and draw 32 at random from the available history. Each transition can appear once per batch and again in later batches. A run of recent left pushes can share a batch with earlier right pushes.
- **Without replay**, use the latest 32 transitions exactly once. Consecutive steps often look alike and a whole batch can come from one episode.

Compare `output/dqn_exp/returns.png` with `output/fresh/returns.png`. With seed 42, the cart without replay averaged **141.4** at update 2,100, ahead of the cart with replay at **106.2**. After another 900 updates the score without replay fell to **25.5**. Picking a single intermediate evaluation could reverse the conclusion.

![Thin lines show five runs for each sampling method. The bold lines show the averages, ending at 93.8 with replay and 54.1 without it](../../assets/dqn-replay.png)

| Training seed | Replay | Latest batch only |
| ---: | ---: | ---: |
| 42 | 147.7 | 25.5 |
| 43 | 41.0 | 30.8 |
| 44 | 98.6 | 61.5 |
| 45 | 42.8 | 128.7 |
| 46 | 138.9 | 23.8 |
| **Mean** | **93.8** | **54.1** |

The table uses the final update. Each evaluation resets a separate environment with seeds 10000–10009 and picks the higher-valued action without exploration. `returns.csv` has a column for each start. The `random` row uses a random push at every step and `0` uses the untrained network. All runs share the same random baseline.

Replay finished ahead in four of five runs. To reproduce the exception, set `seed=45 exp_name=replay45` in the first training command and `seed=45 exp_name=fresh45` in the second. Both runs start with identical weights and use the same exploration schedule and number of updates. Once the policies choose different actions, they also encounter different states.

## How does a push get a value?

The deep Q-network (DQN) reads the four state variables and estimates the discounted total reward for each direction. The cart starts by pushing at random. Over the first quarter of training the chance of a random push falls linearly from 100% to 5%. Otherwise the cart picks the higher estimate.

Suppose the cart pushes left and the next state has estimates of 8 and 10. The model adjusts only its estimate for the left push it just took. If the cart is still balancing, the target is `1 + 0.99 × 10 = 10.9`. If it failed, the target is just 1. When the cart reaches the 500-step limit still balancing, the target still uses the next state from before the reset.

A copy of the model called the **target network** supplies the next-state estimates. It gets fresh weights every 25 updates. Try `train_cfg.target_interval=1 exp_name=sync_each_update` to refresh the copy after every update and compare the return curves.

## Try your own idea

[Install the editable source](../../getting-started.md#from-source) before changing the code.

**What if one transition can appear twice in a batch?** In `Exp.train` in `dqn_exp.py`, change `replace=False` to `replace=True` in `sample.choice`. Keep replay on and repeat the default CPU training command with `exp_name=dqn_replace`.

With seed 42, sampling with replacement led **104.8 to 28.1** at update 900, but finished behind **82.4 to 147.7** at update 3,000. Compare the full curves in `returns.png` and repeat with another seed before choosing a sampling rule.

## Reload the model and change the batch size

```bash
python -m tinyexp.examples.reinforcement_learning.dqn_exp mode=eval
python -m tinyexp.examples.reinforcement_learning.dqn_exp train_cfg.batch_size=16 train_cfg.updates=6000 seed=44 exp_name=small44
```

The first command loads the final weights from `output/dqn_exp/last.ckpt` and repeats the ten starts. Use `resume_from` to evaluate another checkpoint. The second command halves the batch size and doubles the updates for the same number of environment steps. It also refreshes the target network more often. Seed 44 scored 500 on all ten starts. Seeds 42, 43, 45 and 46 averaged 119.6, 11.9, 11.7 and 12.7 respectively. Seed 44 alone would give a misleading impression of stability.

We used one CPU thread per run on an Intel Xeon Silver 4314 with Python 3.12.10, PyTorch 2.11.0, Gymnasium 1.4.0, NumPy 2.2.6 and FP32. With seed 42 the default run took 17.87 seconds and peaked at 869 MiB RSS. Without replay it took 16.42 seconds and peaked at 824 MiB. We launched both runs together and timed each process from startup through training, evaluation, checkpointing and image export.
