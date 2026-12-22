# DQN 倒立摆实验

[单文件实验](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/reinforcement_learning/dqn_exp.py) · [CartPole 规则](https://gymnasium.farama.org/environments/classic_control/cart_pole/) · [DQN 论文](https://doi.org/10.1038/nature14236)

**小车刚向左连推了几次，杆子开始往右倒。下一步该往哪边推？** 小车每走一步得 1 分，没有人告诉它哪一步推对了。让它翻看以前的经历，能比只看刚走过的 32 步学得更好吗？

**你会在哪一步停止训练？** 先遮住回报曲线第 2,100 次更新之后的部分，选出赢家，再看最后 900 次更新。[取样分支](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/reinforcement_learning/dqn_exp.py#L193-L209)决定哪些经历进入[同一个损失函数](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/reinforcement_learning/dqn_exp.py#L51-L58)。两组每次都收集 32 条新经历，但只有一组能重新学习之前的失败。换到种子 45，你还会选同一组吗？

## 先看小车怎样失去平衡

DQN 还需要 Gymnasium 来模拟小车。用 `rl` 代替 `pytorch` 就能一起装好。之后可用 CPU 离线训练，无需显示器或数据集。

[Linux 或 Windows 仅装 CPU 版](../../getting-started.zh-CN.md#cpu-only-pytorch) · [安装指南](../../getting-started.zh-CN.md#from-pypi)（选择 `rl`）

```bash
python -m pip install "tinyexp[rl]"
python -m tinyexp.examples.reinforcement_learning.dqn_exp
```

约 18 秒后打开 `output/dqn_exp/cartpole.gif`。三辆小车从同一个位置、速度、杆角和角速度出发。杆子倾斜超过 12° 或小车离中心超过 2.4 米就会失败，画面变红并停住。坚持到 500 步就结束这一局。

![从同一起点出发，随机推的小车走了 10 步，训练 1,500 次后走了 89 步，训练 3,000 次后走了 144 步](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/b154d9aec235c0433dbc40deba5e5acf733bab21/docs/dqn-cartpole.webp)

注意最右边的小车。它比随机策略坚持得久得多，却一路滑到左边界。**会把杆子扶起来，还得学会把车留在轨道上。** 动画只取第一个起点。在全部 10 个起点上，随机策略平均得到 19.4 分，训练后的模型得到 147.7 分。

## 关掉经验回放

```bash
python -m tinyexp.examples.reinforcement_learning.dqn_exp train_cfg.replay=false exp_name=fresh
```

两次都让小车走 96,000 步，每收集 32 条新经历就用 32 条经历更新一次模型。每条经历记录推车前的状态、动作、奖励、推车后的状态和是否失败。

- **开启回放**时，保留最近 10,000 条经历，从已有记录中随机抽 32 条。同一批内不重复，跨批可以再次抽到。这样，刚才一直往左推的经历可以和早先往右推的经历一起出现。
- **关闭回放**时，只用刚收集的 32 条，每条恰好用一次。连续几步常常很相似，一批里可能全是同一局的经历。

比较 `output/dqn_exp/returns.png` 和 `output/fresh/returns.png`。种子 42 下，关掉回放后第 2,100 次更新的平均分达到 **141.4**，当时开启回放只有 **106.2**。再训练 900 次，关闭回放的一组降到了 **25.5**。只看中途某一次评估，很容易得到相反的结论。

![两种取样方法各跑五次，细线是各次结果，粗线是五个种子的平均分。开启回放最终平均 93.8 分，关闭为 54.1 分](../../assets/dqn-replay.png)

| 训练种子 | 开启回放 | 关闭回放 |
| ---: | ---: | ---: |
| 42 | 147.7 | 25.5 |
| 43 | 41.0 | 30.8 |
| 44 | 98.6 | 61.5 |
| 45 | 42.8 | 128.7 |
| 46 | 138.9 | 23.8 |
| **平均** | **93.8** | **54.1** |

表中取最后一次更新，在独立环境中固定用种子 10000–10009 重置小车，关闭探索，每次都选模型估值较高的动作。`returns.csv` 逐列列出每个起点的得分。`random` 是每一步随机推，`0` 是尚未训练的网络。各组共用随机策略基线。

五次里四次开启回放得分更高，种子 45 是例外。可以在两条训练命令中分别指定 `seed=45 exp_name=replay45` 和 `seed=45 exp_name=fresh45` 复现。两组初始化、探索计划和更新次数相同。一旦学到的动作不同，小车随后看到的状态也会不同。

## 模型怎样给一次推车打分？

深度 Q 网络（DQN）读入小车和杆子的四个状态量，输出向左、向右各自预计能拿到的折扣总分。训练开始时随机推，在前四分之一的更新中把随机动作概率从 100% 线性降到 5%，其余时候选估值更高的方向。

假设这一步向左推，下一状态两个方向的估值是 8 和 10。模型只修正刚才向左的估值。只要没有失败，目标就是 `1 + 0.99 × 10 = 10.9`。失败时只剩这一步的 1 分。到第 500 步仍然平衡时，环境因为计时结束而重置，计算目标时仍然使用重置前的下一状态。

下一状态的估值来自一份每 25 次更新才同步的网络副本，叫作**目标网络**。试试 `train_cfg.target_interval=1 exp_name=sync_each_update`，让副本每次都跟着变，再观察回报曲线。

## 试试自己的想法

修改代码前，先[以可编辑方式安装源码](../../getting-started.zh-CN.md#from-source)。

**同一批里可以重复抽到一条经验，会怎样？** 在 `dqn_exp.py` 的 `Exp.train` 里，把 `sample.choice` 的 `replace=False` 改成 `replace=True`。保持经验回放开启，在默认 CPU 训练命令后加上 `exp_name=dqn_replace`，重新训练。

固定种子 42，第 900 次更新时，有放回采样的平均得分以 **104.8 对 28.1** 领先。到第 3,000 次更新，却以 **82.4 对 147.7** 落后。看完两份 `returns.png` 里的完整曲线，再换一个种子对比，看看你会选哪种采样方式。

## 重载模型和改变批大小

```bash
python -m tinyexp.examples.reinforcement_learning.dqn_exp mode=eval
python -m tinyexp.examples.reinforcement_learning.dqn_exp train_cfg.batch_size=16 train_cfg.updates=6000 seed=44 exp_name=small44
```

第一条命令从 `output/dqn_exp/last.ckpt` 加载最终权重，重新评估 10 个起点。也可以用 `resume_from` 指定其他权重。第二条保持交互总步数不变，批大小减半，更新次数翻倍，目标网络同步也更频繁。种子 44 的 10 局全部拿满 500 分。同一配置下，种子 42、43、45、46 分别得到 119.6、11.9、11.7、12.7 分。单看种子 44 会高估这套设置的稳定性。

单线程 Intel Xeon Silver 4314，Python 3.12.10、PyTorch 2.11.0、Gymnasium 1.4.0、NumPy 2.2.6，FP32。种子 42 默认运行用时 17.87 秒，进程峰值 RSS 869 MiB。关闭回放用时 16.42 秒，824 MiB。两组同时启动，分别计时，包含进程启动、训练、评估、保存模型和导出图像。
