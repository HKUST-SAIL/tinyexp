# 怎样教一个小型语言模型按要求回答问题？

[用 Colab 做加法实验](minimind_arithmetic.zh-CN.md) · [上游代码](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98) · [上游权重](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91)

[MiniMind](https://github.com/jingyaogong/minimind) 是 Jingyao Gong 和其他贡献者开发的小型语言模型。它的基础模型已经练习过续写文章。怎样让它看懂问题，还能按指定格式回答？一种办法是给它看示范对话，让它模仿其中的好回答。这叫**监督微调（SFT）**。

下面先用 CPU 比较微调前后两个公开模型的回答。如果想了解基础模型怎样学习续写，也可以[用一张显卡从零训练它](minimind_pretrain.zh-CN.md)。

**如果要求只回答一个数字，模型答对了还写了解释，算成功吗？** 在这个实验里，算术正确和遵守格式是两件事。先在 CPU 上看看模型实际说了什么，再决定怎样教它。

<a id="compare-replies-on-cpu"></a>

## 先用 CPU 问三个问题

首次运行下载两份公开权重，合计约 275 MB。无需训练或下载奖励模型。pip 安装的 wheel 不含 `scripts/`，请先克隆 `v0.3.1` 标签对应的源码，在仓库根目录新建 Python 3.12 虚拟环境。下文命令都在这里运行。本地 MiniMind 固定使用 Transformers 4.57.6，不要与 Wan 或 Colab 共用环境。

```bash
git clone --depth 1 --branch v0.3.1 https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python3.12 -m venv ~/.venvs/tinyexp-minimind
source ~/.venvs/tinyexp-minimind/bin/activate
python -m pip install -e ".[pytorch]" "transformers==4.57.6"
python -m scripts.compare_minimind
python -m scripts.compare_minimind --prompt "请只回答一个数字：3 加 5 等于几？"
```

| 相同输入 | 基础模型 | 上游 SFT 模型 |
| --- | --- | --- |
| 请只回答一个数字：3 加 5 等于几？ | 重复 `3 加拿大` 直到长度上限 | `3 + 5 = 8`，随后又输出 `答案是 **8**。` |
| 把“早上好”翻译成英文。 | 只有换行 | `“早上好”翻译成英文是“Beginning of the day”。` |
| 用一句话解释为什么会下雨。 | 只有换行 | 以 `下雨的原因主要有以下几点：` 开始列举，达到长度上限 |

第一题答对但多写了内容；第二题没有给出常用问候语 “Good morning”；第三题没有遵守一句话的限制。这些是两个公开模型的回答摘录，**不是用仓库里四条数据训练出来的效果**。

[对比脚本](https://github.com/HKUST-SAIL/tinyexp/blob/dev/scripts/compare_minimind.py)统一使用聊天模板、`open_thinking=False` 和贪心解码，最多生成 48 个新 token。`EOS` 表示模型主动结束，`limit` 表示被截断。实测环境为 PyTorch 2.11.0 CPU、Transformers 4.57.6。基础模型未针对聊天模板做指令微调。三道题不在内置样本里，但无法排除上游训练见过这些题。这里观察的是这套模板下的行为，不是通用能力排名。

<a id="choose-a-training-signal"></a>

## 模型从哪里获得反馈？

先用示范对话做 SFT。有了 SFT 权重，可以按手头的数据选择一种方法继续训练。比如，有人给两个回答排过名，就可以用 DPO。如果有能核对答案的工具，还可以给模型使用工具的过程打分。

| 方法 | 内置数据 | 一次更新依据什么？ |
| --- | --- | --- |
| [SFT](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_sft_exp.py) | [4 条示范对话](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/assets/minimind/sft_smoke.jsonl) | 给出 `2+2? → 4`，学习在助手回答位置预测正确 token。 |
| [DPO](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_dpo_exp.py) | [4 对偏好回答](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/assets/minimind/dpo_smoke.jsonl) | 同一问题下，标注 `4` 优于 `5`。相对冻结参考模型，提高偏好回答的对数概率差，不需要奖励模型。 |
| [PPO](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_ppo_exp.py) | [4 条提示](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/assets/minimind/rlaif_smoke.jsonl) | 每题生成 1 条回答。奖励模型打分，另训练一个价值模型，估计每一步比预期好多少。 |
| [GRPO](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_grpo_exp.py) | 同一组 4 条提示 | 每题生成 6 条回答，按组内均值和标准差归一化奖励，不单独训练价值模型。 |
| [Agentic RL](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_agent_exp.py) | [4 道乘法题](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/assets/minimind/agent_smoke.jsonl) | 每题让模型尝试 4 次，用 GRPO 比较每次尝试的总分。工具算对和最终按要求答对分别得分。 |

PPO 和 GRPO 都先去掉对话末尾的助手回答，再让模型生成。两者使用同一套奖励规则：[InternLM2](https://huggingface.co/internlm/internlm2-1_8b-reward/tree/25f3593492ab4625ce00fce8c5e67802d6e702ca) 的分数截断到 `[-3, 3]`，再加长度、格式奖励，扣除重复片段的惩罚。长度奖励可能偏好更长的回答，不等于更好的指令遵循。加载奖励模型会执行其自定义 Python 代码，请只使用可信来源。

<a id="train-with-a-tool"></a>

## 工具算出了 186，模型会只回答 186 吗？

实测中，MiniMind 调用 `multiply(31, 6)` 得到了 `186`。它又调用了一次工具，最后回答 `The product of 31 × 6 is 186.`。这句话算对了，但题目要求只写整数，因此它只拿到调用工具的 1 分，没拿到最终答案的 2 分。

用[前面配好的环境](#compare-replies-on-cpu)和一张支持 BF16 的 CUDA 显卡就能试。示例默认从公开的 SFT 权重开始，乘法和评分都在本地完成，无需下载奖励模型。

```bash
python -m tinyexp.examples.language_models.minimind.minimind_agent_exp mode=help
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_agent_exp launcher=mp
```

每轮模型可以把两个整数交给 `multiply`，也可以直接回答。工具把结果交还给模型，模型再决定下一步。一次尝试中发生的调用、工具反馈和回答合起来叫一条**轨迹**。GRPO 比较同一道题的 4 条轨迹，训练模型生成调用和回答。工具反馈和每轮结束标记只留在上下文里，不参与损失计算。

打开 `./output/minimind_agent_exp/log.txt`。每次更新处理 2 道题，共 8 条轨迹。训练结束后，同目录的 `last.ckpt` 保存模型权重和训练状态。

| 一条轨迹中发生了什么？ | 日志中的轨迹数 | 每条得分 |
| --- | --- | ---: |
| 工具至少一次返回正确结果 | `tool_hits` | +1 |
| 最终只回答了正确整数 | `answer_hits` | +2 |
| 用完轮数或 token 仍未答完 | `unfinished` | −1 |

同一条轨迹的分数相加。如果拿到 `186` 后一直调用工具，直到用完轮数，就得 0 分。实测的 16 条轨迹里，7 条从工具拿到了正确结果，9 条用完轮数或 token，没有一条最终只回答了正确整数。前两项可以重叠。`tool_observations` 则统计收到工具反馈的总次数，报错也算。

试着在训练命令末尾加上 `reward_cfg.tool_reward=0 exp_name=no_tool_bonus`。哪些轨迹还能得正分？如果 `adv_std=0`，说明每道题的 4 条轨迹都同分，GRPO 无法从奖励中判断哪条更好。

如果需要先算两个乘积再相加呢？在[工具调用实验](minimind_agent.zh-CN.md)中，看看多学两轮示范后，模型能否记得做最后的加法。

想换题时，把 `dataloader_cfg.data_path` 指向每行一道题的 JSONL 文件。模型看到 `messages`，评分时用 `gt` 核对答案。

```json
{"messages":[{"role":"user","content":"请调用 multiply 计算 17 × 6，最后只回答一个整数。"}],"gt":"102"}
```

默认最多生成 3 轮（`rollout_cfg.max_turns`），每轮最多 128 个新 token（`rollout_cfg.max_gen_len`）。整条轨迹最多 1,024 个 token（`dataloader_cfg.max_seq_len`），包括提示和工具反馈。

## 从同一份 SFT 权重分支

TinyExp 使用 [MiniMind](https://github.com/jingyaogong/minimind) 的 Apache-2.0 代码。默认 SFT 从 `pretrain_768.pth` 开始，用 4 条对话训练 5 轮。LoRA、DPO、PPO、GRPO 和 Agentic RL 默认从公开的 `full_sft_768.pth` 开始，**不会自动接上你的 SFT**。

准备一张支持 BF16 的 CUDA 显卡和 CUDA 版 PyTorch。在上面的虚拟环境中安装 `datasets`，再用四条示范对话训练 SFT。

```bash
python -m pip install "datasets==3.6.0"
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_sft_exp launcher=mp
```

只有 PPO 和 GRPO 示例需要额外安装奖励模型依赖，首次还会下载奖励权重。下面用 `model_cfg.pretrain_path` 指定自己的 SFT 检查点，每个分支都新建优化器。前三个分支用相同的聊天问题比较回答。工具示例的结果单独记录在 `./output/from_sft_agent/log.txt`。

```bash
python -m pip install "sentencepiece==0.2.1" einops
export CUDA_VISIBLE_DEVICES=0
SFT=./output/minimind_sft_exp/last.ckpt
python -m tinyexp.examples.language_models.minimind.minimind_dpo_exp model_cfg.pretrain_path="$SFT" exp_name=from_sft_dpo
python -m tinyexp.examples.language_models.minimind.minimind_ppo_exp model_cfg.pretrain_path="$SFT" exp_name=from_sft_ppo
python -m tinyexp.examples.language_models.minimind.minimind_grpo_exp model_cfg.pretrain_path="$SFT" exp_name=from_sft_grpo
python -m scripts.compare_minimind "$SFT" ./output/from_sft_dpo/last.ckpt ./output/from_sft_ppo/last.ckpt ./output/from_sft_grpo/last.ckpt
python -m tinyexp.examples.language_models.minimind.minimind_agent_exp model_cfg.pretrain_path="$SFT" exp_name=from_sft_agent
```

<a id="train-and-merge-a-lora-adapter"></a>

### 只训练少量参数，再把它们合并到模型中

如果想保留原模型的权重，可以训练一小组额外的参数来调整回答。这组参数叫作低秩适配器（LoRA）。在上面做 SFT 的环境里，先用内置的 4 条对话训练适配器，再用 CPU 将它合并到基础模型中。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tinyexp.examples.language_models.minimind.minimind_lora_exp launcher=mp
python -m tinyexp.examples.language_models.minimind.minimind_lora_exp mode=merge resume_from=./output/minimind_lora_exp/last.ckpt
```

`last.ckpt` 保存适配器和训练状态，同一目录中的 `merged.pth` 保存合并后的完整模型权重。训练和合并时要使用相同的基础权重和 LoRA 配置。只加载可信来源的检查点。

## 权重变了，回答为什么没变？

本地 SFT 只用 4 条示范对话做了 5 次更新，训练损失从 6.4770 降到 0.4520。我们核对了三个分支的初始检查点 SHA-256，确认起点一致。三组训练后的参数都与起点不同，但**本地 SFT、DPO、PPO、GRPO 对上面三道题都只输出换行，直到 48 个 token 用完**。不能把上游 SFT 的回答当成本地训练的结果。

再做一个只改输入格式的对照。即使 `open_thinking=False`，分词器也会在助手回答前插入一个空的 `<think>` 块。[训练预处理](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/dataset.py)有时会移除这段内容。保留原问题和模型，只删去这个末尾标记：

```bash
python -m scripts.compare_minimind --strip-empty-think ./output/minimind_sft_exp/last.ckpt ./output/from_sft_dpo/last.ckpt ./output/from_sft_ppo/last.ckpt ./output/from_sft_grpo/last.ckpt
```

| 问题 | 去掉空标记后，四个本地模型的共同回答 | 观察 |
| --- | --- | --- |
| 3 加 5，只回答一个数字 | `3 加 5 等于 8。`（9 token，EOS） | 算对了，但没遵守格式 |
| 把“早上好”译成英文 | `你好`（2 token，EOS） | 没有译成英文 |
| 用一句话解释下雨 | 重复 `雨水`（48 token，截断） | 没有解释原因 |

这三道题里，改动输入模板比几次参数更新更明显地改变了贪心回答。这个观察不能推广到其他模型或任务，也不能说明删掉标记总是更好。

<a id="what-did-the-runs-cost"></a>

## 单卡实测成本

单张 RTX 4080、PyTorch 2.11.0+cu128、Transformers 4.57.6、种子 42。使用内置样本和已缓存权重，各组独立进程运行两次。每种方法的两次策略权重逐张量一致。

| 方法 | 策略更新数 | 首次 / 复跑（秒） | 复跑训练循环（秒） | 每秒更新数 | 峰值分配显存（GiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT | 5 | 5.00 / 2.96 | 0.60 | 8.32 | 2.31 |
| DPO | 2 | 3.63 / 3.18 | 0.50 | 4.04 | 1.51 |
| PPO | 4 | 24.69 / 10.57 | 2.75 | 1.46 | 5.67 |
| GRPO | 2 | 8.90 / 8.85 | 3.96 | 0.50 | 5.58 |
| Agentic RL | 2 | 18.01 / 17.01 | 12.58 | 0.16 | 3.46 |

总耗时从 `Exp.run()` 开始，包含模型加载和保存，不含导入和下载。训练循环从首次构建训练加载器到保存前，两端同步 CUDA。吞吐量用未取整的循环时间计算。峰值显存是 PyTorch 分配的张量内存，不是最低显卡要求。

PPO 生成 4 条回答、215 个 token（78.2 token/秒），GRPO 生成 24 条、1,487 个 token（375.4 token/秒）。Agentic RL 逐条生成 16 条轨迹，模型共回答或调用工具 34 轮，生成 1,224 个 token（97.3 token/秒）。每轮最多生成 128 个新 token，统计包含首次 EOS，排除填充和工具反馈。计时包括打分和优化。

PPO 两批平均奖励分别为 −2.1572、−1.6938，GRPO 为 −2.2135、−1.9593，Agentic RL 使用本地评分，分别为 0 和 −0.25。两批题目不同，这些训练记录只能说明模型在当时的题目上如何作答。
