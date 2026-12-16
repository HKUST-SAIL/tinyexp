# MiniMind 加法实验

[English](minimind_arithmetic.md) · **[在 Colab 打开 Notebook](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/dev/notebooks/minimind_arithmetic.ipynb)** · [查看 720 道题](https://huggingface.co/datasets/zengarden/tinyexp-minimind-arithmetic) · [MiniMind 基础教程](minimind.zh-CN.md)

[MiniMind](https://github.com/jingyaogong/minimind) 是 Jingyao Gong 和其他贡献者开发的小型语言模型。做加法时，它会不会先学会「只写一个数」，再学会算对？先在 Colab 改一次评分规则，再用本地 CPU 问一道题。最后一节介绍怎样在 GPU 上复现实验。

<a name="try-the-arithmetic-lab-on-cpu"></a>

## 在 Colab 改一次奖励

新建 CPU 运行时，选择「全部运行」。Colab 使用 Transformers 5.24.1+ 和 Hugging Face Hub 1.32+，首次下载约 138 MB 的上游 SFT 权重。默认先用 128 道示范题训练两轮（SFT），再用固定的 16 道训练题做 4 次 GRPO 更新，每题比较 4 条回答。每次试验从选定的起点重新开始，固定用 80 道验证题评估，不碰 GPU 实验的测试集。

看图时先比较 `Integer only`（只写整数）和 `Both`（格式和答案都对）。`Hit token limit` 表示生成到上限仍未主动结束，越少越好。训练时看 `Groups with unequal rewards`：即使平均奖励很高，四条回答同分时，GRPO 也无法从中判断哪条更好。

每次只改一个条件：

1. 把第 2 节的 `numeric_weight` 从 2 调到 0，保留 `format_weight` 为 1，重跑第 2、3 节。对 `37 + 6`，现在 `42` 和 `43` 都得 1 分。
2. 恢复默认奖励，重跑第 2 节。取消勾选 `use_examples`，重跑第 3 节。还有几组回答能拉开分差？
3. 重新勾选 `use_examples`，修改 `training_examples`，重跑第 1、3 节。题数增多时，SFT 更新次数也会增加。还可以单独把第 3 节的 `max_new_tokens` 从默认的 16 调高，同时放宽训练采样和评估的长度限制。

### 用本地 CPU 问一道题

pip 安装的 wheel 不含 `scripts/`。请先克隆 `dev` 分支，在仓库根目录新建 Python 3.12 虚拟环境。本地 MiniMind 固定使用 Transformers 4.57.6，不要与 Wan 或 Colab 共用环境。如果已按[基础教程](minimind.zh-CN.md)配好环境，只需运行最后一行。

```bash
git clone --branch dev https://github.com/HKUST-SAIL/tinyexp.git
cd tinyexp
python3.12 -m venv ~/.venvs/tinyexp-minimind
source ~/.venvs/tinyexp-minimind/bin/activate
python -m pip install -e ".[pytorch]" "transformers==4.57.6"
python -m scripts.compare_minimind --prompt "计算 63 + 3，只输出一个整数。"
```

首次下载两份公开权重，合计约 275 MB。这里只对比回答，不训练，最多生成 48 个新 token，比完整实验的 16 个更宽松。看看模型是否答出 `66`，以及答完是否停下。

<a name="arithmetic-benchmark"></a>

## 加法实验

**以下是旧版 GPU 实验的结果。** 当时训练用的数值评分较宽松，用正则从整段回答中提取唯一的数值串。本轮只用新规则复核了原始的 1,024 条测试回答（8 组 × 128 道），表中计数不变，没有重新训练。现在重跑时奖励也会使用新规则，训练结果可能不同。

**答得像一个数字，不等于算对了。** 用 512 道加法题做 SFT 后，128 道测试题全部只输出整数，但只算对了 20 道。接着训练 PPO 或 GRPO，各自答对 33 道，只有 25 道是共同答对的。

![将正确答案分成不进位和进位两组：后续 PPO 与 GRPO 的提升主要集中在不进位题。](assets/minimind-arithmetic.png)

先看第一道测试题：`计算 63 + 3，只输出一个整数。` 上游模型开始介绍 Python 解法。算术 SFT、SFT 后接 DPO 和 PPO 都答 `69`，接 GRPO 答 `66`。再看全部 62 道进位题，接 PPO 只对了 4 道，接 GRPO 只对了 2 道。连“忽略第二个数，一律加 5”都能在整个测试集上答对 19 道。**这个小实验不能证明模型学会了通用加法。**

### 为什么分两组？

第一组从同一份上游 `full_sft_768.pth` 分别训练四种方法。看验证结果和训练日志时发现，直接训练 PPO 和 GRPO 的 128 个批次平均奖励全部为零。于是增加第二组，从同一个算术 SFT 检查点分别训练三个分支。两组设置固定后才评估测试集。第二组多看了两轮示范，不能解读为等预算排名。

| 方法 | 数值命中 | 格式合规 | 两者都满足 | 更新数 | 耗时 | 峰值分配显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上游 SFT，未做算术训练 | 0 | 0 | 0 | 0 | 不适用 | 不适用 |
| 算术 SFT | 20 | 128 | 20 | 128 | 11.13 秒 | 1,268 MiB |
| 直接 DPO | 0 | 0 | 0 | 128 | 11.31 秒 | 1,547 MiB |
| 直接 PPO | 0 | 0 | 0 | 256 | 55.18 秒 | 2,559 MiB |
| 直接 GRPO | 0 | 0 | 0 | 128 | 35.35 秒 | 2,174 MiB |
| 算术 SFT → DPO | 24 | 128 | 24 | 128 | 11.81 秒 | 1,547 MiB |
| 算术 SFT → PPO | 33 | 128 | 33 | 256 | 41.37 秒 | 2,543 MiB |
| 算术 SFT → GRPO | 33 | 128 | 33 | 128 | 18.61 秒 | 1,964 MiB |

前三个指标的分母都是 128。后续分支只列新增成本，算总耗时还要加上 11.13 秒的 SFT。单张 RTX 4080，PyTorch 2.11.0+cu128、Transformers 4.57.6，权重已缓存，`Exp.run()` 前后同步 CUDA，包含加载和保存。单次测量，不代表稳定吞吐量。

直接训练 PPO 和 GRPO 时，两者各有 128 批，**每一批的平均有效回复长度都恰好是 16 个 token**，等于生成上限。先解释的模型可能还没来得及作答。旧记录没有保留结束标记（EOS）信息，第 16 个 token 也可能恰好是 EOS，因此不能断定全部被截断，也无法还原截断率。零命中不等于完全不会算术。

### 怎样打分？

两位数 10–89 加一位数 1–9，共 720 个不同算式。种子 42 打乱后，训练 512 道、验证 80 道、测试 128 道。各集合的操作数对不重复，但无法排除上游预训练见过同样的题。统一使用 `open_thinking=False`，测试时贪心解码。

- 现在的数值命中：规范整数必须等于正确答案。允许两端空白、单个结尾句号（`.` 或 `。`），也允许 `Answer:` 或 `答案是` 这样的明确前缀。规则从头到尾匹配整段回答，不做语义判断。对 `63 + 3`，`答案是66。` 命中，`不是66` 不命中。
- 格式合规：整段回答只能是规范的无符号 ASCII 整数，不带空白、标点或多余前导零。`69` 只得格式分，`66` 两项都得分。
- SFT 直接示范正确整数。DPO 的反例一半是差 1 的错误整数，另一半是多说了一句话的正确答案。
- PPO 和 GRPO 不调用奖励模型，直接用 `2 × 数值命中 + 格式合规` 打分。算术 SFT 后，两者 128 批的平均奖励均为正，但同组回答如果同分，GRPO 仍得不到相对优势信号。

<a name="reproduce-the-benchmark"></a>

### 复现加法实验

在上面的本地环境中使用 CUDA 版 PyTorch 和一张支持 BF16 的 GPU，评估也需要 CUDA。完整实验输出实测 6.5 GiB，建议**至少预留 8 GiB**，不含模型缓存和环境。[实验脚本](https://github.com/HKUST-SAIL/tinyexp/blob/dev/scripts/minimind_arithmetic.py)在本地生成题目并打分，无需 `datasets` 或奖励模型权重。

在仓库根目录运行，选择新的输出目录。每阶段 2 轮，每批 8 题。SFT 初始学习率 `1e-5`，其他策略 `1e-6`；PPO 每批更新两次，GRPO 每题采样四次。

```bash
export CUDA_VISIBLE_DEVICES=0
ROOT=./output/minimind_addition
python -m scripts.minimind_arithmetic baseline --root "$ROOT" --split validation
for method in sft dpo ppo grpo; do
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT"
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --split validation
done
for method in dpo ppo grpo; do
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --after-sft
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --after-sft --split validation
done
```

固定设置后，在同一个终端里继续运行，沿用 `ROOT`。`--after-sft` 从 `sft/last.ckpt` 开始，结果分别写入 `sft_dpo`、`sft_ppo`、`sft_grpo`。只加载可信来源的检查点。

```bash
for method in baseline sft dpo ppo grpo; do
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --split test
done
for method in dpo ppo grpo; do
    python -m scripts.minimind_arithmetic "$method" --root "$ROOT" --after-sft --split test
done
```

各组的 `test.jsonl` 保留操作数、原始回答和三项评分。`generated_tokens` 包含首次 EOS，不含后续填充。只有达到上限仍未生成 EOS 时，`hit_token_limit` 才为真。脚本会输出这类回答的占比，即截断率。
