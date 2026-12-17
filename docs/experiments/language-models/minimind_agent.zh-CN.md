# MiniMind 工具调用实验

计算 `(95 × 5) + (77 × 9)` 时，MiniMind 用工具算出了 `475` 和 `693`，却直接回答 `693`。两个乘积都对，为什么漏了最后的加法？

我们让 MiniMind-3 Dense 64M 学习同一批工具示范，比较监督微调（SFT）训练 2 轮和 4 轮的效果。下面是这道测试题的真实记录。

| 模型 | 前两次调用 | 拿到 `693` 之后 | 最终回答 |
| --- | --- | --- | --- |
| SFT 2 轮 | `multiply(95, 5)`、`multiply(77, 9)` | 停止调用 | `693` |
| SFT 4 轮 | `multiply(95, 5)`、`multiply(77, 9)` | `add(475, 693)` | `1168` |

## 多学两轮，模型能记得做加法吗？

每组都做相同的 48 道测试题。一步题只需算乘积，两步题要给乘积加上一个数，三步题要把两个乘积相加。**任务成功**要求用题中的数调用工具完成每一步，最后只回答正确整数。可以先算右边的乘积，也可以交换操作数。下图和表格记录了首次实验的结果。

![每档 16 道题。按一至三步排列，2 轮 SFT 完成 12、13、6 道，接续 GRPO 后完成 13、11、4 道。4 轮 SFT 完成 16、16、15 道，接续 GRPO 后完成 16、15、15 道。](../../assets/minimind-agent.png)

2 轮模型做错了 4 道一步题，每次都在拿到正确乘积后多算了一步或两步。三步题却常常停得太早，做错的 10 道中有 9 道直接回答了第二个乘积。**训练 4 轮后，三步题从 6/16 提高到 15/16。**

换个顺序还能答对吗？我们另取 24 道三步题，两个乘积都是三位数。每道题再交换左右两个乘法式，共 48 种写法。最后一列要求同一道题的两种写法都成功。

| 模型 | 算对两个乘积 | 算完两个乘积就停 | 任务成功 | 两种顺序都成功 |
| --- | ---: | ---: | ---: | ---: |
| SFT 2 轮 | 43/48 | 19/48 | 15/48 | 1/24 |
| SFT 4 轮 | 43/48 | 0/48 | 41/48 | 18/24 |
| SFT 4 轮 → GRPO | 43/48 | 0/48 | 41/48 | 17/24 |

两个 SFT 模型都有 43 次拿到了两个正确乘积。多学两轮后，模型更常把它们交给 `add`。

用相同种子重新训练，SFT 从 2 轮增加到 4 轮时，三步测试题从 5/16 提高到 13/16，换序测试从 12/48 提高到 33/48。换序测试中，4 轮模型有 9 次已经拿到了正确的和，却在最后一轮又请求调用 `add`。例如算出 `686 + 415 = 1101` 后，它又请求计算 `686 + 1101`。这次请求没有执行，因为 4 轮对话已经用完。

## 示范学会了，GRPO 还能学到什么？

GRPO 对每道训练题采样 4 次，比较这 4 次的奖励。工具返回最终目标值加 1 分，只回答正确整数加 2 分，耗尽轮数或 token 仍未答完扣 1 分。中间乘积没有单独的奖励。

首次从 4 轮 SFT 接着训练时，8 道三步题中有 7 道的奖励都是 `[3, 3, 3, 3]`，另 1 道是 `[0, 0, 0, 0]`。两种情况下，每次尝试的分数都等于组内均值，**相对优势都是零**。模型无法从这组奖励中判断哪次尝试更好。

复跑时，三步训练题中有 4 组出现了分差。例如 `(29 × 2) + (79 × 8)` 从四次零分变成了 `[3, 0, 3, 3]`。这次接续 GRPO 后，模型补上了两道题漏掉的加法，三步测试成绩从 13/16 提高到 15/16。换序测试中有 3 个回答由错变对，也有 3 个由对变错，仍是 33/48。两次实验只用了一个种子和一种中文问法，尚不能断定 GRPO 能稳定提高成功率。

## 复现实验

按[基础教程](minimind.zh-CN.md#compare-replies-on-cpu)安装依赖，在仓库根目录运行。想先用 CPU 读一次工具反馈，可以运行下面的命令。首次下载约 138 MB 的公开权重。第一题中，模型选了 `multiply`，却传入空参数 `{}`。对照 `turns` 和 `observations` 可以看到工具返回的错误。

```bash
ROOT=./output/minimind_agent_lab
OMP_NUM_THREADS=4 python -m scripts.minimind_agent baseline --root "$ROOT" --split validation --cpu
head -n 1 "$ROOT/baseline/validation.jsonl"
```

[实验脚本](https://github.com/HKUST-SAIL/tinyexp/blob/dev/scripts/minimind_agent.py)用种子 42 生成每档 32 道示范题、8 道 GRPO 训练题、6 道验证题和 16 道测试题。各集合之间的中间结果和答案互不重复。SFT 训练 1、2、4、8 轮分别完成 6、11、17、17 道验证题，因此默认用 4 轮。

在一张支持 BF16 的 CUDA 显卡上，两个 SFT 实验分别从同一份公开权重开始。每个 `sft_grpo` 都读取对应目录下的 `sft/last.ckpt`。评估统一用贪心解码，每题最多 4 轮，每轮最多生成 64 个 token。

```bash
export CUDA_VISIBLE_DEVICES=0
python -m scripts.minimind_agent sft --root "$ROOT/e2" --sft-epochs 2
python -m scripts.minimind_agent sft --root "$ROOT/e4"
for run in e2 e4; do
    python -m scripts.minimind_agent sft_grpo --root "$ROOT/$run"
    for method in sft sft_grpo; do
        python -m scripts.minimind_agent "$method" --root "$ROOT/$run" --split test
    done
    python -m scripts.minimind_agent sft --root "$ROOT/$run" --split paired
done
python -m scripts.minimind_agent sft_grpo --root "$ROOT/e4" --split paired
```

查看 `test.json` 的 `by_level` 和 `test.jsonl` 的逐题记录。`paired.json` 的 `both_orders` 统计换序前后都成功的题数。打开 `e4/sft_grpo/rewards.jsonl`，看看 `level` 为 3 的题中，有几道的四次 `scores` 不完全相同。

| 训练阶段 | 更新次数 | 耗时 | 峰值分配显存 |
| --- | ---: | ---: | ---: |
| SFT 2 轮 | 48 | 7.46 秒 | 1,969 MiB |
| SFT 4 轮 | 96 | 12.23 秒 | 1,969 MiB |
| 2 轮后追加 GRPO | 12 | 63.71 秒 | 4,699 MiB |
| 4 轮后追加 GRPO | 12 | 65.81 秒 | 4,508 MiB |

单张 RTX 4080，PyTorch 2.11.0+cu128、Transformers 4.57.6。SFT 每批 4 题，初始学习率 `1e-5`，余弦调度覆盖各自的全部训练步数。GRPO 训练一轮，每批 2 题，初始学习率 `1e-6`。耗时包含加载缓存权重和保存检查点。
