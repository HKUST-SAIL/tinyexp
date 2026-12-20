# 自动语音识别（ASR）

**中间那个词连说了几次？** 先听这段 [YesNo 测试录音](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/asr-yesno.wav)。说话人用希伯来语说“否”和“是”，分别记作 `no` 和 `yes`。

<audio controls preload="none" aria-label="YesNo 测试录音" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/asr-yesno.wav"></audio>

```text
人工转写       no yes no no no yes yes no
CTC 解码       no yes no no no yes yes no
先删掉空白     no yes no       yes     no
```

中间是三个 `no`，后面还有两个 `yes`。同一个模型、同一段录音，只换了解码顺序，八个词就变成了五个。

**自动语音识别（Automatic Speech Recognition，ASR）** 把语音转写成文字。[关键词检测（KWS）](speech_commands.zh-CN.md)实验为每段录音选一个口令。这里要按顺序写下听到的每个词，包括重复的词。解码时不指定输出长度。

## 在 CPU 上训练和回放

在[源码仓库](../../getting-started.zh-CN.md#from-source)根目录运行。首次运行从 [OpenSLR](https://www.openslr.org/1/) 下载完整的 YesNo 数据集（4.5 MiB），校验 SHA-256 后缓存到 `~/.cache/tinyexp/waves_yesno/`。离线机器也可[预先下载](https://www.openslr.org/resources/1/waves_yesno.tar.gz)并解压，给命令加上 `data_cfg.root=/path/to/waves_yesno`。

```bash
python -m pip install -e ".[pytorch]"
python -m tinyexp.examples.audio.asr_exp
python -m tinyexp.examples.audio.asr_exp mode=eval
```

打开 `output/asr_exp/`。播放 `sample.wav`，对照 `path.png` 和 `transcripts.csv` 的第一条记录。`mode=eval` 重载 `last.ckpt`，重新生成这三个文件。

![每列为一次预测，颜色越深概率越高。中间三个橙色的 no 和后面两个绿色的 yes 都由灰色空白隔开。](../../assets/asr-ctc.png)

## 模型怎样学会数重复的词？

[实验代码](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/audio/asr_exp.py)从 8 kHz 录音中每隔 20 毫秒提取一帧 40 维 Log-Mel 特征。一维卷积每次看 21 帧，每隔 80 毫秒输出一列概率。灰色的 `blank` 表示这一步不写新词，发音期间也可以出现。

训练数据只有整句转写，没有词的起止时间。**CTC（连接时序分类）** 把所有能解码成目标句子的逐帧路径的概率加起来，训练时提高这个总概率。解码时，每列取概率最大的标签，先合并相邻相同的标签，再删除空白：

```text
no no _ no  →  no _ no  →  no no
```

如果先删掉 `_`，三个 `no` 就会连在一起，最后只剩一个。默认模型在 30 条测试录音上的**词错误率（WER）** 因此从 **0.42% 升到 42.50%**（1 次编辑变成 102 次）。

WER 是把预测改成参考转写所需的最少插入、删除、替换次数之和，除以参考词总数。打开 CSV 找到 `0_0_1_0_1_0_0_0.wav`：模型在句首多写了一个 `yes`，后面八个词都对，所以只算一次错误。整句完全正确的有 29/30 条。

## 只用三条录音训练会怎样？

```bash
python -m tinyexp.examples.audio.asr_exp data_cfg.train_size=3 exp_name=three
```

把 60 条录音按文件名排序后，用固定种子 42 打乱。前 30 条用于训练，小样本组只取其中前三条。后 30 条始终留作测试，共 240 个词。每组把训练录音组成一批，更新 100 次。下表只改变初始化种子，复测时给两条训练命令分别加上 `seed=43` 或 `seed=44`，另设 `exp_name` 保存结果。

| 初始化种子 | 3 条训练：WER | 整句全对 | 30 条训练：WER | 整句全对 |
| ---: | ---: | ---: | ---: | ---: |
| 42（默认） | 0.83% | 28/30 | 0.42% | 29/30 |
| 43 | 0.00% | 30/30 | 0.42% | 29/30 |
| 44 | 85.42% | 0/30 | 0.42% | 29/30 |

只看种子 43，会以为三条录音就够了。换成 44，训练 100 步后，开头那句话只转写出一个 `yes`。这三次试验里，用 30 条训练的结果更稳定。所有录音都来自同一个人，词表只有两个词，结果不能说明模型能听懂陌生人或自由对话。

实测环境：Intel Xeon Silver 4314，双线程，PyTorch 2.11，FP32。默认命令首次含下载 9.96 秒，缓存后 5.80 秒，缓存后峰值 RSS 847 MiB。计时包括启动、训练、评估和导出。

录音为 Kaldi 匿名贡献者提供的 [OpenSLR SLR1](https://www.openslr.org/1/) 原文件 `0_1_0_0_0_1_1_0.wav`。来源页注明可自由用于任何用途。
