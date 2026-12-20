# 关键词检测（KWS）

**加上洗碗声，你还能听清这个词吗？** 两段音频来自同一次录音。先听混音，再听原声。

[混入洗碗声](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/speech-yes-dishes.wav)

<audio controls preload="none" aria-label="混入洗碗声的口令" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/speech-yes-dishes.wav"></audio>

[原录音](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/speech-yes.wav)

<audio controls preload="none" aria-label="原始口令" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/speech-yes.wav"></audio>

说话人说的是 `yes`。只听原录音训练的模型把第一段听成了 `go`，第二段听对了。另一个模型在训练时听过流水声、健身车声等五种背景声，两段都听对了。**两个模型在训练时都没听过这段洗碗声。**

**关键词检测（Keyword Spotting，KWS）** 用来识别语音中出现的预设词。本实验中，模型要判断说话人说的是十个英语口令中的哪一个。

## 先用 CPU 跑通

在[源码仓库](../../getting-started.zh-CN.md#from-source)根目录运行。首次运行从 [Hugging Face](https://huggingface.co/datasets/zengarden/tinyexp-assets) 下载 50 条真实录音和两段背景声（共 1.2 MiB），校验 SHA-256 后缓存到 `~/.cache/tinyexp/`。之后可离线运行。

```bash
python -m pip install -e ".[pytorch]"
python -m tinyexp.examples.audio.speech_commands_exp
python -m tinyexp.examples.audio.speech_commands_exp mode=eval
```

如果训练机器不能联网，可先在别处[下载演示包](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/aa5c75fb72e018ff8635f154c9b4f9dcf7c87590/audio/speech_commands_demo.tar.gz)并解压。给训练和评估命令都加上 `data_cfg.root=/path/to/demo`，指向含 `testing_list.txt` 的目录。

每个词用 3 条录音训练、2 条测试。30 条训练录音组成一批，共更新 80 次。双线程 CPU 实测首次含下载 8.24 秒，缓存后 6.52 秒。打开 `output/speech_commands_exp/`，查看 `predictions.csv` 和 `confusion.png`，试听 `error_original.wav` 和 `error_noisy.wav`。`mode=eval` 会重载 `last.ckpt`，重新生成结果。

演示只用 20 条测试录音，适合检查流程。开头的听音例子和下面的准确率来自更大规模的对照实验。

## 用 10,000 条录音比较加噪效果（可选）

设置 `data_cfg.demo_data=false` 才会使用大数据集。首次运行下载 [Speech Commands v0.02](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz)（2.43 GB），校验后保留约 1.2 GiB。已有解压好的数据时，给下面的命令加上 `data_cfg.root=/path/to/speech_commands_v0.02`。

```bash
python -m tinyexp.examples.audio.speech_commands_exp data_cfg.demo_data=false exp_name=augmented
python -m tinyexp.examples.audio.speech_commands_exp data_cfg.demo_data=false train_cfg.add_noise=false exp_name=clean
```

[单文件实验](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/audio/speech_commands_exp.py)默认在每批随机打乱的录音中，给一半混入背景声，信噪比在 0 到 15 dB 之间均匀采样。第二次关掉加噪。两组使用相同的初始权重、录音顺序和更新次数。

每条测试录音都播放两遍，一遍保留原声，一遍混入固定的洗碗声片段。测试信噪比为 +5 dB，即一秒内语音的平均功率约为背景声的 3.16 倍。两组听到的混音完全相同。

| 训练种子 | 只用原声训练，测原声 | 加噪训练，测原声 | 只用原声训练，测混音 | 加噪训练，测混音 |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 94.82% | 94.35% | 66.72% | 80.88% |
| 43 | 94.99% | 94.53% | 69.39% | 78.72% |
| 44 | 94.99% | 94.31% | 69.88% | 79.33% |
| **平均** | **94.94%** | **94.40%** | **68.66%** | **79.64%** |

三个种子下，加噪训练都提高了混音准确率，平均提高 **10.98 个百分点**，原声准确率平均下降 **0.54 个百分点**。测试只用了一段洗碗声，换到街道或车厢里还需要另测。默认种子为 42。复测时给两条命令都加上 `seed=43`，并把 `exp_name` 分别改成 `aug43` 和 `clean43`。

## 哪些词容易听错？

打开 `output/augmented/confusion.png`。每行是真实口令，每列是模型在洗碗声下的预测。读 `no` 这一行，405 条中有 270 条听对了，99 条听成了 `go`。反过来，402 条 `go` 中只有 5 条听成了 `no`。

![加噪训练后在洗碗声下的混淆矩阵。对角线为识别正确的条数，最大的两类错误是将 no 和 down 听成 go。](../../assets/speech-commands.png)

用 `word` 和 `recording` 对齐两个输出目录的 `predictions.csv`。种子 42 下，混音中有 714 条从错变对，也有 137 条从对变错。开头的 `yes` 就是前者，可以在 `output/clean/` 中找到 `error_original.wav` 和 `error_noisy.wav`。`correct_*.wav` 是两遍都听对的例子。每组各取首个符合条件的例子，文件名相同也可能来自不同录音。

## 一秒录音怎样变成一个词？

我们按官方清单和文件名中 `_nohash_` 前的说话人编号划分数据，排除验证集说话人。训练集固定抽取每词 1,000 条，共 1,841 名说话人。测试集使用这十个词的全部 4,074 条测试录音，来自另外 239 名说话人。

每秒有 16,000 个采样点，短录音末尾补零。每次取 25 毫秒做频谱分析，向前移 10 毫秒，得到 98 帧。把每帧的能量汇总到 40 个梅尔频带，取对数后按整条录音归一化。三层一维卷积沿时间轴学习声音的变化，再对时间取平均，输出十个词的分数。

```bash
python -m tinyexp.examples.audio.speech_commands_exp mode=eval data_cfg.demo_data=false exp_name=augmented
```

这条命令重载 `output/augmented/last.ckpt`，重新生成预测、图片和音频。改成 `exp_name=clean` 可评估只用原声训练的模型。

双线程 Intel Xeon Silver 4314，PyTorch 2.11.0，FP32，每批 64 条，8 轮共 1,256 次更新。缓存数据后，种子 42 下两组同时启动，分别计时。加噪组用时 63.36 秒，峰值 RSS 1,410 MiB。原声组用时 59.22 秒，1,389 MiB。计时包括启动、训练、评估和导出。

音频来自 Pete Warden 和贡献者的 [Speech Commands](https://arxiv.org/abs/1804.03209)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可使用。原录音 `yes/03401e93_nohash_0.wav` 重存为一秒单声道 WAV。混音版加入 `doing_the_dishes.wav` 从采样点 190161 开始的一秒片段。
