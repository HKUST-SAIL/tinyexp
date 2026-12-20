# 语音合成（TTS）

**听写全对，两段声音就一样吗？** 下面两段合成语音读的是同一句 `no yes no no no yes yes no`。注意听中间连续三个 `no` 的音色。

[A · 直接生成波形](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-zero-phase.wav)

<audio controls preload="none" aria-label="零相位合成语音" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-zero-phase.wav"></audio>

[B · 迭代恢复相位](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-speech.wav)

<audio controls preload="none" aria-label="恢复相位后的合成语音" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-speech.wav"></audio>

[上一节的语音识别模型（ASR）](asr.zh-CN.md)把两段都听写对了。这里把任务反过来：**语音合成（Text-to-Speech，TTS）** 从文字生成语音。两段使用同一个模型预测的频谱，音量按均方根匹配，区别在于怎样把频谱还原成波形。

## 让模型读一句新话

在[源码仓库](../../getting-started.zh-CN.md#from-source)根目录运行。训练复用 ASR 缓存；首次使用时下载 [OpenSLR YesNo](https://www.openslr.org/1/)（4.5 MiB），校验后放在 `~/.cache/tinyexp/waves_yesno/`。已有解压好的数据可加 `data_cfg.root=/path/to/waves_yesno`。

```bash
python -m pip install -e ".[pytorch]"
python -m tinyexp.examples.audio.tts_exp
```

打开 `output/tts_exp/`，依次播放 `zero_phase.wav` 和 `speech.wav`。再试试换一句话：

```bash
python -m tinyexp.examples.audio.tts_exp mode=eval 'text="yes no no yes"'
```

这条命令只需要 `last.ckpt`，离线即可合成。它会覆盖两段音频和 `spectrogram.png`。可以输入 1 到 32 个用空格隔开的 `yes` 或 `no`。这两个标签对应希伯来语发音。数据只有一名说话人，每个词分配固定时长，适合观察语音合成的步骤。

## 从文字到波形

[实验代码](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/audio/tts_exp.py)沿用 ASR 的训练和测试划分。训练时，在录音里找八个相互隔开的能量峰，按顺序与八个词配对。30 条训练录音中有一条只找到七个峰，跳过后剩 29 条，共 232 个词。开头这句话来自测试集，合成时只输入文字。

模型把每个词和左右相邻词一起编码，预测 56 帧对数幅度谱，每帧相隔 10 毫秒。**幅度**描述各频率的强弱，**相位**决定这些振动如何叠加。同一时刻会落在多个重叠的分析窗口里，如果所有相位都设为零，窗口之间就可能互相抵消。

![从上到下是模型预测的幅度谱、零相位波形的幅度谱和迭代 32 次后的幅度谱。第三行比第二行保留了更多第一行的亮纹。](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-spectrogram.png)

图中从左到右是时间，从下到上是频率。第一行是模型的预测。第二行是把 A 重新变回频谱的结果。看第二个词 `yes`，中间的亮纹淡了很多。**Griffin–Lim** 每轮从当前波形重新估计相位，配回模型预测的幅度，再生成波形。第三行是 B 迭代 32 次后的结果。

## 用 ASR 回听 30 条新句子

如果已有 `output/asr_exp/last.ckpt`，可跳过第一条命令。

```bash
python -m tinyexp.examples.audio.asr_exp
python -m tinyexp.examples.audio.tts_exp mode=eval asr_checkpoint=output/asr_exp/last.ckpt
```

`roundtrip.csv` 记录了每句话的输入、ASR 转写、词错误数和频谱距离。把预测幅度谱与合成音频的幅度谱分别归一化到单位长度，再算欧氏距离。越小表示还原得越接近模型预测，**衡量的是波形重建，不是与真人声音的相似度**。

| TTS 种子 | A：零相位平均距离 ↓ | B：32 次迭代平均距离 ↓ | A / B 回听词错误数（各 240 词） |
| ---: | ---: | ---: | ---: |
| 42（默认） | 0.7857 | 0.1749 | 0 / 0 |
| 43 | 0.8056 | 0.1708 | 0 / 0 |
| 44 | 0.7996 | 0.1731 | 0 / 0 |

复测时给 TTS 训练命令加上 `seed=43 exp_name=tts43 asr_checkpoint=output/asr_exp/last.ckpt`，再把两处 `43` 换成 `44`。三次都固定 ASR 模型。它和 TTS 用的是同一位说话人、同一份训练划分，词表只有两个词。回听能检查顺序和重复次数，不能代替人判断音色和自然度。

双线程 Intel Xeon Silver 4314，PyTorch 2.11，FP32，训练 240 步，每批 4 句。默认命令首次含下载 11.21 秒，缓存后 6.29 秒、峰值 RSS 866 MiB。包括启动、训练和导出，不含可选的 ASR 回听。
