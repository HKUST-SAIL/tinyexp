# Automatic speech recognition (ASR)

**How many times does the speaker repeat the word in the middle?** Listen to this [YesNo test recording](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/asr-yesno.wav). The speaker says the Hebrew words for “no” and “yes”. We write them as `no` and `yes`.

<audio controls preload="none" aria-label="YesNo test recording" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/asr-yesno.wav"></audio>

```text
Reference             no yes no no no yes yes no
CTC decoding          no yes no no no yes yes no
Remove blanks first   no yes no       yes     no
```

The speaker says `no` three times in a row, then `yes` twice. The same model heard the same recording both times. Changing the order of two decoding steps turned eight words into five.

**Automatic speech recognition (ASR)** transcribes speech into text. In the [keyword spotting (KWS)](speech_commands.md) experiment, the model picks one command per recording. Here it must write down every word in order, including repeats. The decoder gets no word count.

## Train and listen on CPU

Run from the root of a [source checkout](../../getting-started.md#from-source). The first run downloads the entire YesNo dataset (4.5 MiB) from [OpenSLR](https://www.openslr.org/1/), verifies its SHA-256 checksum and caches it in `~/.cache/tinyexp/waves_yesno/`. To work offline, [download the archive](https://www.openslr.org/resources/1/waves_yesno.tar.gz) elsewhere, extract it and add `data_cfg.root=/path/to/waves_yesno` to each command.

```bash
python -m pip install -e ".[pytorch]"
python -m tinyexp.examples.audio.asr_exp
python -m tinyexp.examples.audio.asr_exp mode=eval
```

In `output/asr_exp/`, play `sample.wav` while reading `path.png` and the first record in `transcripts.csv`. Running `mode=eval` reloads `last.ckpt` and regenerates these three files.

![Each column is one prediction. Darker cells indicate higher probabilities. Gray blanks separate the three orange no peaks and the two green yes peaks.](../../assets/asr-ctc.png)

## How does the model learn to count repeats?

The [experiment](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/audio/asr_exp.py) extracts 40 log-mel features every 20 ms from 8 kHz audio. A 1D convolution looks at 21 frames at a time and outputs a column of probabilities every 80 ms. A gray `blank` means “emit no new word here”. It can occur even while the speaker is talking.

The training data gives the full transcript without word timestamps. **Connectionist temporal classification (CTC)** sums the probabilities of all frame sequences that decode to that transcript. Training increases this total probability. To decode, take the most likely label in each column, merge adjacent identical labels, then remove blanks:

```text
no no _ no  →  no _ no  →  no no
```

Remove `_` first and all three `no` labels become neighbors. Merging them leaves just one word. On the 30 test recordings this change raised the default model's **word error rate (WER) from 0.42% to 42.50%** (1 edit to 102).

WER counts the minimum insertions, deletions and substitutions needed to correct each transcript, summed over the test set and divided by the total reference word count. Find `0_0_1_0_1_0_0_0.wav` in the CSV: the model added a `yes` at the start but got the next eight words right. That counts as one error. The other 29 recordings matched exactly.

## What if we train on just three recordings?

```bash
python -m tinyexp.examples.audio.asr_exp data_cfg.train_size=3 exp_name=three
```

We sort the 60 recordings by filename and shuffle with a fixed seed of 42. Training uses the first 30 recordings or just the first three. The last 30 always form the test set (240 words). Each run takes 100 steps with all training recordings in one batch. Only the initialization seed changes between rows. To repeat the comparison, add `seed=43` or `seed=44` to both training commands and give each run a new `exp_name`.

| Initialization seed | 3 recordings: WER | Exact matches | 30 recordings: WER | Exact matches |
| ---: | ---: | ---: | ---: | ---: |
| 42 (default) | 0.83% | 28/30 | 0.42% | 29/30 |
| 43 | 0.00% | 30/30 | 0.42% | 29/30 |
| 44 | 85.42% | 0/30 | 0.42% | 29/30 |

Seed 43 alone suggests three recordings are enough. With seed 44, the same training budget produced just one `yes` for the opening clip. Training on 30 recordings gave more consistent results across these three runs. All recordings come from one speaker with a two-word vocabulary. This experiment tells us little about new speakers or open-ended conversations.

On two Intel Xeon Silver 4314 CPU threads with PyTorch 2.11 and FP32, the default command took 9.96 s including download and 5.80 s with cached data (847 MiB peak RSS cached). Times include startup, training, evaluation and export.

The audio is the unmodified `0_1_0_0_0_1_1_0.wav` from [OpenSLR SLR1](https://www.openslr.org/1/), provided by an anonymous Kaldi contributor. OpenSLR permits use for any purpose.
