# Keyword spotting (KWS)

**Can you hear the word over the sound of washing dishes?** Both clips use the same recording. Try the noisy version first.

[With background noise](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/speech-yes-dishes.wav)

<audio controls preload="none" aria-label="Command with background noise" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/speech-yes-dishes.wav"></audio>

[Original recording](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/speech-yes.wav)

<audio controls preload="none" aria-label="Original command" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/speech-yes.wav"></audio>

The speaker said `yes`. A model trained on the original recordings heard `go` in the first clip and `yes` in the second. Another model trained with five background sounds, including a running tap and an exercise bike, got both right. **Neither model heard the dishwashing recording during training.**

**Keyword spotting (KWS)** detects predefined words in speech. In this experiment, the model identifies which of ten English commands the speaker said.

## Try the CPU demo

Run from the root of a [source checkout](../../getting-started.md#from-source). The first run downloads 50 recordings and two background sounds (1.2 MiB total) from [Hugging Face](https://huggingface.co/datasets/zengarden/tinyexp-assets), verifies the SHA-256 checksum and caches them under `~/.cache/tinyexp/`. Subsequent runs work offline.

```bash
python -m pip install -e ".[pytorch]"
python -m tinyexp.examples.audio.speech_commands_exp
python -m tinyexp.examples.audio.speech_commands_exp mode=eval
```

For a machine without internet access, [download the demo archive](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/aa5c75fb72e018ff8635f154c9b4f9dcf7c87590/audio/speech_commands_demo.tar.gz) elsewhere and extract it. Add `data_cfg.root=/path/to/demo` to both training and evaluation commands, pointing to the directory containing `testing_list.txt`.

Each word has three training clips and two test clips. The demo takes 80 steps with all 30 training clips in one batch. On two CPU threads, the first run took 8.24 seconds including download and the cached run took 6.52 seconds. In `output/speech_commands_exp/`, inspect `predictions.csv` and `confusion.png` and listen to `error_original.wav` and `error_noisy.wav`. Running `mode=eval` reloads `last.ckpt` and regenerates the results.

The 20 test clips let you check the workflow. The opening audio example and the accuracy figures below come from the larger experiment.

## Optional experiment with 10,000 training clips

Set `data_cfg.demo_data=false` to use the larger dataset. The first run downloads [Speech Commands v0.02](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) (2.43 GB), verifies the checksum and keeps about 1.2 GiB. If you already have the extracted dataset, append `data_cfg.root=/path/to/speech_commands_v0.02` to the commands below.

```bash
python -m tinyexp.examples.audio.speech_commands_exp data_cfg.demo_data=false exp_name=augmented
python -m tinyexp.examples.audio.speech_commands_exp data_cfg.demo_data=false train_cfg.add_noise=false exp_name=clean
```

By default, the [experiment](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/audio/speech_commands_exp.py) mixes background noise into half of each shuffled batch. It samples the signal-to-noise ratio uniformly from 0 to 15 dB. The second run turns off this augmentation. Both runs use the same initial weights, recording order and number of updates.

Each model hears every test clip twice, once as recorded and once mixed with a fixed segment of dishwashing noise. At +5 dB, the speech has about 3.16 times the average power of the noise over one second. Both models hear identical mixtures.

| Seed | Original training, original test | Augmented training, original test | Original training, noisy test | Augmented training, noisy test |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 94.82% | 94.35% | 66.72% | 80.88% |
| 43 | 94.99% | 94.53% | 69.39% | 78.72% |
| 44 | 94.99% | 94.31% | 69.88% | 79.33% |
| **Mean** | **94.94%** | **94.40%** | **68.66%** | **79.64%** |

Training with noise improved noisy accuracy for all three seeds, by **10.98 percentage points** on average. Accuracy on the original recordings fell by **0.54 points**. We used one background recording for testing. A busy street or a train carriage would need its own test. The default seed is 42. To try another pair, add `seed=43` to both commands and change the two `exp_name` values to `aug43` and `clean43` respectively.

## Which words get confused?

Open `output/augmented/confusion.png`. Each row gives the spoken word and each column the prediction with dishwashing noise. Of 405 clips of `no`, the model recognized 270 and called 99 of them `go`. The reverse was rare. Only 5 of 402 clips of `go` became `no`.

![Confusion matrix after training with noise. The diagonal counts correct predictions. The two most frequent mistakes were hearing no and down as go.](../../assets/speech-commands.png)

Match rows in the two `predictions.csv` files by `word` and `recording`. With seed 42, augmentation corrected 714 noisy predictions and introduced 137 new errors. The opening `yes` is one of the fixes. Listen to `error_original.wav` and `error_noisy.wav` in `output/clean/`. The `correct_*.wav` pair contains a word recognized both times. Each run saves its first example of each kind, so matching filenames across runs may refer to different recordings.

## How does a second of audio become a word?

We use the official split lists and the speaker ID before `_nohash_` in each filename, setting validation speakers aside. A fixed sample of 1,000 training clips per word covers 1,841 speakers. We test on all 4,074 test clips for these ten words from 239 other speakers.

One second contains 16,000 samples. We pad shorter clips with zeros, then slide a 25 ms window forward 10 ms at a time to get 98 frames. For each frame we sum the spectral energy in 40 mel bands, take the logarithm and normalize across the clip. Three one-dimensional convolutions learn patterns over time. The model averages their outputs over time and scores the ten words.

```bash
python -m tinyexp.examples.audio.speech_commands_exp mode=eval data_cfg.demo_data=false exp_name=augmented
```

This reloads `output/augmented/last.ckpt` and regenerates the predictions, chart and audio. Change `exp_name` to `clean` to evaluate the model trained on the original recordings.

We used two threads per run on an Intel Xeon Silver 4314, PyTorch 2.11.0, FP32, batches of 64 and eight epochs for 1,256 updates. With data cached, we started the two seed 42 runs together and timed each separately. Training with noise took 63.36 s with 1,410 MiB peak RSS. Training on original recordings took 59.22 s with 1,389 MiB. Times include startup, training, evaluation and export.

Audio from [Speech Commands](https://arxiv.org/abs/1804.03209) by Pete Warden and contributors, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We re-encoded `yes/03401e93_nohash_0.wav` as a one-second mono WAV. The noisy version adds a second of `doing_the_dishes.wav` starting at sample 190161.
