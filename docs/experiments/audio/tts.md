# Text-to-speech (TTS)

**If both transcripts are perfect, do the voices sound the same?** Both clips say `no yes no no no yes yes no`. Listen for the three repetitions of `no` in the middle.

[A · Direct reconstruction](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-zero-phase.wav)

<audio controls preload="none" aria-label="Speech synthesized with zero phase" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-zero-phase.wav"></audio>

[B · Iterative phase recovery](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-speech.wav)

<audio controls preload="none" aria-label="Speech synthesized after phase recovery" src="https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-speech.wav"></audio>

The [speech recognizer (ASR)](asr.md) transcribed both clips correctly. **Text-to-speech (TTS)** reverses that task: it generates speech from text. Both clips use the same predicted spectrogram and have matching RMS levels. What changes is how we turn that spectrogram into a waveform.

## Make the model say something new

Run from the root of a [source checkout](../../getting-started.md#from-source). Training reuses the ASR cache. On first use it downloads [OpenSLR YesNo](https://www.openslr.org/1/) (4.5 MiB), verifies the checksum and caches it in `~/.cache/tinyexp/waves_yesno/`. If you already have the extracted files, add `data_cfg.root=/path/to/waves_yesno`.

```bash
python -m pip install -e ".[pytorch]"
python -m tinyexp.examples.audio.tts_exp
```

In `output/tts_exp/`, play `zero_phase.wav` and `speech.wav`. Now change the text:

```bash
python -m tinyexp.examples.audio.tts_exp mode=eval 'text="yes no no yes"'
```

This command works offline with just `last.ckpt`. It replaces both audio files and `spectrogram.png`. Use 1 to 32 space-separated words, each `yes` or `no`. These labels stand for the Hebrew pronunciations. We use one speaker and a fixed duration per word to keep the synthesis steps easy to follow.

## From text to waveform

The [experiment](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/audio/tts_exp.py) uses the ASR train/test split. During training we find eight separated energy peaks in each recording and pair them with the eight words in order. One of the 30 training recordings had only seven detectable peaks. Skipping it leaves 29 recordings with 232 words. The opening sentence comes from the test set. Synthesis uses only the text.

The model encodes each word with its immediate neighbors and predicts 56 frames of log magnitude spaced 10 ms apart. **Magnitude** describes the strength of each frequency. **Phase** determines how those vibrations add up. Multiple overlapping windows cover the same instant. If we set every phase to zero, contributions from different windows can cancel out.

![Predicted magnitude, magnitude after zero-phase reconstruction and magnitude after 32 iterations. The bottom row preserves more of the bright bands in the top row.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/tts-spectrogram.png)

Time runs left to right and frequency increases upward. The top row is the prediction. The middle row shows what we get when we analyze clip A. Look at the second word, `yes`: several bright bands have faded. **Griffin–Lim** takes the phase from the current waveform, combines it with the predicted magnitude and reconstructs a new waveform. The bottom row shows clip B after 32 iterations.

## Have ASR transcribe 30 held-out sentences

Skip the first command if you already have `output/asr_exp/last.ckpt`.

```bash
python -m tinyexp.examples.audio.asr_exp
python -m tinyexp.examples.audio.tts_exp mode=eval asr_checkpoint=output/asr_exp/last.ckpt
```

`roundtrip.csv` records the input text, ASR transcript, word errors and spectral distance per sentence. We normalize the predicted and reconstructed magnitude spectrograms separately to unit length and measure their Euclidean distance. Lower means **closer to the model's prediction**, not necessarily closer to a human voice.

| TTS seed | A: mean distance, zero phase ↓ | B: mean distance, 32 iterations ↓ | A / B word errors (240 words each) |
| ---: | ---: | ---: | ---: |
| 42 (default) | 0.7857 | 0.1749 | 0 / 0 |
| 43 | 0.8056 | 0.1708 | 0 / 0 |
| 44 | 0.7996 | 0.1731 | 0 / 0 |

To repeat the comparison, add `seed=43 exp_name=tts43 asr_checkpoint=output/asr_exp/last.ckpt` to the TTS training command, then change both occurrences of `43` to `44`. We kept the ASR model fixed. It shares the TTS speaker, training split and two-word vocabulary. It can check word order and repeats, but only listening can tell you which clip sounds more natural.

On two Intel Xeon Silver 4314 CPU threads with PyTorch 2.11 and FP32, training took 240 steps of four sentences each. The default command took 11.21 s including download and 6.29 s cached (866 MiB peak RSS cached). Times include startup, training and export, excluding the optional ASR check.
