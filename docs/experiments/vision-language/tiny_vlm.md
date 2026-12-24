---
html_title: Train a Tiny Vision-Language Model on CPU with PyTorch
description: >-
  Hide one more column of pixels. TinyVLM still names the shape correctly but gets the caption wrong.
  Try it in your browser, then train your own model on CPU.
---

# Does TinyVLM look at the image?

[Play in your browser](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/) · [Train in Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb) · [Experiment source](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py) · [中文](tiny_vlm.zh-CN.md)

[CLIP](clip.md) picks a caption from 30 candidates. Given the same picture, TinyVLM has to generate `blue`, then `triangle`, then stop. Neither model saw a blue triangle during training.

## Try the one-column challenge

[Start with an orange diamond](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/) and press **Cover one more column**. With 12 columns hidden the caption is right. At 13, the color and shape answers are still right, but the caption changes to `orange circle`. What happens if you hide even more? Press **Cover three more columns**. With [16 columns hidden](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?cover=16), the caption is back to `orange diamond`.

[![TinyVLM answers orange and diamond separately, but generates orange circle as the caption.](../../assets/tiny-vlm-lab.png)](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/?cover=13)

The [browser model](https://huggingface.co/zengarden/tinyexp-tinyvlm) runs locally on 32×32 pixels. Hatching marks columns replaced with white. Answers are scored against the original picture. Open **Try a different picture** to change the shape or color. Select **Questions only, no image** to remove the visual tokens entirely. The browser uses centered shapes. The evaluation below uses randomized pictures and a different training run.

**Which word changed?** All three captions start with `orange`. Here are the model’s probabilities for the next word:

| Columns hidden | `diamond` | `circle` |
| ---: | ---: | ---: |
| 12 | **60.84%** | 39.05% |
| 13 | 17.22% | **82.69%** |
| 16 | **67.43%** | 32.44% |

The [three questions share four visual tokens](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py#L76-L85), but [each generates its own answer](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/tiny_vlm_exp.py#L95-L104). Only the caption prompt and its previous word accompany the image in this second step. Can you find a different picture where both individual answers are right but the caption is wrong?

## Swap the image and watch the answer change

In Colab, select **Runtime → Run all**, then change the color or shape in the last cell.

The local experiment trains from scratch on CPU and draws its own images. It downloads no data or weights.

Already set up the CPU lab? Skip the first line. [CPU-only setup for Linux or Windows](../../getting-started.md#cpu-only-pytorch) · [Installation guide](../../getting-started.md#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

Open `output/tiny_vlm_exp/predictions.png`. Each row shows a held-out combination on the left and a replacement image on the right. The three answers in the middle come from independent questions about the original image. Green marks a correct answer and red marks a mistake.

![Swapping a blue triangle for a green one changes the caption. For the green square the model gets the shape wrong but the caption right.](../../assets/tiny-vlm.png)

| Question | Answer for the first image |
| --- | --- |
| `What color is it?` | `blue` |
| `What shape is it?` | `triangle` |
| `Describe the whole image.` | `blue triangle` |

After the swap, the first caption changes to `green triangle`. Look at the second row: the model answers `cross` when asked for the shape, yet correctly describes a `green square`. **The third prompt generates a caption word by word**, independently of the first two answers.

## Change the input, keep the original answer key

Evaluation draws 32 sets of all 30 color–shape pairs using [CLIP's drawing rules](clip.md) and seed 2026. That gives 768 new images of seen pairs and 192 of held-out pairs. The figure shows all six held-out pairs from the first set. `log.txt` reports exact matches across all sets, including word order and the end token.

| 1,000 steps, seed 42 | Color | Shape | Caption |
| --- | ---: | ---: | ---: |
| Seen, matched | 100.0% | 100.0% | 100.0% |
| Held out, matched | 95.8% | 90.6% | 86.5% |
| Held out, shuffled | 20.3% | 24.0% | 4.2% |
| Held out, white image | 16.7% | 16.7% | 0.0% |
| Held out, text only | 16.7% | 16.7% | 0.0% |

Shuffling keeps the questions and answer key fixed. For instance, `green triangle` describes the replacement correctly but scores a miss against the original `blue triangle`. Every image gets the same prompts and decoding is deterministic, so the program can simply permute the 960 sets of answers. The white image still passes through the visual encoder. Text-only evaluation removes the visual prefix while keeping the text positions fixed. Equal scores need not mean identical guesses.

The drop after shuffling shows that the model uses the image. This comparison tests new combinations under the same drawing rules and three fixed prompts.

## How does an image enter the language model?

1. **Draw a batch.** Each step draws one 32 × 32 RGB image for each of 24 training pairs, varying position, size and brightness. Three questions per image give 72 sequences.
2. **Prepend four visual tokens.** Three convolutions produce a 2 × 2 feature grid. A linear layer projects each cell to a 64-dimensional vector. These four vectors go before the question embeddings in two causal Transformer blocks from [Tiny GPT](../language-models/tiny_gpt.md).
3. **Score only the answer.** The last question word predicts the first answer word. During training, each correct answer word predicts the next one, up to `<eos>`. Images, questions and padding never serve as targets. At evaluation, each step feeds back the most likely word, with a limit of three tokens including the end marker.

## Shorten training or reload the model

```bash
python -m tinyexp.examples.vision_language.tiny_vlm_exp train_cfg.steps=100 exp_name=vlm_short
python -m tinyexp.examples.vision_language.tiny_vlm_exp mode=eval
```

The first command saves a separate run in `output/vlm_short/`. At 100 steps the model got 66.7% of held-out colors right but only 23.4% of captions. The second command evaluates the default run's `last.ckpt` using the saved model settings. Set `resume_from` to evaluate a different checkpoint.

The training seed matters too. With the same test images, adding `seed=43 exp_name=vlm43` or `seed=44 exp_name=vlm44` to the 1,000-step run gave 99.5% and 75.5% held-out caption accuracy respectively. Seed 44 scored 99.5% on color and 99.0% on shape. Getting the two attributes right separately does not guarantee a correct caption.

For one CUDA GPU, add `accelerator_cfg.accelerator=ddp exp_name=vlm_gpu` and use one process. The model has 131,430 parameters and trains in FP32 with AdamW at a learning rate of 0.003. On two Intel Xeon Silver 4314 threads, startup, 1,000 updates, saving, evaluation and plotting took 25.11 s with 898 MiB peak RSS (Python 3.12.10, PyTorch 2.11.0+cu128).

## Try your own idea

**Do the four visual tokens need different image features?** In an [editable checkout](../../getting-started.md#from-source), open `tinyexp/examples/vision_language/tiny_vlm_exp.py`. In `TinyVLM.forward`, replace `self.projector(patches)` with `self.projector(patches.mean(dim=1)[:, None, :])`. All four positions now share one average feature vector but keep their own position embeddings. Repeat the default CPU run with `exp_name=vlm_mean`.

Compare `held out | matched` after 1,000 steps at seed 42. Color accuracy rose from **95.8% to 99.0%**, while shape accuracy fell from **90.6% to 84.4%** and caption accuracy from **86.5% to 83.9%**. Which change would you miss if you checked only captions?
