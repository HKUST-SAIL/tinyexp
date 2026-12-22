# Image–text retrieval with CLIP

[Single-file experiment](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/clip_exp.py) · [CLIP paper](https://arxiv.org/abs/2103.00020)

**Can a model find a blue triangle after seeing blue circles and red triangles?** Hold back six combinations, including `blue triangle`, and see whether the model can put familiar colors and shapes together in new ways.

**Read one search in the code.** [The text encoder averages two word vectors](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/clip_exp.py#L92-L96). It can build a vector for `blue triangle` from words it has seen separately. That doesn’t guarantee a match: [the ranking still includes all 30 candidates](https://github.com/HKUST-SAIL/tinyexp/blob/v0.3.1/tinyexp/examples/vision_language/clip_exp.py#L105-L109). At 50 steps, predict which will rank higher: a blue circle or a triangle of another color. Check the top five, then try 400 steps.

## Find the blue triangle

The experiment draws its own images and needs no dataset or pretrained weights.

Already set up the CPU lab? Skip the first line. [CPU-only setup for Linux or Windows](../../getting-started.md#cpu-only-pytorch) · [Installation guide](../../getting-started.md#from-pypi)

```bash
python -m pip install "tinyexp[pytorch]"
python -m tinyexp.examples.vision_language.clip_exp
```

This took about eight seconds on two CPU threads. Open `output/clip_exp/retrieval.png`. Each row on the left shows the top five images for a caption. The green frame marks the correct image. Higher cosine similarity means a closer match.

![After 400 steps the blue triangle ranks first and the matrix shows a clear diagonal](../../assets/clip-400.png)

The blue triangle ranks first at **0.82**, followed by a green triangle. The model also finds the green square in the second row. What happens if we give it that same square and ask for a caption?

```text
green square -> green cross 0.67, green square 0.63, green circle 0.60, ...
```

It picks `green cross`. In the matrix on the right, each row represents an image and each column a caption. **Text-to-image search ranks a column. Image-to-text search ranks a row.** The same score can win its column and come second in its row. The terminal and `log.txt` show the top five captions for each held-out image in this gallery.

## What changes after just 50 steps?

Keep seed 42 and the test images fixed. Reduce training from 400 to 50 steps and use a separate directory for the results.

```bash
python -m tinyexp.examples.vision_language.clip_exp train_cfg.steps=50 exp_name=clip_short
```

![After 50 steps all five results are blue but the triangle ranks fourth. Same-color blocks stand out in the matrix.](../../assets/clip-50.png)

All five results are blue, but the triangle comes fourth. The matrix groups items by color, with triangle, circle, square, diamond and cross in that order. At 50 steps, the 5 × 5 blocks of matching colors stand out. At 400 steps the diagonal, where both color and shape match, is much clearer.

## Measure retrieval

Evaluation draws 32 fresh galleries with seed 2026. Each search ranks all 30 candidates. The plot shows the first gallery. Across all galleries, each direction has 768 queries for seen combinations and 192 for held-out ones. **R@1** is the fraction of queries with the correct answer first. **R@5** counts answers anywhere in the top five.

| CPU steps | Queries | Image → text R@1 | Image → text R@5 | Text → image R@1 | Text → image R@5 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 50 | Seen | 47.8% | 99.5% | 54.6% | 100% |
| 50 | Held out | 14.1% | 83.3% | 53.6% | 98.4% |
| 400 | Seen | 99.9% | 100% | 100% | 100% |
| 400 | Held out | 87.5% | 100% | 97.9% | 100% |

At 400 steps, the blue triangle ranked first in both directions in all 32 galleries. Only 12 of the 32 green squares retrieved the right caption first. Training seeds matter too. Adding `seed=43 exp_name=clip43` or `seed=44 exp_name=clip44` gave held-out image-to-text R@1 of 100% and 88.5% respectively. This measures generalization to new combinations within one drawing system.

## How the two encoders learn

1. **Draw a batch.** Six colors and five shapes give 30 combinations. Hold out the blue triangle, red circle, green square, orange diamond, purple cross and yellow triangle. Each step draws one 32 × 32 image for each of the other 24 captions, varying position, size and brightness. Using each caption once keeps other valid matches out of the negatives.
2. **Encode each side.** A three-layer convolutional network maps each image to a 32-dimensional vector. Split each caption at the space, look up two learned vectors in an 11-word vocabulary and average them. Together the encoders have 26,016 parameters.
3. **Match the pairs.** Normalize the vectors and take dot products to get a 24 × 24 matrix. Image `i` matches caption `i`. Divide scores by a temperature of 0.07, compute cross-entropy across rows and columns separately and average the two losses. Both directions learn to rank the diagonal first.

## Try your own idea

[Install the editable source](../../getting-started.md#from-source) before changing the code.

**Can training in just one direction teach both kinds of search?** In `clip_exp.py`, change the last line of `contrastive_loss` to `return F.cross_entropy(logits, matches)`. This trains on rows only. Repeat the default CPU run with `exp_name=clip_rows`.

At seed 42 after 400 steps, held-out image-to-text R@1 went from **87.5% to 92.7%**. Even the reverse direction went from **97.9% to 100%**. Try the same comparison with seed 43: the original loss already scored 100% on image-to-text retrieval there.

## Reload or use one GPU

The first command evaluates `output/clip_exp/last.ckpt`. The next two train and evaluate with CUDA-enabled PyTorch. The `ddp` backend runs in one process here.

```bash
python -m tinyexp.examples.vision_language.clip_exp mode=eval
python -m tinyexp.examples.vision_language.clip_exp accelerator_cfg.accelerator=ddp exp_name=clip_gpu
python -m tinyexp.examples.vision_language.clip_exp accelerator_cfg.accelerator=ddp exp_name=clip_gpu mode=eval
```

We used Python 3.12.10, PyTorch 2.11.0+cu128, FP32 and AdamW at 0.003. Timings include startup, 400 updates, checkpoint saving, evaluation and plotting. Two Intel Xeon Silver 4314 threads took 8.47 s with 868 MiB peak process RSS. One RTX 4080 took 6.99 s with 24.0 MiB peak PyTorch tensor allocation, excluding the CUDA context and unused cache. With seed 42, the GPU run reached 82.8% held-out image-to-text R@1 and 97.4% text-to-image R@1.
