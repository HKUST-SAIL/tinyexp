# Turn a facade label map into a photo with pix2pix

pix2pix takes an RGB label map and generates a 256×256 facade photo. Run these examples from the [TinyExp source environment](../../getting-started.md#from-source). To reverse the task, [train U-Net to label each pixel in the same photos](../image-understanding/unet_seg.md#segment-building-facades-on-one-gpu).

![Facade label map, photo generated with the published pix2pix weights, and real target photo.](../../assets/pix2pix-label-to-photo.jpg)

**Left to right:** input labels, generated facade, real photo. This is the first Facades test pair, edited with the published weights. [Reproduce it on CPU](#reproduce-the-published-generator-output) or [train your own model on one GPU](#train-on-facades-one-gpu).

To edit an existing photo with a written instruction, try [InstructPix2Pix](../vision-language/instruct_pix2pix.md).

## Run on CPU, without downloads

Train on four synthetic pairs, then use the saved model to edit one label map:

```bash
export OMP_NUM_THREADS=1
python -m tinyexp.examples.image_generation.pix2pix_exp && python -m tinyexp.examples.image_generation.pix2pix_exp mode=edit
```

Open `output/pix2pix_exp/comparison.png` to see **input labels | generated image | target** for a synthetic pair.

## Reproduce the published generator output

This block downloads the [Facades](https://cmp.felk.cvut.cz/~tylecr1/facade/) data and published weights (about 250 MB total), then edits the first test image on CPU. No training is needed.

```bash
work=/tmp/tinyexp-facades
mkdir -p "$work"
curl -fL https://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz | tar -xz -C "$work"
curl -fL https://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/facades_label2photo.pth -o "$work/generator.pth"
OMP_NUM_THREADS=1 python -m tinyexp.examples.image_generation.pix2pix_exp mode=edit exp_name=facades_pretrained \
    dataloader_cfg.data_root="$work/facades" edit_cfg.generator_path="$work/generator.pth"
```

The generated photo is `output/facades_pretrained/edited.png`. To edit **your own label map**, add `edit_cfg.label_path=/path/to/label.png` to the same command.

## Train on Facades (one GPU)

With the dataset downloaded above, train on all 400 pairs for 200 epochs:

```bash
python -m tinyexp.examples.image_generation.pix2pix_exp device=cuda exp_name=facades_train \
    dataloader_cfg.data_root=/tmp/tinyexp-facades/facades model_cfg.base_channels=64 train_cfg.epochs=200
```

To see your model's result, rerun that command with `mode=edit`. It loads `output/facades_train/last.ckpt` automatically.
