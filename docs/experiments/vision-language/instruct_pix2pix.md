# Edit an image with a sentence

InstructPix2Pix edits a photo given an instruction. Try “Make the photo black and white” or “Give the photo a warm sepia tone” on the same image, then compare the pretrained model and a small LoRA adapter.

To specify where the windows, walls and doors go with a color label map, try [generating a facade with pix2pix](../image-generation/pix2pix.md).

## Try the four edits

From the [TinyExp source environment](../../getting-started.md#from-source), use one CUDA GPU:

```bash
uv pip install 'diffusers==0.35.2' 'transformers==4.56.2' 'peft==0.17.1'
python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp mode=baseline
python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp
python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp mode=compare
```

Open `output/instruct_pix2pix_lora_exp/comparison.png`: **original | pretrained edit | LoRA edit | target**. Each photo appears twice (black and white, then sepia), with the same seed for every edit. The 80-step demo used 5.39 GiB of peak allocated GPU memory for training on an H20.

![Coffee and cat photos: original, pretrained edit, LoRA edit after 80 updates, and target.](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/instruct-pix2pix-photo-edits.jpg)

The first run downloads the [pretrained editor](https://huggingface.co/timbrooks/instruct-pix2pix); the four pairs are bundled. To try the base model alone, run just `mode=baseline` and open `baseline.png`.

If an edit appears black, check `log.txt` for its row and model. A panel marked as filtered is a placeholder; its pixels do not measure the edit quality.

The bundled photos are CC0: [Coffee](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) by Rachel Michetti and [Chelsea](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) by Stefan van der Walt.

## Use your own edits

Make a CSV with paths relative to the CSV itself:

```csv
original_image,edit_prompt,edited_image
cup.png,Make the photo black and white.,cup-gray.png
```

Add `data_cfg.manifest=/path/to/edits.csv exp_name=my_edits` to the training and sampling commands. To continue a run, set `resume_from=./output/my_edits/last.ckpt` and increase `train_cfg.steps` to the desired **total** updates. The default comparison shows the first four rows in CSV order.
