# 用 InstructPix2Pix 按文字指令编辑图片 {#_1}

给同一张照片两条不同的指令，试试「把照片变成黑白的」和「给照片加上暖棕色调」。[InstructPix2Pix](https://huggingface.co/timbrooks/instruct-pix2pix) 是一个按文字指令修改图片的模型。这个实验先看原模型的效果，再额外训练一小组参数（LoRA 适配器），比较两次结果。

如果想用不同颜色标出窗户、墙壁和门的位置，再让模型画出一栋楼，可以试试[用 pix2pix 生成建筑照片](../image-generation/pix2pix.zh-CN.md)。

## 试试四组照片和指令

准备一张 CUDA 显卡，激活 [TinyExp 源码环境](../../getting-started.zh-CN.md#from-source)。安装依赖后，依次运行原模型、训练适配器、生成对比图。

```bash
uv pip install 'diffusers==0.35.2' 'transformers==4.56.2' 'peft==0.17.1'
python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp mode=baseline
python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp
python -m tinyexp.examples.vision_language.instruct_pix2pix_lora_exp mode=compare
```

打开 `output/instruct_pix2pix_lora_exp/comparison.png`。从左到右是**原图、原模型的编辑结果、加上 LoRA 后的结果和目标图**。每张照片出现两次，先转黑白，再加暖棕色调。所有编辑使用同一个随机种子。在一张 H20 上训练 80 步，峰值分配显存为 5.39 GiB。

![咖啡和猫的照片，逐列对比原图、原模型、训练 80 步的 LoRA 和目标图](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/instruct-pix2pix-photo-edits.jpg)

首次运行会下载预训练模型。四组训练样本已经随包提供。只想试用原模型时，安装依赖后只运行带 `mode=baseline` 的命令，打开 `baseline.png` 即可。

如果某一格是黑色，请在 `log.txt` 中查对应行号和模型。标为已过滤的格子显示的是占位图，无法用来评价编辑效果。

两张原始照片均以 CC0 发布，分别是 Rachel Michetti 的 [Coffee](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) 和 Stefan van der Walt 的 [Chelsea](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)。

## 换成自己的照片和指令

把原图路径、编辑指令和目标图路径写进 CSV 文件。图片路径以 CSV 所在目录为起点。

```csv
original_image,edit_prompt,edited_image
cup.png,Make the photo black and white.,cup-gray.png
```

在训练和生成图片的命令末尾加上 `data_cfg.manifest=/path/to/edits.csv exp_name=my_edits`。继续训练时，加上 `resume_from=./output/my_edits/last.ckpt`，把 `train_cfg.steps` 增大到期望的**总更新次数**。默认按 CSV 中的顺序展示前四行。
