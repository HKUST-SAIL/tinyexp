# 用四段短视频微调 Wan 2.1 视频生成模型

[实验代码](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/video_generation/wan21_lora_exp.py) · [原始模型](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)

给模型看四段圆盘向右滑动的视频，它能学会这个动作吗？Wan 2.1 T2V 1.3B 能根据文字生成视频。实验固定原有参数，只训练一小组额外参数，称为 LoRA 适配器。

![左上角的训练样本中圆盘向右移动，原始模型和两次微调生成的圆盘几乎静止](https://huggingface.co/datasets/zengarden/tinyexp-assets/resolve/7abef44216603d3b230831a73d8dc227ee77ffff/docs/wan-lora-comparison.webp)

**圆盘变小了，却没有滑动。** 左上角是四段合成训练视频之一，其余三格是生成结果。预览以半速播放，最后一帧稍作停留。所有视频使用同一段描述，意思是「固定镜头下，一块薄荷绿色的扁圆盘在深蓝色背景上从左向右滑动」。

训练样本中的圆盘向右移动了约 499 像素。三段生成视频里，圆盘中心从第一帧到最后一帧的水平位移都不到 1 像素。测量使用 832 × 480 的原视频，每段 17 帧、每秒 16 帧。取绿色通道大于 120（满值 255）的像素，计算其横坐标均值。这次只测了一条提示词和一个随机种子。

## 用一张显卡运行

准备支持 BF16 的 CUDA 显卡和[兼容的 PyTorch](../../running-modes.zh-CN.md#common-requirements)。较新的 Diffusers 和本地 MiniMind 使用的 Transformers 4.57.6 对 Hugging Face Hub 的版本要求冲突，请分开安装。首次运行会下载模型权重。先训练 30 步，再生成视频。

```bash
python -m pip install "tinyexp[video]==0.3.0"
python -m tinyexp.examples.video_generation.wan21_lora_exp train_cfg.steps=30
python -m tinyexp.examples.video_generation.wan21_lora_exp mode=sample
```

并排打开 `output/wan21_lora_exp/base.mp4` 和 `output/wan21_lora_exp/lora.mp4`。两段视频使用相同的描述和随机种子，只有第二段使用了适配器。看看圆盘有没有向右移动，它的颜色和形状是否稳定。

## 比较训练 30 步和 300 步的结果

从第 30 步的检查点继续训练，把结果放在新目录。`train_cfg.steps=300` 表示总共训练 300 步，即**再更新 270 次**。生成每段视频的采样步数都固定为 40。

```bash
python -m tinyexp.examples.video_generation.wan21_lora_exp exp_name=wan300 resume_from=./output/wan21_lora_exp/last.ckpt train_cfg.steps=300
python -m tinyexp.examples.video_generation.wan21_lora_exp mode=sample exp_name=wan300
```

对比 `output/wan300/lora.mp4` 和第一次生成的两段视频。两次使用的种子都是 42，两个 `base.mp4` 文件逐字节相同。观察颜色变化时，也记得看圆盘的位置。

在一张 16 GiB 的 RTX 4080 上，使用 PyTorch 2.11.0 和 Diffusers 0.43.0，训练平均每步 1.94 秒。300 步约 9 分 42 秒，不含启动、输入准备和模型加载。生成两段视频约 5 分 29 秒，包含从本地加载权重。输入编码时峰值**已分配**显存为 10.71 GiB，训练和采样时的峰值**预留**显存分别为 5.16 GiB 和 10.78 GiB。这些是本次运行的实测值。

## 换成自己的视频

创建含 `video,prompt` 两列的 CSV 文件。视频路径相对于 CSV 所在目录。默认要求每段视频按每秒 16 帧至少能取出 17 帧，画面会缩放到 832 × 480。

```csv
video,prompt
clips/slide.mp4,A mint disc slides to the right.
```

换个实验名就能保留之前的适配器和视频。采样时把提示词也换成与新视频相符的描述。

```bash
python -m tinyexp.examples.video_generation.wan21_lora_exp exp_name=my_video video_cfg.manifest=clips.csv
python -m tinyexp.examples.video_generation.wan21_lora_exp mode=sample exp_name=my_video 'sample_cfg.prompt="A mint disc slides to the right."'
```
