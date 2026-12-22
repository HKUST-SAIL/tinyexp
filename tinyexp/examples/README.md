# TinyExp experiments by topic and hardware

[By topic](#experiments-by-topic) · [CPU experiments](#cpu-experiments) · [One GPU](#one-gpu) · [ImageNet and distributed training](#imagenet-and-distributed-training)

**One file. One CPU. One minute.** Single-file PyTorch experiments to understand deep learning algorithms and test your own ideas.

Installed from PyPI? [Use the source that matches your installation](../../docs/getting-started.md#from-source). The `dev` branch can include unreleased changes.

Start with [six offline CPU experiments](#cpu-experiments). [TinyVLM](vision_language/tiny_vlm_exp.py) learned to answer questions about shapes in a 25-second run on two CPU threads after installation. [What if you average its four image features?](../../docs/experiments/vision-language/tiny_vlm.md#try-your-own-idea) Each Python entry file includes the commands, settings and training loop. Some experiments share model or data code.

[Install TinyExp](../../docs/getting-started.md#from-pypi), then train TinyVLM on CPU:

```bash
python -m tinyexp.examples.vision_language.tiny_vlm_exp
```

Open `output/tiny_vlm_exp/predictions.png`. [Does the answer change when the image changes?](../../docs/experiments/vision-language/tiny_vlm.md)

## Experiments by topic

[Browse the tutorials](../../docs/index.md#browse-by-topic). To inspect an experiment without training, append `mode=help` to its command. To edit the algorithm, [install from source](../../docs/getting-started.md#from-source).

- **Image understanding:** [ResNet](image_understanding/resnet_exp.py), [U-Net](image_understanding/unet_seg_exp.py), [DINOv1](self_supervised/dinov1_exp.py), [DeiT-S](image_understanding/vit_tp_exp.py)
- **Image generation:** [DDPM](image_generation/ddpm_exp.py), [Flow Matching](image_generation/flow_matching_exp.py), [MeanFlow](image_generation/meanflow/meanflow_exp.py), [pix2pix](image_generation/pix2pix_exp.py)
- **Video generation:** [Wan 2.1](video_generation/wan21_lora_exp.py)
- **3D vision:** [Gaussian splatting](vision_3d/gaussian_splat_exp.py), [Mesh fitting](vision_3d/mesh_fit_exp.py)
- **Language models:** [Tiny GPT](language_models/tiny_gpt_exp.py), [MiniMind](#language-model-training)
- **Vision and language:** [CLIP retrieval](vision_language/clip_exp.py), [TinyVLM visual question answering](vision_language/tiny_vlm_exp.py), [InstructPix2Pix editing](vision_language/instruct_pix2pix_lora_exp.py)
- **Audio:** [Keyword spotting (KWS) on Speech Commands](audio/speech_commands_exp.py), [Automatic speech recognition (ASR) on YesNo](audio/asr_exp.py), [Text-to-speech (TTS) on YesNo](audio/tts_exp.py)
- **Reinforcement learning:** [DQN on CartPole](reinforcement_learning/dqn_exp.py)

## Experiments by hardware

Choose a section by the run you want to reproduce. **CPU checks** on a few shapes or pairs exercise the code on a small batch. Use the listed dataset for the reported training results. Times and memory are measurements on specific machines. GPU allocation counts PyTorch tensors, reserved memory includes the allocator cache, and process measurements include the CUDA context.

### CPU experiments

The first six experiments train and evaluate offline after installation. Use `tinyexp[rl]` for all six, including DQN. Each default run took under a minute on one or two Intel Xeon Silver 4314 threads. Times cover one run, including startup, training and evaluation. Some comparisons need a second run. Later rows include downloads and longer runs.

| Experiment and source | What to compare | Measured run |
| --- | --- | --- |
| [CLIP](vision_language/clip_exp.py) | [Seen vs. unseen color–shape pairs](../../docs/experiments/vision-language/clip.md) · [中文](../../docs/experiments/vision-language/clip.zh-CN.md) | 400 FP32 steps, batch 24. Two CPU threads, 8.47 s, 868 MiB RSS. RTX 4080, 6.99 s, 24.0 MiB allocated. |
| [TinyVLM](vision_language/tiny_vlm_exp.py) | [Try in browser](https://hkust-sail.github.io/tinyexp/play/tiny-vlm/) · [Swap images](../../docs/experiments/vision-language/tiny_vlm.md) · [中文](../../docs/experiments/vision-language/tiny_vlm.zh-CN.md) · [Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/tiny_vlm.ipynb) | 1,000 FP32 steps, 24 images and 72 questions per step. Two CPU threads, 25.11 s, 898 MiB RSS. |
| [Gaussian splatting](vision_3d/gaussian_splat_exp.py) | [New views of a duck](../../docs/experiments/3d-vision/gaussian_splat.md) · [中文](../../docs/experiments/3d-vision/gaussian_splat.zh-CN.md) · [Colab](https://colab.research.google.com/github/HKUST-SAIL/tinyexp/blob/v0.3.1/notebooks/gaussian_splat.ipynb) | Bundled 48px views. One CPU thread, 9.65 s, 883 MiB RSS. [256px on one H100](../../docs/experiments/3d-vision/gaussian_splat.md#higher-quality-on-one-gpu), 68 s excluding startup, 231 MiB allocated. |
| [U-Net](image_understanding/unet_seg_exp.py) | [Boundaries with and without skips](../../docs/experiments/image-understanding/unet_seg.md) · [中文](../../docs/experiments/image-understanding/unet_seg.zh-CN.md) | FP32, batch 8. Shapes on two CPU threads, 300 steps, 17.06 s, 948 MiB RSS. Facades (30 MB) on RTX 4080, 1,500 steps, 28.81 s, 512 MiB sampled process peak. |
| [Tiny GPT](language_models/tiny_gpt_exp.py) | [8 vs. 64 characters of context](../../docs/experiments/language-models/tiny_gpt.md) · [中文](../../docs/experiments/language-models/tiny_gpt.zh-CN.md) | [Bundled novel](assets/tiny_gpt/alice.txt). Two CPU threads, 35.06 s, 901 MiB RSS. RTX 4080, 21.75 s, 53.4 MiB allocated. |
| [DQN](reinforcement_learning/dqn_exp.py) | [Balance a pole with and without replay](../../docs/experiments/reinforcement-learning/dqn.md) · [中文](../../docs/experiments/reinforcement-learning/dqn.zh-CN.md) | `tinyexp[rl]`, CartPole-v1. 96,000 steps, 3,000 FP32 updates, batch 32. One CPU thread, 17.87 s, 869 MiB RSS. |
| [Speech Commands](audio/speech_commands_exp.py) | [Listen to a word with and without background noise](../../docs/experiments/audio/speech_commands.md) · [中文](../../docs/experiments/audio/speech_commands.zh-CN.md) | [50-clip demo](https://huggingface.co/datasets/zengarden/tinyexp-assets), two CPU threads, 8.24 s including a 1.2 MiB download, 6.52 s cached. Optional `data_cfg.demo_data=false` downloads 2.43 GB and trains on 10,000 clips in 63.36 s after caching. |
| [YesNo ASR](audio/asr_exp.py) | [Decode repeated words with CTC](../../docs/experiments/audio/asr.md) · [中文](../../docs/experiments/audio/asr.zh-CN.md) | 30 training and 30 test recordings, 100 updates on two CPU threads. 9.96 s including a 4.5 MiB download, 5.80 s cached, 847 MiB RSS cached. |
| [YesNo TTS](audio/tts_exp.py) | [Listen before and after phase recovery](../../docs/experiments/audio/tts.md) · [中文](../../docs/experiments/audio/tts.zh-CN.md) | 240 updates on two CPU threads. 11.21 s including the 4.5 MiB download shared with ASR, 6.29 s cached, 866 MiB RSS cached. |
| [MNIST](mnist_exp.py) | [Normal vs. zero learning rate](../../docs/getting-started.md#read-the-results) | Single process, two CPU cores, 3 min 58 s after download. Default Ray run, eight logical CPUs, 1 min 57 s including download. |
| [Mesh fitting](vision_3d/mesh_fit_exp.py) | [Fit a colored mesh to multiple views](../../docs/experiments/3d-vision/mesh_fit.md) | CPU or one CUDA GPU with PyTorch3D. Downloads the tutorial cow or uses local images. |

### One GPU

#### Image generation and editing

[Compare three CIFAR-10 samplers](../../docs/experiments/image-generation/sampling.md) · [中文](../../docs/experiments/image-generation/sampling.zh-CN.md). The three CIFAR-10 runs used one RTX 4080. The CPU checks use [five bundled shapes](assets/imagenet_smoke/).

| Experiment and source | Data and guide | Training and peak memory |
| --- | --- | --- |
| [DDPM](image_generation/ddpm_exp.py) | [Class-conditioned CIFAR-10](../../docs/experiments/image-generation/ddpm.md) | CPU check. GPU training 40 min 32 s, 1,092.3 MiB allocated. |
| [Flow Matching](image_generation/flow_matching_exp.py) | [CIFAR-10 velocity prediction](../../docs/experiments/image-generation/flow_matching.md) | CPU check. GPU training 40 min 42 s, 1,092.8 MiB allocated. |
| [Improved MeanFlow](image_generation/meanflow/meanflow_exp.py) | [One or five steps on CIFAR-10](../../docs/experiments/image-generation/meanflow.md) | CPU check. GPU training 72 min 37 s, 1,008.5 MiB allocated. |
| [pix2pix](image_generation/pix2pix_exp.py) | [Facade labels to photographs](../../docs/experiments/image-generation/pix2pix.md) | CPU check on four synthetic pairs or CPU inference with published weights. One GPU for 256px Facades training. |
| [InstructPix2Pix](vision_language/instruct_pix2pix_lora_exp.py) | [Four bundled edits or a CSV](../../docs/experiments/vision-language/instruct_pix2pix.md) | One CUDA GPU. 80 LoRA updates on H20, 5.39 GiB allocated. |

#### Video generation

[Wan 2.1 LoRA](video_generation/wan21_lora_exp.py) trains on [four motion clips or a CSV](../../docs/experiments/video-generation/wan21.md) with one BF16-capable CUDA GPU. On an RTX 4080, each update took 1.94 s and sampling reserved 10.78 GiB.

#### Language model training

[MiniMind](https://github.com/jingyaogong/minimind) is a small language model by Jingyao Gong and contributors. These examples use the 64-million-parameter version under the [Apache License 2.0](language_models/minimind/LICENSE). Start by training a base model to continue text. Then use example conversations to teach it to answer questions. This second step is called **supervised fine-tuning (SFT)**.

The training examples below use one BF16-capable CUDA GPU. On CPU, [compare replies before and after fine-tuning](../../docs/experiments/language-models/minimind.md#compare-replies-on-cpu) or [change how the model earns points for addition](../../docs/experiments/language-models/minimind_arithmetic.md). [中文教程](../../docs/experiments/language-models/minimind.zh-CN.md) · [加法实验](../../docs/experiments/language-models/minimind_arithmetic.zh-CN.md)

These [short RTX 4080 runs](../../docs/experiments/language-models/minimind.md#what-did-the-runs-cost) used bundled examples. Pretraining starts from random weights. The other runs used cached models. Times include loading and saving inside `Exp.run()`. The methods use different numbers of updates.

| Experiment and source | Training signal | First run and peak allocation |
| --- | --- | --- |
| [MiniMind pretraining](language_models/minimind/minimind_pretrain_exp.py) | [Predict what comes next in 32 short texts](../../docs/experiments/language-models/minimind_pretrain.md) · [中文](../../docs/experiments/language-models/minimind_pretrain.zh-CN.md) | 16 updates, 6.55 s, 1.25 GiB |
| [MiniMind SFT](language_models/minimind/minimind_sft_exp.py) | Learn from the assistant’s replies in [four conversations](assets/minimind/sft_smoke.jsonl) | 5 updates, 5.00 s, 2.31 GiB |
| [MiniMind LoRA](language_models/minimind/minimind_lora_exp.py) | [Train a small adapter](../../docs/experiments/language-models/minimind.md#train-and-merge-a-lora-adapter) on the same chat format | GPU training, CPU merge |
| [MiniMind DPO](language_models/minimind/minimind_dpo_exp.py) | [Rank pairs of replies](../../docs/experiments/language-models/minimind.md#learn-from-preferred-replies) after SFT | 2 updates, 3.63 s, 1.51 GiB |
| [MiniMind PPO](language_models/minimind/minimind_ppo_exp.py) | [Score replies](../../docs/experiments/language-models/minimind.md#learn-from-a-reward-model) with a reward model and learn a value function | 4 updates, 24.69 s, 5.67 GiB |
| [MiniMind GRPO](language_models/minimind/minimind_grpo_exp.py) | [Compare rewards within each group](../../docs/experiments/language-models/minimind.md#learn-from-a-reward-model) after SFT | 2 updates, 8.90 s, 5.58 GiB |
| [MiniMind Agentic RL](language_models/minimind/minimind_agent_exp.py) | [Call a multiplication tool](../../docs/experiments/language-models/minimind.md#train-with-a-tool) and compare four attempts per problem with GRPO | 2 updates, 18.01 s, 3.46 GiB |

In the [Agentic RL benchmark](../../docs/experiments/language-models/minimind_agent.md) ([工具调用实验](../../docs/experiments/language-models/minimind_agent.zh-CN.md)), compare two and four epochs of tool demonstrations before and after GRPO. Test whether swapping the order of two products changes the answer.

### ImageNet and distributed training

| Experiment and source | What to try | Hardware and data |
| --- | --- | --- |
| [ResNet-50](image_understanding/resnet_exp.py) | [Classify shapes](../../docs/getting-started.md#try-resnet-50-without-imagenet), then train with DDP, FSDP or Accelerate | CPU check. Set `IMAGENET_HOME` for GPU training. |
| [DINOv1](self_supervised/dinov1_exp.py) | [Pretrain without labels and evaluate frozen features](../../docs/experiments/image-understanding/dinov1.md) | CPU check with the `vit` extra. CUDA DDP for ImageNet. |
| [DeiT-S](image_understanding/vit_tp_exp.py) | [Compare tensor and data parallelism](../../docs/experiments/image-understanding/vit_tp.md) | CPU check with the `vit` extra. Two or more GPUs for ImageNet TP. |
| [Monte Carlo π](pi_exp.py) | [Check worker launch](../../docs/running-modes.md#mode-matrix) with `mode=run` | CPU only. No dataset or neural network. |

## Read and adapt a file

Read the `Modes`, `Run`, `Env`, `Needs` and `Out` fields at the top of the file, or print its header from the installed package.

```bash
python -c "import tinyexp.examples.mnist_exp as m; print(m.__doc__)"
```

Keep each component's settings and `build_*` method in one `XXXCfg` class. `run()` dispatches on `mode`. Outputs go to `<output_root>/<exp_name>/`. Give each comparison a separate `exp_name`.

Small datasets ship under [`assets/`](assets/). The [shape dataset](assets/imagenet_smoke/) has one JPEG per class in each split. For the ResNet and ViT checks use `dataloader_cfg.demo_data=true` together with the other overrides in the run header.
