# 从零训练小型语言模型 MiniMind，让它练习续写

[实验代码](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_pretrain_exp.py) · [上游实现](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98)

**看到“太阳从东方”，你会接着写什么？** 你可能会想到“升起”。语言模型也在做类似的预测。它每次猜下一个文字片段，把猜出的片段接到末尾，再继续猜。

[MiniMind](https://github.com/jingyaogong/minimind) 是 Jingyao Gong 和其他贡献者开发的小型语言模型。TinyExp 根据 [Apache License 2.0](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/LICENSE) 改编了原项目的训练代码。这个实验分两步进行。

1. **先学续写。** 给模型读短文，让它根据前文预测后面的内容。这一步叫**预训练**，得到的模型叫**基础模型**。
2. **再学回答问题。** 在同一个模型上继续训练，给它看“太阳从哪边升起？”和“东方。”这样的示范问答。这一步叫**监督微调（SFT）**。

内置的 32 条短文足够观察模型的预测怎样变化。训练后，它给“太阳从东方”续写的仍然只有 `，。`。下面看看为什么预测得分改善了，句子却还不通顺。

## 训练和评估

训练需要一张支持 BF16 的 CUDA 显卡，评估用 CPU 即可。如果手边只有 CPU，可以先[用 Tiny GPT 预测下一个字符](tiny_gpt.zh-CN.md)。

在仓库根目录打开终端，使用已安装 CUDA 版 PyTorch 的独立 Python 3.12 环境。安装依赖后，先用 `mode=help` 查看配置，再运行训练和评估。模型从随机参数开始训练，无需下载已有模型。

```bash
python -m pip install -e ".[pytorch]" "transformers==4.57.6" "datasets==3.6.0"
export CUDA_VISIBLE_DEVICES=0
python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp mode=help
python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp launcher=mp
OMP_NUM_THREADS=2 python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp mode=eval
```

## 看懂训练结果

打开 `output/minimind_pretrain_exp/`。`log.txt` 记录了训练过程和续写结果。`last.ckpt` 是保存训练进度的文件，里面有模型学到的参数，也叫**权重**。下一步教模型回答问题时会用到这个文件。

模型把 32 条中英文短文读了两遍，每次读 4 条，更新了 16 次。评估时，用另外 6 条没参与训练的短文，分别考一考训练前后的模型。

- **看预测。** `val_loss` 是验证损失，衡量模型预测原文时的错误程度。它从 8.97 降到 7.18，说明模型平均给原文中实际出现的片段分配了更高的概率。`ppl` 是困惑度，由 `exp(val_loss)` 算出。在同一组文本上，两者都是越低越好。
- **读续写。** 续写时，模型每次选出概率最高的片段，再用自己的输出继续预测。即使它更擅长预测原文中的标点，也可能连续输出标点。试着在评估命令末尾加上 `prompt="春天来了"`，看看换个开头会发生什么。

## 换成自己的短文

把短文保存成 JSONL 文件，每行写一条，例如 `{"text":"风吹过湖面。"}`。训练和验证各用一个文件，下面的命令展示了怎样指定文件路径。

内置分词器把文字切成小片段，每个片段叫一个 **token**。每条正文最多保留 `max_seq_len - 2` 个 token，首尾各留一个位置标记开始（BOS）和结束（EOS）。模型预测正文和结束标记，计算平均损失时跳过用来补齐长度的位置。

## 用上游小样本复现

从 [MiniMind 数据集](https://huggingface.co/datasets/jingyaogong/minimind_dataset) 的 `pretrain_t2t_mini.jsonl` 取前 256 KiB。第 1–256 行用于训练，第 257–288 行用于验证。也可以直接指定自己的两份 JSONL 文件。

```bash
curl -fL --range 0-262143 --max-filesize 524288 https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl -o mini.part
head -n 256 mini.part > train.jsonl
sed -n '257,288p' mini.part > val.jsonl
python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp exp_name=mini \
    dataloader_cfg.data_path=train.jsonl dataloader_cfg.max_seq_len=340 \
    dataloader_cfg.train_batch_size_per_device=8 train_cfg.accumulation_steps=3 \
    train_cfg.epochs=1 train_cfg.save_interval=4
OMP_NUM_THREADS=2 python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp exp_name=mini mode=eval \
    dataloader_cfg.val_path=val.jsonl dataloader_cfg.max_seq_len=340 dataloader_cfg.train_batch_size_per_device=8
```

每次更新最多累积 3 个微批次，共 24 条。最后 16 条仍更新一次。每批按有效目标 token 数加权，梯度裁剪、余弦学习率和保存间隔均按优化器更新计数。中途恢复时，在原训练命令后添加 `resume_from=./output/mini/last.ckpt`，沿用原数据、种子和各项训练设置。更大语料可将批量设为 8、累积步数设为 32，每次最多处理 256 条。

| 训练集 | 更新次数 | 验证目标数 | 验证损失，随机 → 训练后 | 困惑度，随机 → 训练后 | 训练耗时 | 峰值分配显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 内置 32 条 | 16 | 105 | 8.9683 → 7.1755 | 7850.04 → 1306.97 | 6.55 秒 | 1.25 GiB |
| 上游 256 条 | 11 | 5494 | 8.8809 → 7.4976 | 7193.00 → 1803.78 | 6.84 秒 | 2.41 GiB |

单张 RTX 4080、PyTorch 2.11.0、BF16、种子 42。两次训练先后在同一进程运行，计时覆盖 `Exp.run()`，包含加载和保存，评估单独运行。第二次训练处理 51,596 个有效目标，约 7,547 个/秒。两行验证集不同，适合各自比较训练前后。启用确定性算法并设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 后，从第 4 步恢复到第 11 步的模型和优化器与连续运行逐张量一致。默认 CUDA 计算可能有微小差异。

全部 288 条输入和标签与上游实现逐元素一致。另取前 24 条、每批 8 条，关闭梯度累积，在确定性设置下更新 3 次，全部参数与上游模型完全相同。开启累积时，TinyExp 按有效目标数加权，上游对各微批的损失等权平均。

## 用示范对话教模型回答问题

`BASE` 指向刚才训练出的基础模型。如果用了上游小样本，把它改为 `./output/mini/last.ckpt`。下面先用 4 条示范对话做监督微调（SFT），让模型学习助手应该怎样回答。接着给它看同一问题的两个回答，告诉它哪一个更好。这种训练叫直接偏好优化（DPO）。每次通过 `model_cfg.pretrain_path` 指定上一步保存的模型。

```bash
BASE=./output/minimind_pretrain_exp/last.ckpt
python -m tinyexp.examples.language_models.minimind.minimind_sft_exp exp_name=local_sft model_cfg.pretrain_path="$BASE"
SFT=./output/local_sft/last.ckpt
python -m tinyexp.examples.language_models.minimind.minimind_dpo_exp exp_name=local_dpo model_cfg.pretrain_path="$SFT"
python -m scripts.compare_minimind --local-only --plain-text --prompt 太阳从东方 "$BASE" "$SFT" ./output/local_dpo/last.ckpt
python -m scripts.compare_minimind --local-only "$BASE" "$SFT" ./output/local_dpo/last.ckpt
```

第一条对比命令使用 BOS 和正文，第二条使用聊天模板。两个命令都只读取本地权重。在上游 256 条的实验里，SFT 更新了 5 次，再从同一份 SFT 分别训练 DPO、PPO 和 GRPO。检查点权重都变了，但对“太阳从东方”的续写都重复逗号直到长度上限。短训练验证了权重传递，学会流畅续写仍需更多训练。

也可以把同一份 `$SFT` 传给 [LoRA、PPO 或 GRPO](minimind.zh-CN.md)。PPO 和 GRPO 示例还需要奖励模型，[调用乘法工具的示例](minimind.zh-CN.md#train-with-a-tool)直接在本地核对答案。省略 `model_cfg.pretrain_path` 时，下游示例默认使用上游公开权重。
