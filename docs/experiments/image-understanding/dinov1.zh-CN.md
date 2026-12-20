# 用 DINOv1 从没有标签的图片中学习

[DINOv1 论文](https://arxiv.org/abs/2104.14294) · [原项目](https://github.com/facebookresearch/dino)

**同一张照片，一次只看局部，一次看到几乎全图，模型能认出它们来自同一张图吗？** DINOv1 用这个思路训练视觉 Transformer（ViT）。训练时只需要图片，之后再用有标签的图片检验模型学到的特征能否区分类别。

训练中有两个模型。学生看同一张图片的两块大裁剪和多块小裁剪，尝试预测教师在**另一个大裁剪**上的输出。教师的输出先减去中心值，再让高分选项更突出。中心值跟踪所有进程中教师原始输出的平均值。每次更新学生后，教师的权重都向学生靠近一点，这种平滑更新叫指数移动平均（EMA）。

`tinyexp.examples.self_supervised.dinov1_exp` 提供三种模式。

| 模式 | 数据 | 训练什么 | 看什么结果 |
| --- | --- | --- | --- |
| `train` | `train/` 下的图片，可以直接放文件，无需标注或验证集 | 学生的特征提取网络和投影头 | DINO 损失和 `last.ckpt` 中的教师模型 |
| `linear_eval` | `train/<类别>/` 和 `val/<类别>/`，类别名一致 | 固定教师的特征提取网络，只训练一个线性分类器 | 验证准确率和 `linear_probe/best.ckpt` |
| `knn_eval` | 同上 | 不训练新参数，每张验证图由最相似的训练图片投票分类 | 20 个近邻加权投票的准确率 |

## 在 ImageNet 上能认对多少张图？

参照官方 [Vanilla DINO 训练方案](https://github.com/facebookresearch/dino/tree/main#vanilla-dino-training-sauropod)，用 ViT-S/16 预训练 100 轮。TinyExp 每次更新共处理 512 张图片。两种评估使用同一个最终教师模型、全部 1,281,167 张训练图和 50,000 张验证图。下表的 top-1 表示首选答案正确的比例。

| 评估方式 | TinyExp | 官方结果 | 相差几个百分点 |
| --- | ---: | ---: | ---: |
| 加权 20 近邻，`T=0.07` | 69.59%（34,795/50,000） | 69.3% | +0.29 |
| 线性分类器，最佳第 94 轮 | 73.92% | 74.0% | −0.08 |
| 线性分类器，最后第 100 轮 | 73.90% | 74.0% | −0.10 |

如果前五个候选类别中有正确答案就算答对（top-5），最终线性分类器的准确率为 91.41%。

## 先用 CPU 跑完预训练和评估

激活环境，在 [`dev` 源码仓库](../../getting-started.zh-CN.md#from-source)里运行 `python -m pip install -e ".[vit]"`。下面的 CPU 实验无需 Ray 或 Redis。第一条命令查看配置，第二条用内置的 5 张几何图形训练一个只有两个 Transformer 块的小模型，更新一次。

```bash
python -m tinyexp.examples.self_supervised.dinov1_exp mode=help
OMP_NUM_THREADS=1 python -m tinyexp.examples.self_supervised.dinov1_exp \
  output_root=./output-dino-smoke launcher=mp accelerator_cfg.accelerator=cpu dataloader_cfg.demo_data=true \
  dataloader_cfg.num_workers=0 dataloader_cfg.batch_size_per_device=5 \
  model_cfg.image_size=64 model_cfg.embed_dim=48 model_cfg.depth=2 \
  model_cfg.hidden_dim=64 model_cfg.out_dim=128 \
  dataloader_cfg.local_size=32 dataloader_cfg.local_crops=2 \
  train_cfg.epochs=1 train_cfg.warmup_epochs=0
```

接下来用带标签的训练图形训练线性分类器，再用另外 5 张图形评估。程序从检查点读取网络尺寸，无需重新指定模型参数。

```bash
OMP_NUM_THREADS=1 python -m tinyexp.examples.self_supervised.dinov1_exp \
  output_root=./output-dino-smoke launcher=mp accelerator_cfg.accelerator=cpu dataloader_cfg.demo_data=true \
  dataloader_cfg.num_workers=0 mode=linear_eval probe_cfg.epochs=1 \
  resume_from=./output-dino-smoke/dinov1_exp/last.ckpt
```

在 `./output-dino-smoke/dinov1_exp/log.txt` 中查找 `DINO loss` 和 `Linear probe`。这里一共只有 5 类，前五个候选必然包含正确答案，所以 top-5 总是 100%。

## 用 ImageNet 训练和评估

把 `IMAGENET_HOME` 或 `dataloader_cfg.data_root` 设为数据集根目录。预训练只需要 `train/` 下的图片。两种评估都需要有标签的训练集和验证集，评估数据也可以来自另一个数据集。

```bash
torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp
torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp \
  mode=linear_eval resume_from=./output/dinov1_exp/last.ckpt
torchrun --nproc-per-node=8 -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp \
  mode=knn_eval resume_from=./output/dinov1_exp/last.ckpt
```

| 设置 | 预训练默认值 |
| --- | --- |
| 特征提取和投影 | ViT-S/16，384 通道、12 个块、6 个注意力头。投影部分为 3 层感知机，含归一化的 256 维瓶颈层和 65,536 个原型。 |
| 裁剪 | 2 张 224 × 224 的大图，各覆盖原图面积的 40%–100%。8 张 96 × 96 的小图，各覆盖 5%–40%。 |
| 温度和动量 | 学生温度 0.1，教师温度 0.04，中心动量 0.9。 |
| 优化器 | FP32 AdamW，每个进程每批 64 张，基础学习率为 `0.0005 × global_batch / 256`。 |
| 调度 | 共 100 轮，前 10 轮预热，随后学习率按余弦曲线降到 `1e-6`。权重衰减从 0.04 升至 0.4，教师动量从 0.996 升至 1。 |

直接运行 `python -m tinyexp.examples.self_supervised.dinov1_exp` 默认用 Ray，每个工作进程申请 1 张 GPU 和 9 个 CPU。单卡直接运行可加 `launcher=mp`。

共享文件系统较慢时，可以开启默认关闭的 Redis 缓存。它保存 `train/` 和 `val/` 中图片的原始字节，随机裁剪和颜色变换仍会每次重新计算。Ray 会管理 Redis，使用 `torchrun` 时可用下面的辅助命令。

```bash
tinyexp-run-with-redis -- torchrun --standalone --nproc-per-node=8 \
  -m tinyexp.examples.self_supervised.dinov1_exp launcher=mp \
  redis_cfg.redis_cache_enabled=true
```

`redis_cfg.redis_cache_max_memory` 指定总缓存容量，单位是 GiB。查不到缓存时程序会读取原文件。已有外部缓存时，参见 [Redis 的启动和清理](../../running-modes.zh-CN.md#redis-helper-lifecycle-in-multi-node-jobs)。

### 恢复训练和复用评估结果

- 预训练每隔 `train_cfg.save_every` 轮（默认 10 轮）和最后一轮写入 `<output_root>/<exp_name>/last.ckpt`。`model_state_dict` 保存学生，`extra_state` 保存教师、中心值、模型配置和每轮步数。文件还包含 AdamW 状态、已完成的轮次和总步数。
- 中断后，在原命令末尾加 `resume_from=/path/to/last.ckpt`，从下一轮继续。保持数据、模型、批量、进程分布、种子和调度设置一致。
- 线性评估拼接教师最后 4 个块归一化后的 CLS 特征，层数不足时使用全部块。分类器用带动量的 SGD 和余弦学习率训练 100 轮。`linear_probe/best.ckpt` 保存验证 top-1 最高的分类器、类别名、块数和预训练检查点路径。复用时请同时保留预训练检查点。
- 近邻评估只用最后一个块。两组图片都固定缩放并居中裁剪。每张验证图与所有经过 L2 归一化的训练图特征比较，最近的 20 张按 `exp(cosine_similarity / 0.07)` 加权投票。样本不足 20 张时全部参与，计分前会去掉采样器补齐的样本。
