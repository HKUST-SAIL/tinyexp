# 用两张显卡训练图像分类模型 DeiT-S

[DeiT 原项目](https://github.com/facebookresearch/deit)

**有两张显卡时，是让它们分别看不同的图片，还是让它们一起算同一批图片？** 第一种叫数据并行（DDP），每张卡上都有完整的模型。第二种叫张量并行（TP），把模型里的一部分计算拆给两张卡。下面用视觉 Transformer 模型 DeiT-S 比较速度、显存和准确率。

<a id="measured-on-2-rtx-4080-deit-s-224-amp"></a>

## 两张 RTX 4080 上的实测结果

输入为 224 × 224 的图片，开启自动混合精度。每秒处理的图片数按实际不同的输入计算。

| 并行方式 | 每个进程的批量 | 每步耗时 | 每秒处理图片数 | 单卡峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| 数据并行（DDP=2） | 256 | 294.7 毫秒 | 1,737 | 13.44 GB |
| 张量并行（TP=2） | 256 | 841.0 毫秒 | 304 | 8.61 GB |
| 张量并行（TP=2） | 384 | 1,262.5 毫秒 | 304 | 12.87 GB |

每个进程的批量都是 256 时，DDP 一步共看 512 张图，TP 一步共看 256 张图。TP 每卡节省 4.83 GB 显存，吞吐量为 DDP 的 17%。在这两张 16 GB 的卡上，DDP 批量为 288、TP 批量为 512 时分别耗尽显存。

用官方权重评估 ImageNet 时，单卡首选类别的准确率为 79.82%，两卡张量并行为 79.81%。另一次实验用 **8 张 H200 做数据并行**，从零训练 300 轮，耗时 17 小时 56 分，准确率为 **79.84%**。详见[验证记录](#cross-check-record)。

## 准备数据

把环境变量 `IMAGENET_HOME` 或配置项 `dataloader_cfg.data_root`（默认 `./data/imagenet/`）指向 ImageNet-1k 根目录。每个类别单独一个文件夹。完整训练用约 128 万张训练图，单独评估官方模型只需 5 万张验证图。

```
<root>/train/<wnid>/*.JPEG    # 1.28M images, 1000 class dirs (full training)
<root>/val/<wnid>/*.JPEG      # 50k images (eval-only cross-check)
```

## 训练、评估和测速

在[源码仓库](../../getting-started.zh-CN.md#from-source)根目录运行 `python -m pip install -e ".[vit]"`，安装 ViT 实验依赖。
使用 `dev` 时，下面的 Ray 命令需要 `.[vit,ray]`。要记录本地指标或启用字节缓存，再分别加上 `trackio` 或 `redis`。

下面的默认命令使用两张 GPU 做张量并行，训练 300 轮。采用 AdamW，权重衰减 0.05，预热 5 轮后使用余弦学习率，启用重复数据增强、mixup 0.8 和 cutmix 1.0。

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp
```

想在本机查看训练曲线，可以启用 Trackio。

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp trackio_cfg.enable_trackio=true
TRACKIO_DIR=./output/trackio trackio show --project TinyExp
```

如果改过输出目录，把 `TRACKIO_DIR` 设为 `<output_root>/trackio`。训练记录 `train_loss`、`train_lr`、`test_loss`、`test_acc1`、`test_acc5`、`epoch` 和 `n_parameters`。单独评估只记录测试损失和两项准确率，准确率单位是百分比。`mode=bench` 不启动记录工具。

只想检查预测是否正确，可以下载官方检查点做评估，预期 top-1 为 79.8% 左右，允许相差 0.1 个百分点。

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp mode=eval \
    module_cfg.pretrained_from=https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth
```

下面两条性能测试命令分别测量 TP 和 DDP 的吞吐量与显存。

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp mode=bench
python -m tinyexp.examples.image_understanding.vit_tp_exp mode=bench accelerator_cfg.accelerator=ddp
```

没有 ImageNet 或显卡时，可以先用模拟数据检查流程。Ray 启动两个工作进程，各用两个 CPU，通信后端为 Gloo。模拟数据只有 64 条，默认批量是 256，`drop_last=True` 会丢掉不足一批的数据，所以这里把批量改为 8。

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp dataloader_cfg.fake_data=true dataloader_cfg.input_size=32 \
    dataloader_cfg.train_batch_size_per_device=8 dataloader_cfg.val_batch_size_per_device=8 \
    module_cfg.img_size=32 module_cfg.num_classes=10 epochs=1 max_train_steps=4 \
    ray_cfg.ray_num_gpus_per_worker=0.0 ray_cfg.ray_num_cpus_per_worker=2
```

下面用单机 8 张 H200 或 H800 做数据并行，训练 300 轮。共享文件系统较慢时，可以让 Ray 启动 Redis，把 JPEG 原始字节缓存在内存中。

```bash
python -m tinyexp.examples.image_understanding.vit_tp_exp accelerator_cfg.accelerator=ddp \
    ray_cfg.ray_num_worker=8 redis_cfg.redis_cache_enabled=true redis_cfg.redis_cache_max_memory=300
```

学习率按官方公式 `lr × global_batch / 512` 线性缩放。总批量 512 时学习率为 `5e-4`，总批量 1,024 时为 `1e-3`。下面的 H200 实验每次更新处理 `8 × 256 = 2048` 张图，学习率为 `2e-3`。

<a id="cross-check-record"></a>

## 验证记录

| 检查内容 | 条件 | 结果 |
| --- | --- | --- |
| 数值一致性 | CPU、Gloo、FP32，`tests/examples/test_vit_tp_exp.py` | TP=2 的分类分数和单步梯度与单进程结果在 `atol=1e-5` 内一致。拆分与官方合并的 QKV 前向输出在 `atol=1e-6` 内一致。 |
| 官方检查点 | 50,000 张验证图 | 单卡 top-1 和 top-5 为 **79.82% 和 94.95%**，两卡 TP 为 **79.81% 和 94.94%**。参考 top-1 为 79.8%。 |
| 从零训练 | 8 张 H200，DDP，300 轮 | top-1 为 **79.84%**，top-5 为 **94.99%**。论文报告值为 79.8% 和约 95.0%。 |
| 吞吐量和显存 | 两张 RTX 4080 | [实测数据](#measured-on-2-rtx-4080-deit-s-224-amp)中，TP 每卡占用显存更少，DDP 每秒处理的图片更多。 |

H200 实验每轮约 3.5 分钟，包含完整验证。第 45、113、181、249 和 299 轮的 top-1 分别为 58.6%、69.7%、74.1%、78.4% 和 79.84%。`<output_root>/<exp_name>/` 下有每轮的 `log.txt` 记录，以及采用官方合并 QKV 布局的 `last.ckpt` 和 `best.ckpt`。

开启 Redis 后，`RASampler(num_repeats=3)` 每轮访问约三分之一的不同样本，约三轮后 6 个分片缓存了全部 1,281,167 张训练图。缓存预热后，每步读取数据约 0.6 毫秒，完整一步约 0.25 秒。

相关回归测试还覆盖两处实现。`DDPAccelerator.reduce` 先把 CPU 张量移到计算设备，方便 NCCL 在每轮结束时同步指标。`store_and_run_exp` 找到 `python -m` 启动的实验类对应的可导入模块，方便 Ray 按引用传递这个类。

## 为什么选 DeiT-S？

张量并行按注意力头拆分工作。DeiT-S 有 6 个头，两张卡各分 3 个。DeiT-Ti 只有 3 个，无法平分给两张卡。同样，DeiT-S 的 6 个头也不能平分给 8 张卡。DeiT-S 共有 22,050,664 个参数。

## 代码来源和实现差异

| 组件 | 来源 |
| --- | --- |
| Transformer 块、注意力、多层感知机和图像分块嵌入 | timm 的 `vision_transformer`，按 timm 0.3.2 的 DeiT 行为配置，注意力采用本地拆分 QKV 的实现。 |
| 结构参数和权重地址 | [facebookresearch/deit](https://github.com/facebookresearch/deit/tree/7e160fe4) 的 `models.py`。 |
| 训练、评估、图像变换、采样器和指标 | 同一版本的 `engine.py`、`main.py`、`datasets.py`、`samplers.py` 和 `utils.py`。 |
| Mixup、数据变换、损失缩放和学习率调度 | timm 1.0 及以上。 |

`TPAccelerator` 对 `attn.q/k/v` 和 `mlp.fc1` 使用 PyTorch 的 `ColwiseParallel`，对 `attn.proj` 和 `mlp.fc2` 使用 `RowwiseParallel`。每个注意力头在本地使用 `scaled_dot_product_attention`，支持的 CUDA 设备可使用 FlashAttention。

| 相对原版的调整 | 原因和影响 |
| --- | --- |
| D1. 把 `attn.qkv` 拆为 `q`、`k`、`v` | 按注意力头切分。`convert_fused_qkv_to_split` 和 `convert_split_qkv_to_fused` 负责转换，保存时沿用官方布局。 |
| D2. 注意力变形时使用 `-1` | 每个进程使用自己的局部形状，TP=1 时和原版一致。 |
| D3. 增加 `mode=bench` | 用合成输入单独测吞吐量和显存。 |
| D4. TP 大于 1 时关闭 EMA | 完整的滑动平均权重副本需要每步收集所有分片，开销很大。 |
| D5、D6. 各 TP 进程共享批次和随机种子 | 并行计算需要相同输入，原版的 `seed + rank` 适用于 DDP。 |
| D7. 可选 Redis 缓存 | 保留 `ImageFolder` 的原始字节，写入失败时回到磁盘读取，默认关闭。 |
| D8. 检查训练批次数 | `drop_last=True` 丢掉所有样本时，训练前抛出 `ValueError`。 |
| D9. 可选 W&B 和 Trackio | 编号为 0 的进程发布与 JSON 日志一致的指标，即使出现异常也在清理加速器前结束记录。默认关闭。 |
