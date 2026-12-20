# 运行方式与环境要求

第一次在自己电脑上跑实验，可以先看[单进程示例](#direct-single-process)。如果想让多个进程分担计算，先决定由谁启动进程，再选择每个进程用 CPU 还是 GPU。

<a id="choosing-a-mode"></a><a id="mode-matrix"></a>

## 怎样选择启动方式？

| 需求 | 命令形式 | 谁负责启动工作进程？ |
| --- | --- | --- |
| [在本机调试](#direct-single-process) | `python -m pkg.exp launcher=mp` | 当前 Python 进程直接运行实验。 |
| [在本机给每个进程分配 CPU 或 GPU](#local-ray-workers) | `python -m pkg.exp launcher=ray` | TinyExp 主控进程向 Ray 申请资源并创建工作进程。 |
| [使用 PyTorch 的分布式启动器](#torchrun) | `torchrun ... exp.py launcher=mp` | `torchrun` 启动各进程。 |
| [沿用 Accelerate 的机器配置](#accelerate-launch) | `accelerate launch ... exp.py launcher=mp` | Accelerate 命令行工具启动各进程。 |
| [用 Ray 在多台机器上分配任务](#static-ray-cluster) | `tinyexp-run-with-ray-cluster ... -- python -m pkg.exp launcher=ray` | 辅助命令启动集群，Ray 创建工作进程。 |

`launcher` 决定谁启动进程。实验另外选择加速器，负责设备和进程间同步。先用 `mode=help` 检查这两项的默认值。`TinyExp` 基类默认使用 `launcher=mp`，内置的 MNIST、ResNet、圆周率、DeiT-S 和 DINOv1 实验默认使用 `launcher=ray`。

使用 `torchrun` 或 `accelerate launch` 时，外部工具已经创建了进程，所以每个进程都传 `launcher=mp`。`launcher` 字段只接受 `mp` 或 `ray`。选择 `ray` 后，主控进程会调用 `ray.init()`，再按 `ray_cfg` 的设置创建 Ray actor（执行任务的工作进程）。

<a id="common-requirements"></a>

## 运行前检查环境

| 检查项 | 要求 |
| --- | --- |
| Python 环境 | Python `>=3.9,<4.0`，已安装 TinyExp 和实验依赖。项目锁文件覆盖 3.9–3.14，可用 `UV_PYTHON` 选择解释器。 |
| PyTorch | 版本与操作系统匹配。使用 GPU 时还要与驱动匹配。 |
| 读写权限 | 工作进程能读取代码和数据，并能写入 `output_root`。 |
| 多机运行 | 所有机器使用一致的代码、配置和依赖版本。 |

已有配套的 PyTorch 和 TorchVision（CPU 或 GPU 版）时，在当前环境中[从 PyPI](getting-started.zh-CN.md#from-pypi) 或[从源码](getting-started.zh-CN.md#from-source)安装 TinyExp 即可。需要[补装 TorchVision](getting-started.zh-CN.md#pytorch-versions) 或[找不到匹配的 Ray 安装包](getting-started.zh-CN.md#without-ray)时，请看安装指南。

在 `dev` 源码仓库中新建实验环境时，下面的命令会自动选择计算后端并安装 `pytorch` 依赖组，无需开发工具或 Ray。需要其他依赖组时，按实验文件开头的说明指定 `EXTRAS`，例如 `make install-pytorch EXTRAS=video`。多个组用逗号分隔。

```bash
make install-pytorch
```

想在全新环境里安装发布版并自动选择计算后端，可激活虚拟环境后运行 `uv pip install --torch-backend auto 'tinyexp[pytorch]'`，按需替换方括号内的依赖组。普通 `pip` 使用它配置的软件包索引。

**用 pip 安装 `dev` 源码时**，按需选择组件。PyPI 0.3.0 的 `pytorch` 依赖组包含 Accelerate、Ray、Redis、W&B 和 Trackio（Python 3.10 及以上）。开发时，`make install` 会安装后四项供测试使用，PyTorch 后端由你选择。

| 用途 | 在 `dev` 仓库根目录运行 |
| --- | --- |
| 单进程或 `torchrun` | `python -m pip install -e ".[pytorch]"` |
| `accelerate launch` 或 ResNet 的 `hf` 后端 | `python -m pip install -e ".[pytorch,accelerate]"` |
| Ray 工作进程（MNIST、π 的默认启动方式） | `python -m pip install -e ".[pytorch,ray]"` |
| 单独使用 Redis 缓存 | `python -m pip install -e ".[pytorch,redis]"` |
| 默认 ResNet（Ray 和 Redis） | `python -m pip install -e ".[pytorch,ray,redis]"` |

要记录实验指标，在方括号内加上 `wandb` 或 `trackio`，例如 `.[pytorch,ray,trackio]`。Trackio 需要 Python 3.10 及以上。每个节点都要安装相同的组件。服务端与日志设置见[可选服务](#optional-services)。

需要特定的 CUDA、ROCm 或厂商版本时，先安装核心环境，再按提供方的说明安装。如果 PyTorch 来自单独的索引，把下面的 `<pytorch-index-url>` 换成对应地址。

```bash
make install-without-pytorch
uv pip install --python .venv/bin/python torch torchvision \
  --index <pytorch-index-url> --default-index https://pypi.org/simple
```

已有兼容的 PyTorch 时，可以直接补装实验依赖，例如 `uv pip install --python .venv -e '.[video]'`。保持环境轻量，请激活环境后直接运行，或使用 `uv run --no-dev`。普通 `uv run` 还会安装包括 Ray 在内的开发依赖。通过 `uv run` 或 `uv sync` 指定加速器依赖组时，会使用锁定的 PyPI 版本。在搭载 Apple 芯片、使用 Python 3.10–3.14 的机器上，这个版本需要 macOS 14 或更高版本。

源码安装后，运行 `source .venv/bin/activate` 激活环境，也可以直接使用 `.venv/bin/python`。TinyExp 0.3.0 和[源码仓库](getting-started.zh-CN.md#from-source)中的 ResNet 模块路径相同。引用仓库内文件的命令请在仓库根目录运行。

运行 PyTorch 实验前，先检查当前解释器和依赖版本。

```bash
python -c "import sys, torch, torchvision; print(sys.version); print(torch.__version__, torchvision.__version__)"
```

分布式训练时，按需检查启动命令的路径：`command -v torchrun`、`command -v accelerate` 或 `command -v ray`。

要用 GPU 时，再确认 CUDA 是否可用、当前进程能看到几张卡。

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

<a id="plain-python"></a>

## 用 Python 启动

<a id="direct-single-process"></a>

### 在当前进程中运行

下面用 10 万个随机样本估算圆周率。`launcher=mp` 直接在当前 Python 进程执行 `Exp.run()`，实验的加速器决定使用 CPU 还是 GPU。

```bash
python -m tinyexp.examples.pi_exp \
  launcher=mp \
  pi_cfg.total_samples=100000
```

<a id="local-ray-workers"></a>

### 在本机启动 Ray 工作进程

在准备好的 Python 环境中运行下面的命令，申请两个工作进程，每个进程用一个逻辑 CPU。

```bash
python -m tinyexp.examples.pi_exp \
  launcher=ray \
  ray_cfg.ray_num_worker=2 \
  ray_cfg.ray_num_cpus_per_worker=1 \
  ray_cfg.ray_num_gpus_per_worker=0 \
  pi_cfg.total_samples=100000
```

用 `python -m` 启动，工作进程就能按模块路径导入实验类。主控进程调用 `ray.init()`，创建一组需要一起调度的资源（placement group），再启动工作进程。若 `RAY_ADDRESS` 指向可访问的集群，Ray 可以接入它，否则会在本机启动。

如果主控进程由 `uv run` 直接或间接启动，Ray 的 uv 集成会打包当前目录，再用 uv 启动工作进程。TinyExp 的示例和集群工具使用各节点已经装好的环境。是否触发这项集成取决于启动命令，与先前用 `pip` 还是 `uv sync` 安装无关。如果必须使用 `uv run`，请在导入 Ray 之前关闭该集成。

```bash
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python -m tinyexp.examples.mnist_exp
```

同样可以在命令行指定进程数和每个进程预留的 CPU、GPU 数量。

```bash
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python -m tinyexp.examples.pi_exp \
  launcher=ray \
  ray_cfg.ray_num_worker=2 \
  ray_cfg.ray_num_cpus_per_worker=1 \
  ray_cfg.ray_num_gpus_per_worker=0 \
  pi_cfg.total_samples=100000
```

| 设置 | 含义 |
| --- | --- |
| `ray_cfg.ray_num_worker` | 正整数表示进程数。`-1` 表示启动时按可用 CPU 和 GPU 资源计算。 |
| `ray_cfg.ray_num_cpus_per_worker` | 每个进程分配的 CPU 数，必须大于零。 |
| `ray_cfg.ray_num_gpus_per_worker` | 每个进程分配的 GPU 数，可以为零。使用 GPU 时，进程需要能看到显卡并安装 CUDA 版 PyTorch。 |
| `ray_cfg.ray_placement_timeout_s` | 集群总资源够但暂时忙碌时，默认等待 120 秒。请求超过总容量时立即报错。超时信息列出总资源和可用资源。 |

每个节点都要能导入 `ray` 并满足分配给它的资源需求。参与计算的节点上进程数相同。`RANK` 是全局编号，在同一节点上连续，`LOCAL_RANK` 是本机编号，从 0 开始。第 0 组资源中的 TCPStore actor 负责让各进程找到彼此，不额外占用 CPU 配额。头节点可以只有 CPU，编号为 0 的训练进程也可以在其他机器上运行。

Ray 异步转发工作进程的标准输出。若要等所有进程结束后再由主控进程打印一条简短结果，可让编号为 0 的进程通过 `RayCfgMixin.get_ray_run_result()` 返回，默认返回 `None`。大量日志和大文件请另行保存。工作进程的写法见 `RayCfgMixin` 的文档字符串。

MNIST 默认用 `seed=42` 控制模型初始化和 dropout。跨启动方式或集群布局比较时，建议显式设置相同的种子。下面只查看配置，不启动工作进程。

```bash
python -m tinyexp.examples.mnist_exp \
  mode=help \
  ray_cfg.ray_num_worker=1 \
  ray_cfg.ray_num_gpus_per_worker=0
```

如果有两张 CUDA 显卡和 8 个逻辑 CPU，可为 MNIST 默认的两个工作进程各分配一张卡：

```bash
python -m tinyexp.examples.mnist_exp accelerator_cfg.accelerator=ddp ray_cfg.ray_num_gpus_per_worker=1 exp_name=mnist_ray_ddp
```

## 用 TorchRun 启动多进程训练

下面用 `torchrun` 启动两个 CPU 进程训练手写数字分类模型。

```bash
torchrun --standalone --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp
```

`torchrun` 设置 `RANK`、`WORLD_SIZE`（进程总数）、`LOCAL_RANK`、`MASTER_ADDR` 和 `MASTER_PORT`。每个进程以 `launcher=mp` 直接执行实验。如果要自己指定各进程会合的地址和端口，可以用下面的两进程圆周率实验。

```bash
torchrun \
  --nnodes=1 \
  --node-rank=0 \
  --nproc-per-node=2 \
  --master-addr=127.0.0.1 \
  --master-port=29500 \
  -m tinyexp.examples.pi_exp \
  launcher=mp \
  pi_cfg.total_samples=100000
```

CPU 分布式任务使用 `CPUAccelerator` 和 PyTorch 的 Gloo 通信后端。`WORLD_SIZE > 1` 时，`CPUAccelerator` 用 `DistributedDataParallel` 包装模型，让各进程同步梯度和模型参数。

GPU 上使用 `DDPAccelerator` 时，需要支持 CUDA 和 NCCL 的 PyTorch，每个进程都要能看到对应的 NVIDIA 显卡。按一卡一进程启动时，进程数不能超过要使用的可见显卡数。下面在一台机器上用两张卡训练 ResNet。

```bash
torchrun \
  --nnodes=1 \
  --node-rank=0 \
  --nproc-per-node=2 \
  --master-addr=127.0.0.1 \
  --master-port=29500 \
  tinyexp/examples/image_understanding/resnet_exp.py \
  launcher=mp \
  accelerator_cfg.accelerator=ddp \
  redis_cfg.redis_cache_enabled=false
```

多机运行时，每台机器使用相同的环境、代码和数据，各节点之间能访问会合地址和端口。按机器总数设置 `--nnodes`，用 `--node-rank` 区分每台机器，并按 `torchrun` 的要求设置会合参数。

<a id="accelerate-launch"></a>

## 用 Accelerate 启动

在 `dev` 上使用 Accelerate 命令行或 `HFAccelerator` 时，[加装 `accelerate` 依赖组](#common-requirements)。`video` 依赖组也会通过 PEFT 引入 Accelerate。六个 CPU 入门实验和原生 PyTorch 后端都可以独立运行。

`accelerate launch` 负责创建进程，因此实验使用 `launcher=mp`。先在 CPU 上试一次。

```bash
accelerate launch --cpu --num-processes=1 -m tinyexp.examples.pi_exp launcher=mp
```

如果要在不同机器上复现同样的单进程运行，可以显式指定各项参数。

```bash
accelerate launch \
  --cpu \
  --num-processes=1 \
  --num-machines=1 \
  --num-cpu-threads-per-process=1 \
  --mixed-precision=no \
  --dynamo-backend=no \
  -m tinyexp.examples.pi_exp \
  launcher=mp \
  pi_cfg.total_samples=100000
```

CUDA 和 NCCL 可用时，可以用下面的命令启动两个 GPU 进程，并在实验内部使用 DDP 加速器。

```bash
accelerate launch \
  --multi-gpu \
  --num-processes=2 \
  tinyexp/examples/image_understanding/resnet_exp.py \
  launcher=mp \
  accelerator_cfg.accelerator=ddp \
  redis_cfg.redis_cache_enabled=false
```

Accelerate 能否启动多个 CPU 进程，取决于分布式配置和已安装的通信后端。`--cpu --num-processes=2` 在有些环境中只会启动一个进程。需要明确控制本机 CPU 进程数时，可以使用上面的 [TorchRun 示例](#torchrun)。

参数可以来自命令行或 `accelerate config` 生成的文件。需要复现时，建议把参数写进命令，以免机器上的默认值改变进程分布。

| 实验内的加速器 | 支持的实验 | 作用 |
| --- | --- | --- |
| `cpu` 或 `ddp` | MNIST、ResNet | `accelerate launch` 负责创建进程，TinyExp 的 CPU 或 DDP 加速器负责计算和同步。 |
| `fsdp` | ResNet | PyTorch FSDP 把参数、梯度和优化器状态分片保存。ResNet-50 单卡也能容纳，可用来检查分片流程。 |
| `hf` | ResNet | `HFAccelerator` 封装 `accelerate.Accelerator`，支持 `accelerator_cfg.mixed_precision`。用 `accelerator_cfg.accelerator=hf` 选择。 |

多机启动时，各机器的环境和代码要一致，并能访问主进程的 IP 和端口。指定 `--num-machines`、`--machine-rank`、`--main-process-ip` 和 `--main-process-port`，或在配置文件中填写等效设置。

<a id="mixed-precision"></a>

### 混合精度

混合精度让部分运算使用较低精度，同时保留高精度的模型参数。`mixed_precision` 可设为 `none`、`fp16` 或 `bf16`。各加速器会检查支持范围，CPU 开启混合精度时只支持 `bf16`。

`prepare_model` 会让模型的 `forward` 在自动混合精度环境中运行，再把返回的张量转回 `fp32`。训练循环中也可以像 MNIST 和 ResNet 那样写 `accelerator.autocast()`，嵌套使用还可覆盖 `forward` 之外的计算。参数、梯度、通信和检查点仍用 `fp32`。`fp16` 还会启用 `GradScaler`，梯度裁剪的写法见[训练循环接口](modules.zh-CN.md#tinyexp.tiny_engine.accelerator.base_accelerator)。

<a id="static-ray-cluster"></a>

## 在多台机器上启动固定规模的 Ray 集群

| 运行位置 | 辅助命令做什么 |
| --- | --- |
| 头节点 `--node-rank=0` | 启动 Ray，等待其他节点加入，设置 `RAY_ADDRESS`，执行 `--` 后面的实验命令。 |
| 其他节点，各用一个不同编号 | 加入同一个头节点。机器总数、头节点地址、端口和实验命令与头节点相同。 |

先在每台机器上激活准备好的环境，直接运行辅助命令。多机模式下，启动和清理时都会执行 `ray stop --force`，请使用专供这次任务的节点。通过 `uv run` 启动可能触发 Ray 的自动 uv 环境。

下面假设头节点地址为 `10.0.0.1`。先在头节点运行，使用实验默认的资源设置。

```bash
tinyexp-run-with-ray-cluster --node-count 2 --node-rank 0 --head-addr 10.0.0.1 --ray-port 6380 -- \
  python -m tinyexp.examples.pi_exp launcher=ray
```

如果希望明确申请两个工作进程，每个用一个 CPU，头节点改用下面这条命令。

```bash
tinyexp-run-with-ray-cluster \
  --node-count=2 \
  --node-rank=0 \
  --head-addr=10.0.0.1 \
  --ray-port=6380 \
  -- \
  python -m tinyexp.examples.pi_exp \
  launcher=ray \
  ray_cfg.ray_num_worker=2 \
  ray_cfg.ray_num_cpus_per_worker=1 \
  ray_cfg.ray_num_gpus_per_worker=0
```

在另一台机器上设置 `--node-rank=1`。如果上一步指定了工作进程数等参数，也请把同样的参数加在这里的 `launcher=ray` 后面。所有节点都要传入 `--` 后面的命令，只有头节点会执行它。

```bash
tinyexp-run-with-ray-cluster \
  --node-count=2 \
  --node-rank=1 \
  --head-addr=10.0.0.1 \
  --ray-port=6380 \
  -- \
  python -m tinyexp.examples.pi_exp \
  launcher=ray
```

启动前逐项检查以下条件。

- 每个节点都能找到 `ray` 和 Python。如果它们不在 `PATH` 中，请用 `--ray-bin` 和 `--python-bin` 指定路径。
- 节点编号从 0 开始，小于 `--node-count`。`--ray-port` 取 1 到 65535 之间的固定端口。`--wait-timeout` 限制等待头节点和其他节点就绪的时间。
- 每个节点上的 Python、TinyExp、PyTorch、Ray 和实验依赖版本兼容。辅助命令不会分发代码或创建环境，因此所有节点都要能导入自定义实验模块。数据通过共享文件系统或相同的本地目录结构提供。
- 各节点都能访问头节点地址，多机运行时不能用回环地址。防火墙和安全组需要放行 Ray 头节点端口和节点间通信。头节点默认端口为 `6379`，如有占用，请用 `--ray-port` 选择空闲且在工作进程端口范围之外的端口。控制台、指标和客户端等端口也可能需要单独配置。
- Ray 端口没有身份验证，请只在可信网络中运行。`--include-dashboard=true` 启用控制台，`--dashboard-host` 默认是 `127.0.0.1`。控制台的任务接口可以执行代码，远程访问可使用 SSH 隧道。只在可信网络中考虑绑定 `0.0.0.0`。
- 集群的总资源要满足请求，各节点还要能按调度策略容纳分给它的资源组，否则任务会等待。头节点可以只有 CPU，GPU 任务和分布式 TCPStore 会按资源组安排在合适的节点上。

`--node-count=1` 时，辅助命令直接执行原命令，既不创建固定集群，也不调用 `ray stop`。已有的 Ray 运行环境会保留，`launcher=ray` 仍可能自行启动本地 Ray。

在每个节点上检查版本和实际导入的代码路径。

```bash
ray --version
python -c "import tinyexp, torch, ray; print(tinyexp.__file__); print(torch.__version__); print(ray.__version__)"
```

<a id="optional-services"></a>

## 可选服务

| 用途 | 需要准备什么 |
| --- | --- |
| Redis 数据缓存 | `launcher=ray` 由 Ray 管理。`launcher=mp` 可以用 [Redis 辅助命令](#redis-helper-lifecycle-in-multi-node-jobs)或连接现有服务。 |
| W&B | 凭据和网络连接，也可以用离线模式。 |
| Trackio | Python 3.10 及以上，本地记录保存在 `<output_root>/trackio`。 |
| SwanLab | 安装 `tinyexp[swanlab]`，离线记录保存在 `<output_root>/swanlab/<project>`。 |

<a id="redis-setup"></a>

### 配置 Redis 缓存

ResNet 默认开启 Redis 缓存。如果未安装 Redis 或暂时用不上，传入 `redis_cfg.redis_cache_enabled=false` 即可。

启用缓存时需要可访问的 Redis 服务。`launcher=ray` 会自行启停 Redis。通过 Python、`torchrun` 或 `accelerate launch` 使用 `launcher=mp` 时，可以在实验命令外加一层 `tinyexp-run-with-redis`。它读取显式指定的 `launcher=` 或实验默认值，遇到 `launcher=ray` 会在启动前以退出码 2 结束。启动单机 Redis 的机器需要 `redis-server`，协调 Redis Cluster 的机器还需要 `redis-cli`。

多机 Redis 和辅助命令用于节点注册的 HTTP 服务（端口 `26379`）监听节点的网络地址，默认没有密码。能访问这些端口的人可以读取或改写缓存。请使用可信网络，节点注册使用明文 HTTP。

要启用密码，请在所有节点设置相同的 `TINYEXP_REDIS_PASSWORD`。使用 Ray 时，在启动 Ray **之前**为主控进程和所有节点设置，工作进程会继承各自节点的环境。使用辅助命令时，在每个节点运行它之前设置。TinyExp 会为 Redis 设置 `requirepass`，客户端、`redis-cli` 和子命令共用该密码。变量留空或未设置时维持无密码模式。也可以通过 `redis_cfg` 连接使用相同密码的外部服务。

Ray 管理 Redis Cluster 时，`redis_cfg.redis_cluster_startup_timeout_s` 控制启动和等待就绪的时限，默认 30 秒。使用辅助命令时，`--wait-timeout` 控制多机注册、建集群和等待就绪的总时限。

<a id="experiment-tracking"></a>

### 记录训练指标

实验继承 `GeneralTrackCfgMixin` 后，可以分别启用 W&B、Trackio 和 SwanLab。训练和单独评估时，编号为 0 的进程负责初始化和关闭记录工具。

MNIST 和 ResNet 每训练 20 步及每轮结束时记录 `loss`、`lr` 和 `epoch`。ResNet 达到 `max_train_steps` 时还记录最后一步。验证指标 `val_metric` 对应训练步数或读取的检查点步数。

**Trackio** 可以离线使用，无需账号。MNIST、ResNet 和 ViT 把记录写到 `<output_root>/trackio`，默认为 `./output/trackio`。运行 `TRACKIO_DIR=./output/trackio trackio show --project Baselines` 查看 MNIST 和 ResNet，ViT 改用 `--project TinyExp`。自定义输出目录时相应替换 `./output`。在自己的实验里给 `build_trackio` 传入 `output_root=self.output_root`。这个方法会先设置 `TRACKIO_DIR` 再导入 Trackio。如果你在其他地方提前导入，请先设置同一目录。Python 3.9 环境不安装 Trackio。

**SwanLab** 需要 `tinyexp[swanlab]`。在 MNIST、ResNet 或 ViT 中设置 `swanlab_cfg.enable_swanlab=true` 即可离线记录。项目名分别为 `Baselines`（MNIST、ResNet）和 `TinyExp`（ViT）。

- 稍后上传时运行 `swanlab sync <run_dir>`。
- 在本地查看时，运行 `uv pip install --prerelease allow 'swanlab[dashboard]'`，设置 `swanlab_cfg.mode=local`，再运行 `swanlab watch <output_root>/swanlab/<project>`。
- 边训练边上传时，设置 `swanlab_cfg.mode=online` 并提供凭据。依赖组含 `pysocks`，可在 `https_proxy` 中使用 `socks5h://` 代理。
- 自定义实验可继承 `SwanlabCfgMixin`，给 `build_swanlab` 传入 `output_root=self.output_root`。

<a id="redis-helper-lifecycle-in-multi-node-jobs"></a>

### 多机任务中 Redis 何时启动和停止？

下面用辅助命令为 TorchRun 启动的 ResNet-50 实验管理 Redis。先把数据路径换成自己的 ImageNet 目录。

```bash
export IMAGENET_HOME=/path/to/imagenet
tinyexp-run-with-redis -- \
  torchrun --nproc-per-node=8 -m tinyexp.examples.image_understanding.resnet_exp \
  launcher=mp redis_cfg.redis_cache_enabled=true
```

辅助命令只管理自己启动的 Redis 进程。如果配置的端口已经有 Redis 在运行，启动会失败并保留原服务。使用现有服务时，直接通过 `redis_cfg` 连接即可。

每个节点的辅助命令都跟随自己的子进程运行。子进程成功或失败退出时，它会立即清理自己启动的 Redis 资源。多机 HTTP 服务只在启动阶段负责注册节点和创建集群，结束时各节点不会通过它互相等待。

如果任一节点训练失败，整次分布式任务需要重新启动。外部进程管理器或启动器负责终止其余节点的辅助命令，后者收到信号后停止子进程并清理 Redis。TinyExp 在这里没有另设心跳、租约或全局结束状态协议。

启用缓存管理时，用下面的命令确认系统工具可用。

```bash
command -v redis-server
command -v redis-cli
```
