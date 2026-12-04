# Running Modes and Environment Requirements

TinyExp separates three concerns that are easy to confuse:

- The command that creates processes: plain `python`, `torchrun`, `accelerate launch`, or the Ray cluster helper.
- The TinyExp `launcher` setting: `mp` or `ray`.
- The accelerator built by the experiment, such as `CPUAccelerator`, `DDPAccelerator`, or a custom use of `HFAccelerator`.

The command alone does not select all three. Check the experiment defaults with `mode=help` before launching a job.

## Mode Matrix

| Run style | Typical command | Required TinyExp launcher | Process owner | Main use |
| --- | --- | --- | --- | --- |
| Plain Python, one process | `python -m pkg.exp launcher=mp` | `mp` | Current Python process | Local debug |
| Plain Python, local Ray workers | `python -m pkg.exp launcher=ray` | `ray` | TinyExp's driver asks Ray to create workers | Local Ray runs |
| TorchRun | `torchrun ... exp.py launcher=mp` | `mp` | PyTorch `torchrun` | Explicit PyTorch distributed launch |
| Accelerate launch | `accelerate launch ... exp.py launcher=mp` | `mp` | Hugging Face Accelerate CLI | External process launch using Accelerate configuration |
| Static Ray cluster | `tinyexp-run-with-ray-cluster ... -- python -m pkg.exp launcher=ray` | `ray` | `tinyexp-run-with-ray-cluster` starts the cluster; Ray creates the experiment workers | Multi-node Ray scheduling |

`torchrun` and `accelerate launch` are not valid values for TinyExp's `launcher` field. They create processes externally, so each process must enter TinyExp with `launcher=mp`. Conversely, `launcher=ray` makes the driver call `ray.init()` and create Ray actors according to `ray_cfg`.

The base `TinyExp` class defaults to `launcher=mp`. The bundled MNIST, ResNet, pi, and DeiT-S examples override it to `launcher=ray`.

## Common Requirements

All modes require:

- Python `>=3.9,<4.0`.
- TinyExp and the experiment's Python dependencies installed in the active environment.
- A PyTorch build compatible with the host operating system and, for GPU jobs, the installed NVIDIA driver and CUDA runtime.
- Read access to experiment code and datasets, and write access to `output_root`.
- Consistent code, configuration, and package versions in every process or cluster node participating in a job.

Install the source development environment with:

```bash
make install
```

Or install the published package with:

```bash
pip install "tinyexp[pytorch]"
```

TinyExp keeps Ray and its Python-level dependencies in the core installation. PyTorch, TorchVision, and Accelerate are provided by the optional `pytorch` extra. This avoids pretending that Python package metadata can choose a compatible CPU, CUDA, ROCm, or vendor-specific build for every machine. The universal `uv.lock` records Python- and operating-system-aware resolutions for the extra; accelerator runtime selection remains machine-specific.

For the default PyPI PyTorch build, use:

```bash
make install-pytorch
# or: pip install "tinyexp[pytorch]"
```

This convenience extra resolves the default PyPI builds recorded in `uv.lock`; it is not a universal CUDA/driver compatibility choice. For a machine that needs a machine-specific CUDA, ROCm, or vendor build, install the base project without the extra, then install all accelerator packages together using the target machine's instructions:

```bash
make install-without-pytorch
# Install torch/torchvision from the machine-specific index/build, while
# keeping PyPI available for accelerate and other regular packages.
uv pip install --python .venv/bin/python torch torchvision accelerate \
  --index <pytorch-index-url> --default-index https://pypi.org/simple
# Or use uv's PyTorch backend selector where supported, e.g.:
# uv pip install --python .venv/bin/python torch torchvision accelerate --torch-backend cu126
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Python 3.14 requires PyTorch/TorchVision builds that publish compatible `cp314` wheels; this is an ABI requirement, not a CUDA-version requirement. The PyTorch packages are optional, so ordinary `uv run` keeps a machine-selected accelerator build in place and does not require a repeated `--no-sync` flag. Use `make install` (which is intentionally non-exact) on such a machine, and avoid exact `uv sync` without `--inexact` afterward. The Ray-specific interaction with `uv run` is described below.

After a source installation, either activate the environment once:

```bash
source .venv/bin/activate
```

or replace `python` in the examples with `.venv/bin/python`. A published-package installation should use the Python
environment in which `pip install "tinyexp[pytorch]"` was run.

Check the active environment before launching:

```bash
python -c "import sys, torch, ray, accelerate; print(sys.version); print(torch.__version__); print(ray.__version__); print(accelerate.__version__)"
command -v torchrun
command -v accelerate
command -v ray
```

For GPU jobs, also check:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

## Plain Python

Plain Python has two behaviors, selected by the experiment configuration.

### Direct single process

With `launcher=mp`, TinyExp runs `Exp.run()` in the current process. No external launcher creates additional processes:

```bash
uv run python -m tinyexp.examples.pi_exp \
  launcher=mp \
  pi_cfg.total_samples=100000
```

This is the smallest environment for debugging. The experiment's accelerator still controls whether it uses CPU or GPU.

### Local Ray workers

With `launcher=ray`, the Python process becomes a Ray driver. TinyExp calls `ray.init()`, creates a placement group, and launches Ray actors. Start the driver as `python -m pkg.exp`, not `python exp.py`, so the experiment class reaches the workers by import path (details in `RayCfgMixin`):

```bash
python -m tinyexp.examples.pi_exp \
  launcher=ray \
  ray_cfg.ray_num_worker=2 \
  ray_cfg.ray_num_cpus_per_worker=1 \
  ray_cfg.ray_num_gpus_per_worker=0 \
  pi_cfg.total_samples=100000
```

Use the prepared environment's `python` for this mode, not `uv run`. When Ray finds `uv run` among the driver's
ancestors, its `uv` integration packages the working directory and starts workers through `uv` instead of the
environment already installed on each node, which TinyExp's examples and cluster helper expect. How TinyExp was
installed (`pip`, `uv sync`) does not matter; only a `uv run` ancestor does. If the command must go through `uv run`,
disable the integration before Ray is imported:

```bash
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python -m tinyexp.examples.mnist_exp
```

You can also set the worker count and the CPUs/GPUs reserved per worker on the command line:

```bash
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python -m tinyexp.examples.pi_exp \
  launcher=ray \
  ray_cfg.ray_num_worker=2 \
  ray_cfg.ray_num_cpus_per_worker=1 \
  ray_cfg.ray_num_gpus_per_worker=0 \
  pi_cfg.total_samples=100000
```

Requirements:

- The `ray` Python package must import successfully.
- The machine must have enough resources for every worker bundle.
- `ray_cfg.ray_num_worker` must be `-1` or a positive integer. `-1` sizes workers from the CPU/GPU resources
  available when the run starts.
- `ray_cfg.ray_num_cpus_per_worker` must be positive.
- `ray_cfg.ray_num_gpus_per_worker` must be non-negative.
- `ray_cfg.ray_placement_timeout_s` controls how long TinyExp waits for the placement group; the default is 120 seconds.
- Requests that exceed the cluster's total CPU or GPU capacity fail before placement starts. If the total capacity is
  sufficient but currently busy, placement waits up to the configured timeout; a timeout reports total and currently
  available CPU/GPU resources.
- GPU workers require a CUDA-enabled PyTorch installation and visible GPUs.
- Ranks are assigned node by node (`RANK` contiguous within a node, `LOCAL_RANK` from 0), so every participating
  node must host the same number of workers.
- Multi-worker runs rendezvous through a zero-CPU TCPStore actor in placement-group bundle 0, so the Ray head does not
  need to host rank 0 or provide a GPU.

If `RAY_ADDRESS` already points to a reachable Ray cluster, `ray.init()` can attach to that cluster. Otherwise, Ray starts a local runtime.

Ray forwards worker stdout asynchronously. `RayCfgMixin.get_ray_run_result()` is a synchronous channel for one short
rank-zero result that the driver prints after all workers finish (`None` by default); it is not meant for logs or
large outputs. `RayCfgMixin`'s docstring has the worker-side pattern.

The MNIST example uses `seed=42` by default for repeatable model initialization and dropout behavior. Override it explicitly when comparing runs across launchers or cluster topologies.

For configuration inspection without starting workers:

```bash
python -m tinyexp.examples.mnist_exp \
  mode=help \
  ray_cfg.ray_num_worker=1 \
  ray_cfg.ray_num_gpus_per_worker=0
```

## TorchRun

`torchrun` is installed with PyTorch. It creates worker processes and supplies the distributed environment variables consumed by TinyExp accelerators, including `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, and `MASTER_PORT`.

Always override bundled examples with `launcher=mp` so each `torchrun` process executes the experiment directly:

```bash
torchrun --standalone --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp
```

The MNIST command uses its default CPU accelerator. This two-process Monte Carlo example sets the rendezvous
address and port explicitly:

```bash
uv run torchrun \
  --nnodes=1 \
  --node-rank=0 \
  --nproc-per-node=2 \
  --master-addr=127.0.0.1 \
  --master-port=29500 \
  -m tinyexp.examples.pi_exp \
  launcher=mp \
  pi_cfg.total_samples=100000
```

CPU distributed jobs use `CPUAccelerator` and PyTorch's Gloo backend. When `WORLD_SIZE > 1`, `CPUAccelerator` wraps the model with `DistributedDataParallel`, so gradients and model parameters are synchronized across processes. GPU distributed jobs using TinyExp's `DDPAccelerator` require:

- CUDA-enabled PyTorch.
- NVIDIA GPUs visible to each process.
- NCCL support, because `DDPAccelerator` initializes the `nccl` backend.
- A process count that does not exceed the intended visible GPU count for one-process-per-GPU DDP.

For a single-node GPU example:

```bash
uv run torchrun \
  --nnodes=1 \
  --node-rank=0 \
  --nproc-per-node=2 \
  --master-addr=127.0.0.1 \
  --master-port=29500 \
  tinyexp/examples/resnet_exp.py \
  launcher=mp \
  accelerator_cfg.accelerator=ddp \
  redis_cfg.redis_cache_enabled=false
```

For multi-node TorchRun, every node needs the same environment, source code, and data view. The rendezvous address and port must be reachable between nodes. Configure `--nnodes`, `--node-rank`, and the rendezvous arguments according to the PyTorch `torchrun` contract.

## Accelerate Launch

`accelerate launch` is another external process owner. Use `launcher=mp` for the same reason as TorchRun.

```bash
accelerate launch --cpu --num-processes=1 -m tinyexp.examples.pi_exp launcher=mp
```

The following portable smoke test verifies the Accelerate entry path with one CPU process:

```bash
uv run accelerate launch \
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

A multi-GPU launch can use the existing DDP accelerator when CUDA and NCCL are available:

```bash
uv run accelerate launch \
  --multi-gpu \
  --num-processes=2 \
  tinyexp/examples/resnet_exp.py \
  launcher=mp \
  accelerator_cfg.accelerator=ddp \
  redis_cfg.redis_cache_enabled=false
```

Accelerate multi-CPU execution depends on the distributed configuration and installed CPU communication backend. A
`--cpu --num-processes=2` command is not a portable guarantee that two processes will be created. Use the verified
TorchRun CPU recipe when explicit local CPU process counts are required.

Accelerate settings can come from explicit CLI arguments or a file created by `accelerate config`. Prefer explicit arguments in reproducible scripts so machine-local defaults do not silently change the topology.

There are two distinct Accelerate integrations:

1. `accelerate launch` can create processes for an experiment that still builds TinyExp's `CPUAccelerator` or `DDPAccelerator`.
2. `HFAccelerator` adapts `accelerate.Accelerator` to TinyExp's accelerator protocol, but an experiment must construct it explicitly.

The bundled MNIST example accepts `accelerator_cfg.accelerator=cpu` and `accelerator_cfg.accelerator=ddp`.
The ResNet example additionally accepts `accelerator_cfg.accelerator=fsdp` (PyTorch FSDP sharding of
parameters, gradients, and optimizer state — a correctness and integration smoke test as ResNet-50 itself
fits on a modern GPU) and `accelerator_cfg.accelerator=hf` (the `HFAccelerator` adapter over
`accelerate.Accelerator`, including its native mixed precision via `accelerator_cfg.mixed_precision`).
Using `accelerate launch` does not automatically select `HFAccelerator`; the experiment must request it
through `accelerator_cfg.accelerator=hf`.

For multi-machine Accelerate launches, all machines need matching code and environments, and the main process IP and port must be reachable. Supply `--num-machines`, `--machine-rank`, `--main-process-ip`, and `--main-process-port`, or provide equivalent Accelerate configuration.

### Mixed Precision

Every accelerator takes `mixed_precision` (`none` | `fp16` | `bf16`; `CPUAccelerator` is bf16-only) and
validates what it supports. `prepare_model` wraps the module's `forward` in the accelerator's autocast and casts the
returned tensors back to fp32, as `accelerate` does. A loop therefore gets mixed precision with or without its own
`accelerator.autocast()` and sees the same dtypes under every accelerator; opening `accelerator.autocast()` around a
forward pass (as the MNIST and ResNet examples do) is a harmless no-op nesting and still covers work outside `forward`.
Parameters, gradients, communication and checkpoints stay fp32. `fp16` also enables a `GradScaler`; for gradient
clipping under it, see `tinyexp.tiny_engine.accelerator.base_accelerator`.

## Static Ray Cluster

`tinyexp-run-with-ray-cluster` starts a Ray head on node rank 0, joins Ray workers from the remaining nodes, and runs the command only on the head after the requested nodes are alive. The command should use `launcher=ray` so the TinyExp driver attaches to the cluster through the injected `RAY_ADDRESS`.

The plain `tinyexp-run-with-ray-cluster` and `python` commands below are intentional. Starting this command tree
through `uv run` would also make `uv run` an ancestor of the Ray driver and can enable Ray's automatic `uv` runtime
environment. Activate the prepared environment on every node before invoking the helper.

On every node, provide the same node count and head address, with a unique node rank. On the head, to use the
experiment’s default resource requests:

```bash
tinyexp-run-with-ray-cluster --node-count 2 --node-rank 0 --head-addr 10.0.0.1 --ray-port 6380 -- \
  python -m tinyexp.examples.pi_exp launcher=ray
```

To request two CPU workers with one CPU each, use the following head command instead:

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

On the worker node:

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

The command after `--` is required on every node for a uniform invocation, but only node rank 0 executes it.

Multi-node requirements:

- `ray` and Python executables must be available on every node. Use `--ray-bin` and `--python-bin` when they are not on `PATH`.
- The helper owns the Ray runtime on each participating node: it runs `ray stop --force` before startup and during cleanup. Do not use it on a node whose existing Ray runtime must remain active.
- In multi-node mode, `--node-rank` must be in `[0, --node-count)`, `--ray-port` must be a fixed port in `1..65535`, and `--wait-timeout` bounds Ray head/node readiness.
- Each node must use compatible Python, TinyExp, PyTorch, Ray, and experiment dependency versions.
- Custom experiment modules must be importable on every node. The helper does not distribute source code or create environments.
- Dataset paths used by a scheduled worker must exist on that worker, either through a shared filesystem or equivalent per-node data layout.
- The head address must be reachable from every worker and must not resolve to loopback for a multi-node job.
- Firewalls and security groups must allow Ray's head port and Ray's node-to-node runtime traffic. The head port defaults to `6379`; choose an unused `--ray-port` when that port is occupied. The selected head port must also be outside Ray's configured worker port range. Dashboard, metrics, client, and other Ray runtime ports may also need explicit network policy.
- Ray's ports are unauthenticated, so run the cluster only on a trusted network. With `--include-dashboard=true` the dashboard binds `--dashboard-host` (default `127.0.0.1`); its job API runs arbitrary code, so set a reachable address such as `0.0.0.0` only on a trusted network, or reach it through an SSH tunnel.
- Aggregate Ray cluster resources must satisfy the requested placement group. A job waits if resources exist in theory but cannot be placed with the requested bundle shape or placement strategy.
- The Ray head may be CPU-only. GPU worker bundles and the distributed TCPStore are placed on eligible worker nodes according to the resolved placement group.

When `--node-count=1`, the helper executes the command unchanged: it does not start a static Ray cluster and does not run `ray stop`, so an existing Ray runtime on the node is left alone. A command with `launcher=ray` may still start a local Ray runtime itself.

Check every node before launch:

```bash
ray --version
python -c "import tinyexp, torch, ray; print(tinyexp.__file__); print(torch.__version__); print(ray.__version__)"
```

## Optional Services

Redis and experiment tracking requirements are independent of the four launch styles. Add `GeneralTrackCfgMixin`
when an experiment needs the W&B, Trackio and SwanLab configs. Each tracker can be enabled independently.

- Enabling Redis cache requires a reachable Redis service. Its owner depends on the launcher: `launcher=ray` starts
  and stops Redis itself; launches without Ray (`launcher=mp` under `python`, `torchrun` or `accelerate launch`)
  wrap the command with `tinyexp-run-with-redis`. The wrapper refuses a `launcher=ray` command (exit code 2)
  before starting anything; it reads the launcher from the command's `launcher=` override or the experiment's default.
- TinyExp-managed standalone Redis requires `redis-server` on the host that starts it.
- TinyExp-managed Redis Cluster also requires `redis-cli` on the coordinating host.
- Multi-node Redis (Redis Cluster, and the `tinyexp-run-with-redis` HTTP rendezvous on port `26379`) listens on
  the node's network address and, by default, has no password: anyone who reaches those ports can read or poison
  the cache. Export `TINYEXP_REDIS_PASSWORD` with the same value on every node to require it. For `launcher=ray`,
  set it on the driver and in each node's environment **before starting Ray**. Actors and workers inherit their
  node's environment. For `tinyexp-run-with-redis`, set it before launching each wrapper. TinyExp-started Redis
  sets `requirepass`, and its clients, `redis-cli` and the wrapper's child command use the same password.
  The rendezvous connects directly to the head over plaintext HTTP. Use a trusted network for Redis and the
  rendezvous. Unset or empty keeps the passwordless behavior. A self-managed Redis that requires the same
  password also works through `redis_cfg`.
- Ray-managed Redis Cluster startup and readiness use `redis_cfg.redis_cluster_startup_timeout_s` (30 seconds by
  default). The `tinyexp-run-with-redis` wrapper uses its `--wait-timeout` option for the multi-node registration,
  cluster creation, and readiness deadline.
- The ResNet example enables Redis cache by default. Set `redis_cfg.redis_cache_enabled=false` when Redis is not installed or desired.
- MNIST and ResNet trackers log `loss`, `lr`, and `epoch` from rank 0 every 20 training steps and at the end of each
  epoch. ResNet also logs the last step when a run reaches `max_train_steps`. Validation logs `val_metric` at the
  training or checkpoint step.
- Enabling W&B requires suitable credentials and network access, or an explicitly configured offline mode.
- Enabling Trackio needs no account or network: MNIST, ResNet and ViT write runs below `<output_root>/trackio`
  (default `./output/trackio`). View MNIST/ResNet runs with
  `TRACKIO_DIR=./output/trackio trackio show --project Baselines` (ViT uses `--project TinyExp`),
  replacing `./output` with your `output_root`. Custom experiments pass `output_root=self.output_root` to
  `build_trackio`. The builder sets `TRACKIO_DIR` before importing Trackio; if you import Trackio yourself first,
  set the same directory before that import. Trackers are initialized and finished on rank 0 for training and
  standalone evaluation. Trackio requires Python 3.10+ and is excluded from TinyExp's Python 3.9 installations.
- Install `tinyexp[swanlab]` and set `swanlab_cfg.enable_swanlab=true` in MNIST, ResNet or ViT. Rank 0 writes
  offline logs to `<output_root>/swanlab/<project>` (`Baselines` for MNIST and ResNet, `TinyExp` for ViT).
  Use `swanlab sync <run_dir>` to upload an offline run later. For a local dashboard, install
  `swanlab[dashboard]` (`uv pip install --prerelease allow 'swanlab[dashboard]'`), set `swanlab_cfg.mode=local`,
  and run `swanlab watch <output_root>/swanlab/<project>`. Set `swanlab_cfg.mode=online` to upload during training
  with SwanLab credentials; the extra includes `pysocks`, so a `socks5h://` proxy in `https_proxy` also works.
  Custom experiments can add `SwanlabCfgMixin` and pass `output_root=self.output_root` to `build_swanlab`.

### Redis helper lifecycle in multi-node jobs

For example, let the wrapper manage Redis for a ResNet-50 TorchRun job:

```bash
export IMAGENET_HOME=/path/to/imagenet
tinyexp-run-with-redis -- \
  torchrun --nproc-per-node=8 -m tinyexp.examples.resnet_exp \
  launcher=mp redis_cfg.redis_cache_enabled=true
```

The wrapper owns and stops only the Redis processes it starts. If another Redis server already serves a configured
port, startup fails without taking over or stopping that server. Connect to externally managed Redis through
`redis_cfg` directly instead of wrapping the command.

`tinyexp-run-with-redis` is a per-process wrapper, not a long-lived Redis service manager. It starts Redis resources
for the command it launches and stops the resources owned by that wrapper as soon as the child command exits, whether
the child succeeds or fails. In multi-node mode, the HTTP rendezvous is used only to register nodes and create the
Redis Cluster during startup; it is not a finish barrier.

When a multi-node training process fails, the distributed training job is considered failed and must be restarted as
a whole by the external process supervisor or launcher. The supervisor must terminate the remaining wrappers; their
signal handlers stop their child processes and destroy the Redis resources they own. TinyExp deliberately does not add
heartbeat, lease, or a global terminal-state protocol here: Redis exists only for the lifetime of the command on each
node, and a failed multi-node job is expected to be torn down rather than kept alive for coordination.

Check Redis system commands when cache management is enabled:

```bash
command -v redis-server
command -v redis-cli
```

## Choosing a Mode

Use direct `python` with `launcher=mp` for the smallest local debug loop. Use local `launcher=ray` when the experiment should exercise TinyExp's Ray resource orchestration. Use TorchRun when PyTorch's distributed launcher is the deployment contract. Use Accelerate launch when its machine configuration or launch integrations are required. Use the static Ray cluster helper when workers must be scheduled across an existing set of reachable machines.
