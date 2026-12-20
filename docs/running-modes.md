# Running Modes and Environment Requirements

<a id="choosing-a-mode"></a>

## Mode Matrix

| When to use it | Command pattern | Who creates the workers? |
| --- | --- | --- |
| [Debug in one local process](#direct-single-process) | `python -m pkg.exp launcher=mp` | The current Python process runs the experiment. |
| [Assign CPUs or GPUs to local Ray workers](#local-ray-workers) | `python -m pkg.exp launcher=ray` | The TinyExp driver asks Ray for workers. |
| [Run under PyTorch’s distributed launcher](#torchrun) | `torchrun ... exp.py launcher=mp` | `torchrun` starts each process. |
| [Use an Accelerate machine configuration](#accelerate-launch) | `accelerate launch ... exp.py launcher=mp` | The Accelerate CLI starts each process. |
| [Schedule Ray workers across machines](#static-ray-cluster) | `tinyexp-run-with-ray-cluster ... -- python -m pkg.exp launcher=ray` | The helper starts the cluster and Ray creates the workers. |

The experiment selects its accelerator separately. Use `mode=help` to check its accelerator and launcher defaults before starting a job.

`torchrun` and `accelerate launch` are not valid values for TinyExp's `launcher` field. They create processes externally, so each process must enter TinyExp with `launcher=mp`. Conversely, `launcher=ray` makes the driver call `ray.init()` and create Ray actors according to `ray_cfg`.

The base `TinyExp` class defaults to `launcher=mp`. The bundled MNIST, ResNet, pi, DeiT-S and DINOv1 examples override it to `launcher=ray`.

## Common Requirements

| Check before launch | Requirement |
| --- | --- |
| Python environment | Python `>=3.9,<4.0` with TinyExp and the experiment dependencies installed. The project lockfile covers 3.9–3.14. Set `UV_PYTHON` to select an interpreter. |
| PyTorch build | Match the host OS and, for GPU jobs, the installed driver. |
| Files | Workers need read access to code and datasets and write access to `output_root`. |
| Multiple nodes | Use consistent code, configuration and package versions on every node. |

With compatible PyTorch and TorchVision (CPU or GPU), use the [PyPI command](getting-started.md#from-pypi) or [editable install](getting-started.md#from-source) in that environment. See the installation guide for [matching TorchVision](getting-started.md#pytorch-versions) or [a missing Ray wheel](getting-started.md#without-ray).

In a fresh `dev` checkout, `make install-pytorch` selects a backend and installs the `pytorch` extra without development tools or Ray.
Use `EXTRAS` for the extra listed in the example's run header, as in `make install-pytorch EXTRAS=video`.
Separate multiple extras with commas.

```bash
make install-pytorch
```

For automatic selection in a fresh environment with the published package, run `uv pip install --torch-backend auto 'tinyexp[pytorch]'` in your active virtual
environment. Substitute the extra listed in the example's run header as needed. Plain `pip` uses its configured indexes.

**Installing from `dev` with pip:** choose only the integrations you use. PyPI 0.3.0's `pytorch` extra includes Accelerate, Ray, Redis, W&B and Trackio (Python 3.10+). For development, `make install` includes the last four for tests and leaves the PyTorch backend to you.

| Goal | Run in the `dev` checkout |
| --- | --- |
| Single process or `torchrun` | `python -m pip install -e ".[pytorch]"` |
| `accelerate launch` or ResNet's `hf` backend | `python -m pip install -e ".[pytorch,accelerate]"` |
| Ray workers (MNIST or pi defaults) | `python -m pip install -e ".[pytorch,ray]"` |
| Redis cache without Ray | `python -m pip install -e ".[pytorch,redis]"` |
| Default ResNet with Ray and Redis | `python -m pip install -e ".[pytorch,ray,redis]"` |

For W&B or Trackio, add `wandb` or `trackio` to the list, e.g. `.[pytorch,ray,trackio]`. Trackio requires Python 3.10+. Install the same extras on every worker. See [optional services](#optional-services) for server and logging setup.

For a specific CUDA, ROCm, or vendor build, set up the core environment, then follow the provider's installation
instructions. These commands install the accelerator packages together when the build comes from a separate index.

```bash
make install-without-pytorch
uv pip install --python .venv/bin/python torch torchvision \
  --index <pytorch-index-url> --default-index https://pypi.org/simple
```

With a compatible PyTorch build already installed, add example extras directly, for example with
`uv pip install --python .venv -e '.[video]'`. To keep the environment lean, use the activated environment directly or `uv run --no-dev`. Plain `uv run` also installs development dependencies, including Ray. Selecting an accelerator extra with `uv run`
or `uv sync` uses the locked PyPI build. On Apple Silicon with Python 3.10–3.14, that build requires macOS 14 or newer.

After a source installation, run `source .venv/bin/activate` or use `.venv/bin/python` for the commands below.
The ResNet module path is the same in TinyExp 0.3.0 and the [source checkout](getting-started.md#from-source).
For commands that reference files in the repository, run from the checkout root.

Check the active environment before launching a PyTorch experiment:

```bash
python -c "import sys, torch, torchvision; print(sys.version); print(torch.__version__, torchvision.__version__)"
```

For a distributed run, check the launcher you plan to use: `command -v torchrun`, `command -v accelerate` or `command -v ray`.

For GPU jobs, also check:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

## Plain Python

### Direct single process

```bash
python -m tinyexp.examples.pi_exp \
  launcher=mp \
  pi_cfg.total_samples=100000
```

With `launcher=mp`, `Exp.run()` executes in the current Python process. The experiment’s accelerator selects CPU or GPU.

### Local Ray workers

Run this in the prepared Python environment to request two CPU workers.

```bash
python -m tinyexp.examples.pi_exp \
  launcher=ray \
  ray_cfg.ray_num_worker=2 \
  ray_cfg.ray_num_cpus_per_worker=1 \
  ray_cfg.ray_num_gpus_per_worker=0 \
  pi_cfg.total_samples=100000
```

The module invocation (`python -m`) gives workers an import path for the experiment class. The driver calls `ray.init()`, creates a placement group and launches Ray actors. When Ray finds `uv run` among the driver's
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

| Worker setting | Accepted values or behavior |
| --- | --- |
| `ray_cfg.ray_num_worker` | A positive count, or `-1` to size from available CPU/GPU resources at startup. |
| `ray_cfg.ray_num_cpus_per_worker` | Positive CPU allocation per worker. |
| `ray_cfg.ray_num_gpus_per_worker` | Zero or more GPUs per worker. GPU workers need visible GPUs and CUDA-enabled PyTorch. |
| `ray_cfg.ray_placement_timeout_s` | Wait up to 120 seconds by default when capacity exists but is busy. Requests above total capacity fail immediately. Timeouts report total and available resources. |

Every node needs an importable `ray` package and enough resources for its assigned bundles. Participating nodes host equal worker counts, with contiguous `RANK` values on each node and `LOCAL_RANK` starting at 0. The zero-CPU TCPStore actor in placement-group bundle 0 handles rendezvous, so the head can be CPU-only and rank 0 can run elsewhere.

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

With two CUDA GPUs and eight logical CPUs, assign one GPU to each of the two default MNIST workers:

```bash
python -m tinyexp.examples.mnist_exp accelerator_cfg.accelerator=ddp ray_cfg.ray_num_gpus_per_worker=1 exp_name=mnist_ray_ddp
```

## TorchRun

```bash
torchrun --standalone --nproc-per-node=2 -m tinyexp.examples.mnist_exp launcher=mp
```

This launches two MNIST processes on CPU. PyTorch’s `torchrun` supplies `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR` and `MASTER_PORT`. With `launcher=mp`, each process executes the experiment directly.

For explicit rendezvous settings, run the two-process Monte Carlo example below.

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

CPU distributed jobs use `CPUAccelerator` and PyTorch's Gloo backend. When `WORLD_SIZE > 1`, `CPUAccelerator` wraps the model with `DistributedDataParallel`, so gradients and model parameters are synchronized across processes. GPU distributed jobs using TinyExp's `DDPAccelerator` require:

- CUDA-enabled PyTorch.
- NVIDIA GPUs visible to each process.
- NCCL support, because `DDPAccelerator` initializes the `nccl` backend.
- A process count that does not exceed the intended visible GPU count for one-process-per-GPU DDP.

For a single-node GPU example:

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

For multi-node TorchRun, every node needs the same environment, source code, and data view. The rendezvous address and port must be reachable between nodes. Configure `--nnodes`, `--node-rank`, and the rendezvous arguments according to the PyTorch `torchrun` contract.

## Accelerate Launch

On `dev`, [add the `accelerate` extra](#common-requirements) for the CLI or `HFAccelerator`. The `video` extra also brings in Accelerate through PEFT. The six CPU experiments and native PyTorch backends work without it.

`accelerate launch` starts the processes. Use `launcher=mp` for the same reason as TorchRun.

```bash
accelerate launch --cpu --num-processes=1 -m tinyexp.examples.pi_exp launcher=mp
```

The following portable smoke test verifies the Accelerate entry path with one CPU process:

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

A multi-GPU launch can use the existing DDP accelerator when CUDA and NCCL are available:

```bash
accelerate launch \
  --multi-gpu \
  --num-processes=2 \
  tinyexp/examples/image_understanding/resnet_exp.py \
  launcher=mp \
  accelerator_cfg.accelerator=ddp \
  redis_cfg.redis_cache_enabled=false
```

Accelerate multi-CPU execution depends on the distributed configuration and installed CPU communication backend. A
`--cpu --num-processes=2` command is not a portable guarantee that two processes will be created. Use the verified
TorchRun CPU recipe when explicit local CPU process counts are required.

Accelerate settings can come from explicit CLI arguments or a file created by `accelerate config`. Prefer explicit arguments in reproducible scripts so machine-local defaults do not silently change the topology.

| Accelerator inside the experiment | Available recipes | What it selects |
| --- | --- | --- |
| `cpu` or `ddp` | MNIST, ResNet | TinyExp’s CPU or DDP accelerator. `accelerate launch` creates the processes. |
| `fsdp` | ResNet | PyTorch FSDP shards parameters, gradients and optimizer state. ResNet-50 fits on a modern GPU and serves as an integration check. |
| `hf` | ResNet | `HFAccelerator` wraps `accelerate.Accelerator` and supports `accelerator_cfg.mixed_precision`. Select it explicitly with `accelerator_cfg.accelerator=hf`. |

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

| Where to run the helper | What happens |
| --- | --- |
| Head (`--node-rank=0`) | Starts the Ray head and waits for the requested nodes. It then runs the command after `--` with `RAY_ADDRESS` set. |
| Other nodes (one unique rank each) | Join the same head. Supply the same node count, head address, port and command on every node. |

Activate the prepared environment on each node and invoke the helper directly. For multi-node jobs it runs `ray stop --force` at startup and cleanup, so use nodes dedicated to this runtime. Calling the helper through `uv run` can activate Ray’s automatic `uv` environment for the driver.

On the head, use the experiment’s default resources with the following command.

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

| To use | What you need |
| --- | --- |
| Redis cache | Ray manages Redis for `launcher=ray`. For `launcher=mp`, use the [Redis wrapper](#redis-helper-lifecycle-in-multi-node-jobs) or connect to an existing service. |
| W&B | Credentials and network access, or offline mode. |
| Trackio | Python 3.10+ for local runs in `<output_root>/trackio`. |
| SwanLab | The `tinyexp[swanlab]` extra. Offline runs go to `<output_root>/swanlab/<project>`. |

### Redis setup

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
### Experiment tracking

Add `GeneralTrackCfgMixin` to expose all three trackers. Each can be enabled independently.

- MNIST and ResNet trackers log `loss`, `lr`, and `epoch` from rank 0 every 20 training steps and at the end of each
  epoch. ResNet also logs the last step when a run reaches `max_train_steps`. Validation logs `val_metric` at the
  training or checkpoint step.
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
  torchrun --nproc-per-node=8 -m tinyexp.examples.image_understanding.resnet_exp \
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
