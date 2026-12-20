"""Interchangeable training backends implementing ``AcceleratorProtocol`` (see ``base_accelerator``).

| class | backend / device | mixed_precision | when to use |
| --- | --- | --- | --- |
| `CPUAccelerator` | gloo, CPU | none, bf16 | debugging, CI, CPU-only training (DDP when world_size > 1) |
| `DDPAccelerator` | nccl, CUDA required | none, fp16, bf16 | standard multi-GPU data parallel |
| `FSDPAccelerator` | nccl, CUDA required | none, fp16, bf16 | shard params/grads/optimizer state (FULL_SHARD) |
| `TPAccelerator` | nccl on CUDA, else gloo | n/a | tensor parallel, tp_size == world_size (`vit_tp_exp`) |
| `HFAccelerator` | Hugging Face Accelerate | no, fp16, bf16 (`no`, not `none`) | when launching with `accelerate launch` |

All read ``RANK``/``WORLD_SIZE``/``LOCAL_RANK`` from the environment, so construct them inside the
worker (inside ``Exp.run()``), never in the driver. Only ``HFAccelerator`` loads the optional ``accelerate``
extra. Experiments usually select a backend from config, e.g. ``accelerator_cfg.accelerator=ddp``.

Exports: the five classes above, ``AcceleratorProtocol``, ``BaseAccelerator``.
"""

from importlib import import_module
from importlib.util import find_spec

from .base_accelerator import AcceleratorProtocol, BaseAccelerator

# CPU experiments must not require the distributed APIs of newer PyTorch builds.
_BACKENDS = ("CPUAccelerator", "DDPAccelerator", "FSDPAccelerator", "TPAccelerator")
__all__ = ["AcceleratorProtocol", "BaseAccelerator", *_BACKENDS]
if find_spec("accelerate") is not None:
    __all__.append("HFAccelerator")


def __getattr__(name: str) -> type:
    if name not in _BACKENDS and name != "HFAccelerator":
        raise AttributeError(name)
    backend = name.removesuffix("Accelerator").lower()
    return getattr(import_module(f".{backend}_accelerator", __name__), name)
