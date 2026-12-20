"""Internal helpers; experiments normally use them through the mixins.

- ``log_utils.tiny_logger_setup``: loguru file+console logger (used by ``LoggerCfgMixin``).
- ``model_utils.update_ema``: in-place EMA update of a model copy.
- ``ray_utils``: placement groups, worker env vars and rendezvous for ``RayCfgMixin``.
- ``redis_utils``: Redis client/cluster managers behind ``RedisCfgMixin`` and ``tinyexp-run-with-redis``.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from types import ModuleType


def import_optional(name: str) -> ModuleType:
    """Load an integration only when enabled, preserving errors from its own dependencies."""
    with optional_imports(name, name):
        return import_module(name)


@contextmanager
def optional_imports(extra: str, *modules: str) -> Iterator[None]:
    """Suggest the experiment extra only for missing top-level packages in this block."""
    try:
        yield
    except ModuleNotFoundError as exc:
        name = exc.name
        if name not in modules:
            raise
        requirement = " (Python 3.10+)" if name == "trackio" else ""
        message = (
            f'Missing {name}{requirement}. Run `python -m pip install "tinyexp[{extra}]"` or '
            f'`python -m pip install -e ".[{extra}]"` from source.'
        )
        if name == "ray":
            message += (
                " If pip cannot find a Ray wheel for your Python version or platform, use launcher=mp"
                " for experiments that support it, or run Ray in a compatible environment (tested on Python 3.12)."
            )
        raise ModuleNotFoundError(message, name=name) from exc
