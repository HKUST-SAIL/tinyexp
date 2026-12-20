"""Internal helpers; experiments normally use them through the mixins.

- ``log_utils.tiny_logger_setup``: loguru file+console logger (used by ``LoggerCfgMixin``).
- ``model_utils.update_ema``: in-place EMA update of a model copy.
- ``ray_utils``: placement groups, worker env vars and rendezvous for ``RayCfgMixin``.
- ``redis_utils``: Redis client/cluster managers behind ``RedisCfgMixin`` and ``tinyexp-run-with-redis``.
"""

from importlib import import_module
from types import ModuleType


def import_optional(name: str) -> ModuleType:
    """Load an integration only when enabled, preserving errors from its own dependencies."""
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        requirement = " (Python 3.10+)" if name == "trackio" else ""
        message = (
            f'Missing {name}{requirement}. Install "tinyexp[{name}]" or run '
            f'`python -m pip install -e ".[{name}]"` from source.'
        )
        raise ModuleNotFoundError(message, name=name) from exc
