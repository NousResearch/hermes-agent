"""Local inference engines (llama.cpp built in; plugins add more via ``ctx.register_local_engine``).

Model ids: llama.cpp models are bare; another engine's are ``<engine>:<model>`` and only a prefix
naming a registered non-builtin engine is split, so a bare id containing ``:`` stays llama.cpp's.

``llamacpp`` is not a ``ProviderRegistry`` builtin name (that would make the registry refuse the
in-tree registration too): plugin registrations of it are refused by :func:`validate_plugin_engine`,
which the ``register_local_engine`` registrar row runs before the registry is touched.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Optional

from agent.local_engine import LocalEngine
from agent.provider_registry import ProviderRegistry, is_available_safe, lower_key

logger = logging.getLogger(__name__)

BUILTIN = "llamacpp"
NAME_RE = re.compile(r"^[a-z][a-z0-9-]{1,31}$")

_registry: ProviderRegistry[LocalEngine] = ProviderRegistry(
    label="Local engine", provider_cls=LocalEngine, logger=logger, normalize=lower_key,
)
_registry.export(globals())
_builtin_lock = threading.Lock()


def validate_name(name: str, *, plugin: bool = False) -> str:
    key = lower_key(name)
    if not NAME_RE.match(key):
        raise ValueError(f"engine name {name!r} must match {NAME_RE.pattern}")
    if plugin and key == BUILTIN:
        raise ValueError("engine name 'llamacpp' is reserved for the built-in engine")
    return key


def validate_plugin_engine(engine: LocalEngine) -> None:
    validate_name(engine.name, plugin=True)


def _ensure_builtin() -> None:
    """Register the llama.cpp engine on first use (lazy: keeps local_runtime's import cost off startup)."""
    with _builtin_lock:
        if _registry.snapshot_registration(BUILTIN) is None:
            from hermes_cli.local_runtime.engine import LlamaCppEngine

            _registry.register(LlamaCppEngine())


def engines() -> list[LocalEngine]:
    _ensure_builtin()
    merged = _registry.merged()
    rest = sorted((e for k, e in merged.items() if k != BUILTIN), key=lambda e: e.display_name.lower())
    return [merged[BUILTIN], *rest]


def get_engine(name: str) -> Optional[LocalEngine]:
    _ensure_builtin()
    return _registry.merged().get(lower_key(name))


def split_model_id(model: str) -> tuple[str, str]:
    prefix, sep, rest = (model or "").partition(":")
    key = lower_key(prefix)
    if sep and rest and key != BUILTIN and _registry.merged().get(key) is not None:
        return key, rest
    return BUILTIN, model


def qualify(engine_name: str, model_id: str) -> str:
    key = lower_key(engine_name)
    return model_id if key == BUILTIN else f"{key}:{model_id}"


def local_model_ids() -> list[str]:
    """Every available engine's models, qualified (llama.cpp's stay bare)."""
    ids: list[str] = []
    for engine in engines():
        if not is_available_safe(engine, logger, "local engine %s.is_available() raised %s"):
            continue
        try:
            ids += [qualify(engine.name, m.id) for m in engine.list_models()]
        except Exception:  # health: allow BLE001 -- one broken engine must not hide the others' models
            logger.warning("local engine %s list_models failed", engine.name, exc_info=True)
    return ids
