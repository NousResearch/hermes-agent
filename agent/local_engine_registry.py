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
    if plugin and _is_provider_name(key):
        raise ValueError(f"engine name {name!r} is a provider id or alias: '{key}:<model>' would select that provider")
    return key


def _is_provider_name(key: str) -> bool:
    """True when ``key`` names a provider anywhere a ``<name>:<model>`` id is parsed: ``/model`` input
    (``hermes_cli.models``), the provider tables and aliases (``hermes_cli.providers``), and the auth
    registry with its plugin-declared aliases (``hermes_cli.auth.resolve_provider``)."""
    from hermes_cli import providers
    from hermes_cli.auth import AuthError, resolve_provider
    from hermes_cli.models import _KNOWN_PROVIDER_NAMES

    if key in _KNOWN_PROVIDER_NAMES or key in providers.ALIASES or providers.normalize_provider(key) != key:
        return True
    try:
        resolve_provider(key)
    except AuthError:  # unknown provider: not one of theirs
        return False
    return True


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


def plugin_engines() -> list[LocalEngine]:
    """Registered non-builtin engines in the current profile scope; never registers (or imports) llama.cpp."""
    merged = _registry.merged()
    return sorted((e for k, e in merged.items() if k != BUILTIN), key=lambda e: e.display_name.lower())


def known_engine_names() -> set[str]:
    """Non-builtin engine names registered in any profile of this process. One process serves many
    profiles, so a name here that this profile can't see is an engine plugin that is disabled here."""
    return _registry.names_in_any_scope() - {BUILTIN}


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


def _engine_model_ids(engine: LocalEngine) -> list[str]:
    """``engine``'s qualified model ids; ``[]`` when it is unavailable or its listing raises."""
    if not is_available_safe(engine, logger, "local engine %s.is_available() raised %s"):
        return []
    try:
        from agent.local_engine_call import QUICK_CALL_TIMEOUT_S, call_engine

        return [qualify(engine.name, m.id)
                for m in call_engine(engine, "list_models", engine.list_models, QUICK_CALL_TIMEOUT_S)]
    except Exception:  # health: allow BLE001 -- one broken engine must not hide the others' models
        logger.warning("local engine %s list_models failed", engine.name, exc_info=True)
        return []


def local_model_ids() -> list[str]:
    """Every available engine's models, qualified (llama.cpp's stay bare)."""
    return [m for engine in engines() for m in _engine_model_ids(engine)]


def plugin_model_ids() -> list[str]:
    """Available non-builtin engines' models, qualified. Never touches llama.cpp, so a picker paint
    that lists staged GGUFs itself doesn't also poll the built-in engine's router."""
    return [m for engine in engines() if engine.name != BUILTIN for m in _engine_model_ids(engine)]


def engine_model_ids(engine_name: str) -> list[str]:
    """One engine's qualified model ids (``[]`` for an unknown or unavailable engine)."""
    engine = get_engine(engine_name)
    return _engine_model_ids(engine) if engine is not None else []
