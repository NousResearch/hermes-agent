"""The engine registry: the one place that maps a name/alias to its ``EngineStrategy``.

This is the extension point. Built-in engines register on import (``engines/__init__.py``), a
private engine registers from a plugin, and nothing that resolves or launches an engine has to be
edited to add one. Resolution is case-insensitive and alias-aware, so ``provider: llama.cpp`` and
``provider: uzu`` both land on their strategy.
"""

from __future__ import annotations

import threading

from hermes_cli.local_runtime.engines.base import EngineSpec, EngineStrategy

_LOCK = threading.RLock()
_BY_NAME: dict[str, EngineStrategy] = {}
_ALIAS_TO_NAME: dict[str, str] = {}
_DEFAULT_NAME: str | None = None


class EngineConflictError(RuntimeError):
    """A second engine tried to claim a name or alias already taken by a different engine."""


def register_engine(strategy: EngineStrategy, *, default: bool = False) -> None:
    """Register ``strategy`` under its name and every alias. Idempotent for the same instance.

    ``default=True`` makes it the engine chosen when config names none — the first engine
    registered with ``default`` wins, so a plugin cannot silently displace the built-in default.
    Raises ``EngineConflictError`` when a name or alias is already held by a DIFFERENT engine, so
    a typo'd alias surfaces at registration instead of routing requests to the wrong server.
    """
    global _DEFAULT_NAME
    if not isinstance(strategy, EngineStrategy):
        raise TypeError(f"{strategy!r} does not satisfy the EngineStrategy protocol")
    spec: EngineSpec = strategy.spec
    name = spec.name.strip().lower()
    if not name:
        raise ValueError("engine spec.name must be non-empty")
    with _LOCK:
        existing = _BY_NAME.get(name)
        if existing is not None and existing is not strategy:
            raise EngineConflictError(f"engine name {name!r} is already registered")
        for alias in {name, *(a.strip().lower() for a in spec.aliases)}:
            owner = _ALIAS_TO_NAME.get(alias)
            if owner is not None and owner != name:
                raise EngineConflictError(
                    f"alias {alias!r} is already registered to engine {owner!r}")
            _ALIAS_TO_NAME[alias] = name
        _BY_NAME[name] = strategy
        if default and _DEFAULT_NAME is None:
            _DEFAULT_NAME = name


def get_engine_strategy(name_or_alias: str | None = None) -> EngineStrategy:
    """The strategy for ``name_or_alias``, or the default engine when it is None/blank/``"auto"``.

    Raises ``KeyError`` when no engine claims the name and there is no default, so a misconfigured
    engine fails loudly at boot rather than silently serving with llama.cpp.
    """
    _ensure_builtins()
    with _LOCK:
        key = (name_or_alias or "").strip().lower()
        if key in ("", "auto", "default"):
            if _DEFAULT_NAME is None:
                raise KeyError("no default inference engine is registered")
            return _BY_NAME[_DEFAULT_NAME]
        resolved = _ALIAS_TO_NAME.get(key)
        if resolved is None:
            raise KeyError(f"no inference engine registered for {name_or_alias!r}")
        return _BY_NAME[resolved]


def resolve_engine_name(name_or_alias: str | None) -> str | None:
    """The canonical engine name an alias maps to, or None when nothing claims it. Pure lookup:
    never raises and never falls back to the default — callers that need "which engine owns this
    provider string" use this; callers that need a strategy use ``get_engine_strategy``."""
    _ensure_builtins()
    with _LOCK:
        return _ALIAS_TO_NAME.get((name_or_alias or "").strip().lower())


def all_engine_aliases() -> frozenset[str]:
    """Every alias (and name) across all registered engines, lowercased."""
    _ensure_builtins()
    with _LOCK:
        return frozenset(_ALIAS_TO_NAME)


def list_engines() -> tuple[EngineStrategy, ...]:
    """Every registered engine strategy, name order."""
    _ensure_builtins()
    with _LOCK:
        return tuple(_BY_NAME[name] for name in sorted(_BY_NAME))


def _ensure_builtins() -> None:
    """Import the built-in engine registrations once, lazily, to avoid an import cycle with the
    supervisor/binaries modules that this package is imported from."""
    if _BY_NAME:
        return
    with _LOCK:
        if _BY_NAME:
            return
        # Importing the module runs its ``register_engine`` call (its only side effect).
        from importlib import import_module

        import_module("hermes_cli.local_runtime.engines.llamacpp")


def _reset_for_tests() -> None:
    """Clear the registry so a test can register fakes in isolation. Not for production use."""
    global _DEFAULT_NAME
    with _LOCK:
        _BY_NAME.clear()
        _ALIAS_TO_NAME.clear()
        _DEFAULT_NAME = None
