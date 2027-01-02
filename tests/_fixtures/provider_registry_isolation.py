"""Run provider discovery from scratch for one test without wiping the worker's registry.

A test that clears ``providers._REGISTRY`` in place and rediscovers leaves the pooled worker with
only what that rediscovery found: profiles registered by other test modules at import time vanish
from the registry while ``CANONICAL_PROVIDERS`` still lists them, so a later Desktop/CLI parity
check in the same worker sees a provider the Providers tabs cannot render. Fresh tables swapped in
for the duration of the ``with`` block scope the rediscovery to the test; the originals (and the
plugin modules that registered into them) come back on exit.
"""
from __future__ import annotations

import sys
from types import ModuleType
from collections.abc import Iterator
from contextlib import contextmanager

_PLUGIN_MODULE_PREFIXES = ("plugins.model_providers", "_hermes_user_provider")
_TABLES = ("_REGISTRY", "_ALIASES", "_SOURCES", "_BUNDLED", "_BUNDLED_FOLDERS")


def _plugin_modules() -> dict[str, ModuleType]:
    return {name: mod for name, mod in sys.modules.items() if name.startswith(_PLUGIN_MODULE_PREFIXES)}


def forget_discovery() -> None:
    """Empty the (already isolated) registry and evict plugin modules so the next lookup rediscovers."""
    import providers

    for attr in _TABLES:
        getattr(providers, attr).clear()
    providers._PROVIDER_LIST_CACHE = None
    providers._discovered = False
    for name in _plugin_modules():
        del sys.modules[name]


@contextmanager
def isolated_provider_registry() -> Iterator[None]:
    """Swap empty, undiscovered provider tables in; put the worker's real ones back on exit."""
    import providers

    saved = {attr: getattr(providers, attr) for attr in (*_TABLES, "_PROVIDER_LIST_CACHE", "_discovered")}
    saved_modules = _plugin_modules()
    for attr in _TABLES:
        setattr(providers, attr, {})
    forget_discovery()
    try:
        yield
    finally:
        for name in _plugin_modules():
            del sys.modules[name]
        sys.modules.update(saved_modules)
        for attr, value in saved.items():
            setattr(providers, attr, value)
        providers._REGISTRY_GENERATION += 1
