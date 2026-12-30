"""The sqlite-v2 persistence provider (``persistence.provider: sqlite-v2``).

Three files per profile (``state.db``, ``projections.db``, ``payloads.db``), statement-for-statement ports of the
validated access paths, nothing derived maintained on a turn's path. Importing the package imports every module in it
(except ``migrate``, which alone may load the legacy provider), so each repository module registers its family on
``_backend`` without anything else naming it. A module still carrying ``__stub__ = True`` is not implemented yet;
``stub_modules`` names them.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from typing import Iterable

from ._backend import CAPABILITY_ATTRIBUTES, PROVIDER, SQLiteV2Backend, SQLiteV2Store, register_repository, translated

__all__ = [
    "CAPABILITY_ATTRIBUTES", "PROVIDER", "SQLiteV2Backend", "SQLiteV2Store", "provider_modules", "register_repository",
    "stub_modules", "translated",
]

_SKIPPED = frozenset({f"{__name__}.migrate"})


def _walk(path: Iterable[str], prefix: str) -> list[str]:
    names: list[str] = []
    for info in pkgutil.iter_modules(path, prefix):
        if info.name in _SKIPPED:
            continue
        module = importlib.import_module(info.name)
        names.append(info.name)
        if info.ispkg:
            names.extend(_walk(module.__path__, info.name + "."))
    return names


_MODULES: tuple[str, ...] = tuple(_walk(__path__, __name__ + "."))


def provider_modules() -> tuple[str, ...]:
    """Every module the package import loaded (``migrate`` excluded), in import order."""
    return _MODULES


def stub_modules() -> tuple[str, ...]:
    """The loaded modules that still carry ``__stub__ = True`` (``migrate`` excluded)."""
    return tuple(name for name in _MODULES if getattr(sys.modules.get(name), "__stub__", False))
