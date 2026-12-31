"""Storage providers that installed packages add, found by the one name a host configures.

A package declares an entry point in the group ``hermes_agent.persistence``. Its name is the provider's name and its object is the backend factory: ``factory(stores, *, read_only, read_patience_s) -> PersistenceBackend``.

- ``stores`` maps each home key to its store file. It is empty for scopes without a home folder, which the backend tells apart by ``ProfileScope.store_key``.
- The writable backend is built once per process and serves every such scope. Each reader gets a ``read_only`` backend of its own, closed with the reader, so backends that hold a connection pool share it between them. ``read_patience_s`` is how long that reader waits on a held store, None for the backend's own wait.
- Assembling touches no store. A backend verifies its caller against the scope again inside each transaction: the check around a handle comes before it.
- Every member ``PersistenceBackend`` and ``PersistenceStore`` declare is required, ``ready()`` and ``health`` included; ``tests/contracts`` holds their cases.

The name is the host's choice, read once from its pinned launch home when it installs its scope resolver (``persistence_assembly.set_scope_resolver``). Only that name is imported, at the first use of a store, and nothing is imported to list names. A name nobody provides, two packages provide, or that does not load is a ``ValueError``: no other provider stands in.
"""

from __future__ import annotations

import functools
import importlib.metadata
from typing import Callable

from .backend import PersistenceBackend

__all__ = ["ENTRY_POINT_GROUP", "BackendFactory", "installed_factory"]

ENTRY_POINT_GROUP = "hermes_agent.persistence"

BackendFactory = Callable[..., PersistenceBackend]


@functools.cache  # a refusal raises, so only a loaded factory is remembered
def installed_factory(name: str) -> BackendFactory:
    """The backend factory the one installed package providing ``name`` declares; ``ValueError`` when there is no such factory."""
    installed = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    found = [entry for entry in installed if entry.name == name]
    if not found:
        known = ", ".join(sorted({entry.name for entry in installed})) or "none"
        raise ValueError(f"unknown persistence provider {name!r} (installed: {known})")
    if len(found) > 1:
        raise ValueError(f"persistence provider {name!r} is provided by more than one installed package: "
                         f"{', '.join(sorted(entry.value for entry in found))}")
    try:
        factory = found[0].load()
    except Exception as exc:  # health: allow BLE001 -- whatever a package raises on import refuses the provider
        raise ValueError(f"persistence provider {name!r} failed to load: {type(exc).__name__}: {exc}") from exc
    if not callable(factory):
        raise ValueError(f"persistence provider {name!r} is not a backend factory: {found[0].value}")
    return factory
