"""``hermes sessions migrate-store``: move a profile's legacy store to the sqlite-v2 provider, and back.

The engine (``_engine``) runs the phases P0 to P8 under the profile's maintenance reservation, with a durable marker
per phase so a rerun of the same command resumes; the switch (``_switch``) keeps a complete store at ``<home>/state.db``
at every instant and writes the config last. The command passes in the config writer, the only place that writes
``persistence.provider``, and the reservation. The package import never loads this package; it alone may import
legacy ``persistence.sqlite``.

The entry points load on first use, so importing a submodule (``_runner``, ``_forward``) stays cheap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .errors import MigrationFailed, MigrationRefused

if TYPE_CHECKING:
    from ._engine import migrate, rollback_restore, rollback_reverse, status

__all__ = ["MigrationFailed", "MigrationRefused", "migrate", "rollback_restore", "rollback_reverse", "status"]

_ENGINE = frozenset({"migrate", "rollback_restore", "rollback_reverse", "status"})


def __getattr__(name: str) -> Any:
    if name in _ENGINE:
        from . import _engine

        return getattr(_engine, name)
    raise AttributeError(name)
