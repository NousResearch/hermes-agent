"""Stub: the sqlite-v2 ``maintenance`` repository, ``SessionMaintenance``.

Every verb raises ``NotImplementedError`` until the implementation replaces this module and removes
``__stub__``; the store handle carries the attribute meanwhile, so the package's wiring is complete.
"""

from __future__ import annotations

from persistence.housekeeping.maintenance import SessionMaintenance

from .._backend import register_repository, stub_repository

__stub__ = True

register_repository("maintenance", stub_repository("maintenance", SessionMaintenance))
