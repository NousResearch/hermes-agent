"""Stub: the sqlite-v2 ``lineage`` repository, ``LineageRepository``.

Every verb raises ``NotImplementedError`` until the implementation replaces this module and removes
``__stub__``; the store handle carries the attribute meanwhile, so the package's wiring is complete.
"""

from __future__ import annotations

from persistence.conversation.lineage import LineageRepository

from .._backend import register_repository, stub_repository

__stub__ = True

register_repository("lineage", stub_repository("lineage", LineageRepository))
