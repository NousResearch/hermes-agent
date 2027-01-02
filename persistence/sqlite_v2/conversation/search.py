"""Stub: the sqlite-v2 ``search`` repository, ``SessionSearch``.

Every verb raises ``NotImplementedError`` until the implementation replaces this module and removes
``__stub__``; the store handle carries the attribute meanwhile, so the package's wiring is complete.
"""

from __future__ import annotations

from persistence.conversation.search import SessionSearch

from .._backend import register_repository, stub_repository

__stub__ = True

register_repository("search", stub_repository("search", SessionSearch))
