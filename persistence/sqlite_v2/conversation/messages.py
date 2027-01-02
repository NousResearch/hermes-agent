"""Stub: the sqlite-v2 ``messages`` repository, ``MessageRepository``.

Every verb raises ``NotImplementedError`` until the implementation replaces this module and removes
``__stub__``; the store handle carries the attribute meanwhile, so the package's wiring is complete.
"""

from __future__ import annotations

from persistence.conversation.messages import MessageRepository

from .._backend import register_repository, stub_repository

__stub__ = True

register_repository("messages", stub_repository("messages", MessageRepository))
