"""One look at the tool store for one computation.

Composing a command's PATH asks for the store root, its facts, the lockfile and the platform about ten
times, and each answer is read from disk. Inside :func:`one_store_lookup` they are read at most once.
Nothing outlives the block, so a tool installed or a store moved between two commands counts at the next one.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

T = TypeVar("T")

_SHARED: contextvars.ContextVar[dict | None] = contextvars.ContextVar("pm_store_lookup", default=None)


@contextmanager
def one_store_lookup() -> Iterator[None]:
    """Share what :func:`shared` reads until the outermost block ends. For one short computation,
    never across commands."""
    token = _SHARED.set({}) if _SHARED.get() is None else None
    try:
        yield
    finally:
        if token is not None:
            _SHARED.reset(token)


def shared(key: str, read: Callable[[], T]) -> T:
    """``read()``, or what it returned earlier in this :func:`one_store_lookup` block."""
    answers = _SHARED.get()
    if answers is None:
        return read()
    if key not in answers:
        answers[key] = read()
    return answers[key]
