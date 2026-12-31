"""Marks a ``batch_runner.py`` prompt for the approval gate, which then follows ``approvals.batch_mode``.

A context variable, not an environment one: a program the agent starts must not read as a batch run itself.
Stdlib only, so :mod:`approval.context` can read it.
"""

import contextlib
import contextvars
from collections.abc import Iterator

_active: contextvars.ContextVar[bool] = contextvars.ContextVar("approval_batch_run", default=False)


@contextlib.contextmanager
def batch_run() -> Iterator[None]:
    """What runs inside is a batch prompt: its text comes from a dataset and nobody watches it."""
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)


def in_batch_run() -> bool:
    return _active.get()
