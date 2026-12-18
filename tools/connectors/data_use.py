"""Data-use requirements of connector results, collected while one tool call dispatches and for the session.

The executor binds a sink around each dispatch and connector dispatch adds to it, so a batch's entries
union into the wrapper's sink and the requirement never rides the model-visible result string.

The session floor holds what the whole conversation requires: auxiliary prompts are built from the
conversation (a summary, a vision request) yet carry no ``data_use`` of their own.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Generator, Iterable, Optional

_sink: contextvars.ContextVar[Optional[set[str]]] = contextvars.ContextVar("connector_data_use", default=None)
_session: contextvars.ContextVar[Optional[set[str]]] = contextvars.ContextVar("session_data_use", default=None)
_untrusted: contextvars.ContextVar[Optional[list[str]]] = contextvars.ContextVar("connector_untrusted", default=None)


@contextlib.contextmanager
def collect_data_use() -> Generator[set[str], None, None]:
    sink: set[str] = set()
    token = _sink.set(sink)
    try:
        yield sink
    finally:
        _sink.reset(token)


@contextlib.contextmanager
def collect_untrusted_sources() -> Generator[list[str], None, None]:
    """Connector tools whose result the gateway tagged ``untrusted``, in dispatch order, for one tool call."""
    sink: list[str] = []
    token = _untrusted.set(sink)
    try:
        yield sink
    finally:
        _untrusted.reset(token)


def record_untrusted_source(name: str) -> None:
    """No-op outside an agent dispatch, like ``record_data_use``."""
    sink = _untrusted.get()
    if sink is not None:
        sink.append(name)


@contextlib.contextmanager
def bind_session_data_use(requires: Iterable[str]) -> Generator[set[str], None, None]:
    """Bind the session floor seeded with *requires*; inside an already bound floor, extend that one.

    Extending rather than shadowing keeps one floor per conversation: a compaction or delegated child
    running inside a turn adds to the turn's floor, and what it records stays visible to the turn."""
    current = _session.get()
    if current is not None:
        current.update(requires)
        yield current
        return
    floor = set(requires)
    token = _session.set(floor)
    try:
        yield floor
    finally:
        _session.reset(token)


def session_data_use() -> frozenset[str]:
    """The bound session floor; empty outside a turn or compaction."""
    return frozenset(_session.get() or ())


def record_data_use(requires: Iterable[str]) -> None:
    """No-op outside an agent dispatch (execute_code RPC, MCP serve): no message is built there."""
    requires = tuple(requires)
    for sink in (_sink.get(), _session.get()):
        if sink is not None:
            sink.update(requires)
