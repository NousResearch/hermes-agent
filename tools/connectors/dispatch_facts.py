"""What connector dispatch records about one tool call's result, carried to its result message.

The executor binds a collector around each dispatch and connector dispatch records into it, so a
``tool_call`` batch's entries land on the wrapper's one result message and nothing rides the
model-visible result string: the message stamps ``data_use`` and wraps the content as
``untrusted_source``, the batch's first entry the gateway marked untrusted.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
from typing import Callable, Generator, Optional

from tools.connectors.data_use import collect_data_use

_untrusted: contextvars.ContextVar[Optional[list[str]]] = contextvars.ContextVar("connector_untrusted", default=None)


@dataclass(frozen=True)
class DispatchFacts:
    data_use: frozenset[str] = frozenset()
    untrusted_source: Optional[str] = None


@contextlib.contextmanager
def collect_dispatch_facts() -> Generator[Callable[[], DispatchFacts], None, None]:
    """Yield a reader of everything recorded so far in the block."""
    untrusted: list[str] = []
    token = _untrusted.set(untrusted)
    try:
        with collect_data_use() as data_use:
            yield lambda: DispatchFacts(frozenset(data_use), next(iter(untrusted), None))
    finally:
        _untrusted.reset(token)


def record_untrusted(name: str) -> None:
    """No-op outside an agent dispatch (execute_code RPC, MCP serve): no message is built there."""
    sink = _untrusted.get()
    if sink is not None:
        sink.append(name)
