"""What connector dispatch records about one tool call's result, carried to its result message.

The executor binds a collector around each dispatch and connector dispatch records into it, so a
``tool_call`` batch's entries land on the wrapper's one result message and nothing rides the
model-visible result string: the message stamps ``data_use`` and wraps the content as
``untrusted_source``, the batch's first entry the gateway marked untrusted. A call that may have run
without an answer saying how it ended (rendered ``OUTCOME_UNKNOWN``) gives the message the canonical
``effect_disposition`` ``"unknown"`` that resume, safe continuation and replay already read for every tool.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
from typing import Callable, Generator, Optional

from tools.connectors.data_use import collect_data_use

_untrusted: contextvars.ContextVar[Optional[list[str]]] = contextvars.ContextVar("connector_untrusted", default=None)
_effect_unknown: contextvars.ContextVar[Optional[list[str]]] = contextvars.ContextVar(
    "connector_effect_unknown", default=None)


@dataclass(frozen=True)
class DispatchFacts:
    data_use: frozenset[str] = frozenset()
    untrusted_source: Optional[str] = None
    effect_disposition: Optional[str] = None


@contextlib.contextmanager
def collect_dispatch_facts() -> Generator[Callable[[], DispatchFacts], None, None]:
    """Yield a reader of everything recorded so far in the block."""
    untrusted: list[str] = []
    unknown: list[str] = []
    token, unknown_token = _untrusted.set(untrusted), _effect_unknown.set(unknown)
    try:
        with collect_data_use() as data_use:
            yield lambda: DispatchFacts(frozenset(data_use), next(iter(untrusted), None),
                                        "unknown" if unknown else None)
    finally:
        _effect_unknown.reset(unknown_token)
        _untrusted.reset(token)


def record_untrusted(name: str) -> None:
    """Also called by the file tools for a page ``web_extract`` saved. No-op outside an agent dispatch (execute_code
    RPC, MCP serve): no message is built there."""
    sink = _untrusted.get()
    if sink is not None:
        sink.append(name)


def record_effect_unknown(name: str) -> None:
    """The call may have run in the app with no answer saying how it ended. No-op outside an agent dispatch."""
    sink = _effect_unknown.get()
    if sink is not None:
        sink.append(name)
