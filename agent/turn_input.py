"""Execution-local, content-free projection of the input row a turn actually persists."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4


@dataclass(frozen=True)
class _OwnedSink:
    owner: object
    send: Callable[[dict], None]


_sink: ContextVar[_OwnedSink | None] = ContextVar('turn_input_sink', default=None)


@contextmanager
def turn_input_sink(sink, *, owner):
    """Bind a transport to its agent for this execution's dynamic extent.

    Context copies retain the binding, but descendant agents cannot publish to it.
    """
    token = _sink.set(_OwnedSink(owner, sink))
    try:
        yield
    finally:
        _sink.reset(token)


def publish_turn_input(row, *, owner):
    """Publish structured provenance after the common turn-start persistence pass.

    This is a row-kind projection, not a durability receipt. No authored text or
    producer metadata crosses this seam beyond the recorded-note discriminator.
    """
    sink = _sink.get()
    if sink is not None and sink.owner is owner:
        # Forked memory reviews inherit ContextVars but are not this input's execution.
        from agent.turn_facade import detached_fork_origin
        if detached_fork_origin():
            return
        sink.send({'input_id': uuid4().hex, 'input_row_id': row.get('_row_id'), 'input_row': {
            'role': row['role'], 'display_kind': row.get('display_kind'),
            'completion_admission': bool((row.get('display_metadata') or {}).get('completion_admission')),
        }})
