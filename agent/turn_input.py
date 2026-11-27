"""Execution-local, content-free projection of the input row a turn actually persists."""
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable
from uuid import uuid4

_sink: ContextVar[Callable[[dict], None] | None] = ContextVar('turn_input_sink', default=None)


@contextmanager
def turn_input_sink(sink):
    """Bind only this execution's transport, never a cached agent or a later turn."""
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def publish_turn_input(row):
    """Publish structured provenance after the common turn-start persistence pass.

    This is a row-kind projection, not a durability receipt. No authored text or
    producer metadata crosses this seam beyond the recorded-note discriminator.
    """
    sink = _sink.get()
    if sink is not None:
        # Forked memory reviews inherit ContextVars but are not this input's execution.
        from agent.turn_facade import detached_fork_origin
        if detached_fork_origin():
            return
        sink({'input_id': uuid4().hex, 'input_row_id': row.get('_row_id'), 'input_row': {
            'role': row['role'], 'display_kind': row.get('display_kind'),
            'completion_admission': bool((row.get('display_metadata') or {}).get('completion_admission')),
        }})
