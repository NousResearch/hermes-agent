"""The scope an executor binds around one tool call, so abandoning the call withdraws the prompts it asked.

A module of its own, not part of ``clarify_gateway``: a gateway that booted before ``hermes update`` replaced the
files keeps its old ``clarify_gateway`` in memory, then loads ``tools.mcp.elicitation`` and the clarify delivery from
the new files on its first tool call or card. A name added to ``clarify_gateway`` is missing there, which fails every
tool call until a restart; a module that release never had is read fresh from disk.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional


class ClarifyWaitAbandoned(BaseException):
    """Unwind a nested tool without converting executor abandonment into a user answer."""


class ClarifyWaitScope:
    """Executor-owned lifetime of nested gateway prompts, not a session interrupt.

    Cancellation and registration share the queue lock: even a callback entering
    after its outer tool timed out cannot leave a new actionable prompt behind.
    """

    def __init__(self):
        self.cancelled = False

    def cancel(self):
        from approval import clarify_gateway as queue
        with queue._lock:
            self.cancelled = True
            for entry in list(queue._entries.values()):
                if _owner(entry) is self:
                    queue._remove_entry(entry)
                    entry.event.set()


_wait_scope: ContextVar[Optional[ClarifyWaitScope]] = ContextVar("clarify_wait_scope", default=None)


@contextmanager
def bind_wait_scope(scope):
    token = _wait_scope.set(scope)
    try:
        yield
    finally:
        _wait_scope.reset(token)


def check_wait_scope():
    scope = _wait_scope.get()
    if scope is not None and scope.cancelled:
        raise ClarifyWaitAbandoned()


def _owner(entry) -> Optional[ClarifyWaitScope]:
    return getattr(entry, "owner", None)  # a prompt of an older clarify_gateway has no owner


def owner_abandoned(entry) -> bool:
    """True once the tool call that registered this prompt was abandoned by its executor."""
    owner = _owner(entry)
    return owner is not None and owner.cancelled
