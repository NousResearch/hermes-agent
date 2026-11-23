"""What the tool executors hand to ``tools.calls`` for one outer call: its single terminal event and its clarify callback.

A module of its own, not part of ``tools.calls``: a CLI or TUI that loaded ``tools.calls`` before ``hermes update``
replaced the files (a plugin that imports ``model_tools`` loads it) takes ``agent.tool_executor`` from the new files on
its first tool call. A name or an argument added to ``tools.calls`` is missing there, which fails every tool call until
a restart; a module that release never had is read fresh from disk.
"""

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Optional

from agent.interrupt_compat import _accepts_keyword


class PostToolCallOnce:
    """One outer call's first terminal event wins, without reordering its hooks.

    Shared by the worker and its executor; never a global call-id ledger. An
    event already delivered before outer middleware stalls cannot be retracted.
    """

    def __init__(self, tool_call_id):
        self.tool_call_id = tool_call_id or ""
        self._lock = threading.Lock()
        self._emitted = False

    def claim(self, tool_call_id):
        if (tool_call_id or "") != self.tool_call_id:
            return True  # Nested dispatch with its own identity is independent.
        with self._lock:
            if self._emitted:
                return False
            self._emitted = True
            return True


_post_tool_call_once: ContextVar[Optional[PostToolCallOnce]] = ContextVar("post_tool_call_once", default=None)


@contextmanager
def bind_post_tool_call_once(owner):
    token = _post_tool_call_once.set(owner)
    try:
        yield
    finally:
        _post_tool_call_once.reset(token)


def clarify_kwargs(handle: Callable, agent: Any) -> dict[str, Any]:
    """The agent's clarify callback as an argument of *handle* (``handle_function_call``); nothing for the one of an
    older release, which does not take it: there a nested clarify fails closed, as it did before the update."""
    if not _accepts_keyword(handle, "clarify_callback"):
        return {}
    return {"clarify_callback": getattr(agent, "clarify_callback", None)}
