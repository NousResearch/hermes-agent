"""Keep a person's answer about a tool call paired with the registration it was given for.

An outer agent executor can run policy and then delegate to handle_function_call
with hooks skipped. Nested calls that run their own policy replace the binding
locally. Nothing here takes a plugin lock or waits: hook delivery reads its
tables without one.

Only a call a person was asked about (a plugin hook's ``approve`` that the gate
put to them) is held to the registration recorded before the hooks ran. A call
nobody was asked about has no answer that could go stale and is looked up as it
always was: Hermes re-registers unchanged tools on its own (a plugin rescan on a
provider lookup that misses, a memory provider load, MCP reconnects), and an
unattended or parallel call must not be refused for that. The hook list is not
compared for the same reason: a rescan gives every callback a new object.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Callable


@dataclass(frozen=True)
class _Binding:
    name: str
    entry: Any
    asked: bool = False
    is_awaited: Callable[[Any], bool] | None = None  # set for a tool that waits for its MCP server


_OUTSIDE = object()
_current = ContextVar("tool_binding", default=_OUTSIDE)
_prompted = ContextVar("tool_binding_prompted", default=False)


@contextmanager
def tool_call_scope():
    """Inherit an outer executor's policy, restoring it after a nested call."""
    parent = _current.get()
    token = _current.set(None if parent is _OUTSIDE else parent)
    try:
        yield
    finally:
        _current.reset(token)


def begin_policy(name: str) -> None:
    """Only an executor's own policy pass can set its binding, never an observer's hook probe."""
    if _current.get() is not _OUTSIDE:
        _current.set(name)


def bind_policy(name) -> None:
    """Record the registration the policy pass that starts now decides on. Called before the hooks
    run, so a registration that lands while they run also differs when the call is dispatched."""
    from tools.registry import registry  # health: allow PLC0415 -- avoid loading the registry at agent import

    if name and _current.get() == name:
        entry = registry.get_entry(name)
        is_awaited = None
        if entry is None and name.startswith("mcp__"):
            from tools.mcp.manager import awaits_revival  # health: allow PLC0415 -- keep MCP runtime lazy

            is_awaited = awaits_revival(name)
        _current.set(_Binding(name, entry, is_awaited=is_awaited))


def expect_prompt():
    """A plugin's approval request starts; ``prompt_seen`` ends it with what this returns."""
    return _prompted.set(False)


def prompt_seen(token) -> bool:
    """Whether the request was put to a person. A request made while another one's prompt is open (a hook
    of that prompt calling a tool) leaves the outer one's answer as it was."""
    seen = _prompted.get()
    _prompted.reset(token)
    return seen


def note_prompt(answerer=None) -> None:
    """The approval gate puts its question to a person now (approval/gate.py): a gateway card, or a CLI prompt
    unless an automated answerer (a subagent's auto-approve callback) takes it. A saved grant, a setting that
    turns approvals off and an unattended mode return before this."""
    if not getattr(answerer, "_is_auto_approve", False):
        _prompted.set(True)


def note_asked() -> None:
    """A person approved the call being checked just now: hold it to the registration they were asked about."""
    bound = _current.get()
    if isinstance(bound, _Binding):
        _current.set(replace(bound, asked=True))


def bind_revival(name: str, entry) -> None:
    """A parked MCP tool is registered after policy, by the revival path of this call or of a parallel
    call that was checked while the tool was parked too. A tool that was missing for another reason (its server
    stopped offering it), or that came back with another definition, is not adopted: nobody was asked about that
    one. *entry* is read before the server's tool list, which a refresh changes first."""
    bound = _current.get()
    if (isinstance(bound, _Binding) and bound.name == name and bound.entry is None
            and bound.is_awaited and bound.is_awaited(entry)):
        _current.set(replace(bound, entry=entry))


def resolve_entry(registry, name, scope):
    """Select the exact object that dispatch will call, or refuse before execution."""
    from tools.registry import tool_error  # health: allow PLC0415 -- registry calls this helper

    entry = registry.get_entry(name, scope=scope)
    bound = _current.get()
    if not isinstance(bound, _Binding) or bound.name != name or not bound.asked:
        return entry, None
    if entry is None and bound.entry is not None:
        return None, tool_error(f"Tool '{name}' was removed after this call was checked. It did not run. "
                                "Refresh the tool list.", executed=False)
    if entry is not bound.entry:
        return None, tool_error(f"Tool '{name}' changed after this call was checked. It did not run. Check its "
                                "description and call it again for a fresh check.", executed=False)
    return entry, None
