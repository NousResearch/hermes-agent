"""Keep one pre_tool_call decision paired with one registry registration.

An outer agent executor can run policy and then delegate to handle_function_call
with hooks skipped. Nested calls that run their own policy replace the binding
locally. Nothing here takes a plugin lock or waits: hook delivery reads its
tables without one, and a registration or callback that is not the one recorded
before the hooks ran refuses the call.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class _Binding:
    name: str
    manager: Any
    entry: Any
    callbacks: tuple


_OUTSIDE = object()
_current = ContextVar("tool_binding", default=_OUTSIDE)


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


def bind_policy(manager, name) -> None:
    """Record what the policy pass that starts now decides on. Called before delivery reads the
    callbacks, so a change that lands in between also differs when the call is dispatched."""
    from tools.registry import registry  # health: allow PLC0415 -- avoid loading the registry at agent import

    if name and _current.get() == name:
        _current.set(_Binding(name, manager, registry.get_entry(name), manager.iter_hook_callbacks("pre_tool_call")))


def bind_revival(name: str, entry) -> None:
    """A parked MCP tool is registered after policy, by the revival path of this call or of a parallel
    call that was checked while the tool was parked too."""
    bound = _current.get()
    if isinstance(bound, _Binding) and bound.name == name and bound.entry is None:
        _current.set(replace(bound, entry=entry))


def resolve_entry(registry, name, scope):
    """Select the exact object that dispatch will call, or refuse before execution."""
    from tools.registry import tool_error  # health: allow PLC0415 -- registry calls this helper

    entry = registry.get_entry(name, scope=scope)
    bound = _current.get()
    if not isinstance(bound, _Binding) or bound.name != name:
        return entry, None
    from hermes_cli.plugins import get_plugin_manager  # health: allow PLC0415 -- plugin runtime depends on registry

    manager = get_plugin_manager()
    callbacks = manager.iter_hook_callbacks("pre_tool_call")
    same_policy = manager is bound.manager and len(callbacks) == len(bound.callbacks) and all(
        a is b for a, b in zip(callbacks, bound.callbacks)
    )
    if entry is None and bound.entry is not None:
        return None, tool_error(f"Tool '{name}' was removed after this call was checked. It did not run. "
                                "Refresh the tool list.", executed=False)
    if not same_policy or entry is not bound.entry:
        return None, tool_error(f"Tool '{name}' or the plugin hooks that check it changed after this call was "
                                "checked. It did not run. Check its description and call it again for a "
                                "fresh check.", executed=False)
    return entry, None
