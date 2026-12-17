"""Keep one pre_tool_call decision paired with one registry registration.

An outer agent executor can run policy and then delegate to handle_function_call
with hooks skipped. Nested calls that run their own policy replace the binding
locally. Never hold the discovery lock across a hook, human prompt or handler.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from tools.tool_refusal import ToolRefusal

_SETTLE_SECONDS = 5.0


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


class PluginReloading(ToolRefusal):
    code = "PLUGIN_RELOADING"
    hint = "Wait for plugin discovery to finish before requesting a fresh call."


def _acquire(manager):
    """Wait briefly on workers only. A loader cannot wait on its own sweep."""
    if manager._discovery_lock.acquire(blocking=False):
        return True
    from hermes_cli.plugins_loader import in_plugin_load_worker  # health: allow PLC0415 -- loader imports hook dispatch

    if in_plugin_load_worker():
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return manager._discovery_lock.acquire(timeout=_SETTLE_SECONDS)
    return False


def begin_policy(name: str) -> None:
    """Only an executor's own policy pass can set its binding, never an observer's hook probe."""
    if _current.get() is not _OUTSIDE:
        _current.set(name)


def bind_revival(name: str, entry) -> None:
    """A parked MCP tool is registered by the approved revival path after policy."""
    bound = _current.get()
    if isinstance(bound, _Binding) and bound.name == name and bound.entry is None:
        _current.set(replace(bound, entry=entry))


def policy_callbacks(manager, name):
    """Take a consistent snapshot for the synchronous pre-call hook runner."""
    from tools.registry import registry  # health: allow PLC0415 -- avoid loading the registry at agent import

    if not _acquire(manager):
        return None
    try:
        callbacks = manager.iter_hook_callbacks("pre_tool_call")
        if name and _current.get() == name:
            _current.set(_Binding(name, manager, registry.get_entry(name), callbacks))
        return callbacks
    finally:
        manager._discovery_lock.release()


def resolve_entry(registry, name, scope):
    """Select the exact object that dispatch will call, or refuse before execution."""
    from tools.registry import tool_error  # health: allow PLC0415 -- registry calls this helper

    bound = _current.get()
    if not isinstance(bound, _Binding) or bound.name != name:
        return registry.get_entry(name, scope=scope), None
    from hermes_cli.plugins import get_plugin_manager  # health: allow PLC0415 -- plugin runtime depends on registry

    manager = get_plugin_manager()
    if not _acquire(manager):
        return None, tool_error(PluginReloading("Plugins are reloading."))
    try:
        entry = registry.get_entry(name, scope=scope)
        callbacks = manager.iter_hook_callbacks("pre_tool_call")
        same_policy = manager is bound.manager and len(callbacks) == len(bound.callbacks) and all(
            a is b for a, b in zip(callbacks, bound.callbacks)
        )
        if entry is None and bound.entry is not None:
            return None, tool_error(f"Tool '{name}' was removed.", code="TOOL_REMOVED",
                                    execution_started=False, hint="Refresh the tool list.")
        if not same_policy or entry is not bound.entry:
            return None, tool_error(f"Tool '{name}' or its policy changed.", code="TOOL_CHANGED",
                                    execution_started=False, hint="Check the description and request fresh approval.")
        return entry, None
    finally:
        manager._discovery_lock.release()
