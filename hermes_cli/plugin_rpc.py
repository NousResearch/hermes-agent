"""Plugin JSON-RPC methods: a plugin's frontend calling its own Python half over the gateway socket, and
the reverse, the Python half asking its own frontend (``request_client``, the ``plugin.request`` server
request answered by the desktop half's ``ctx.onRequest``).

Bound into ``PluginContext`` (``from hermes_cli.plugin_rpc import ...``), so they are ordinary
``ctx.*`` methods and ``register_rpc`` gets the abandoned-load guard of every registrar. The session
authority serves the methods (``gateway/session_plugin_rpc.py``); unload drops them with the ledger.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from hermes_cli.plugin_events import PLUGIN_EVENT_PREFIX, emit_plugin_session_event, plugin_event_name
from hermes_cli.plugins_ledger import PluginRegistration

__all__ = ["PluginClientRequestError", "emit_to_session", "plugin_rpc_handler", "register_rpc", "request_client"]

# A plugin client request waits at most this long; longer work belongs in the desktop half reporting back
# through ``register_rpc``.
_MAX_CLIENT_REQUEST_TIMEOUT_S = 600.0


class PluginClientRequestError(Exception):
    """``ctx.request_client`` got no value. ``reason`` is ``"unanswered"`` (no window holding the chat
    answered: none attached, every one declined or has the desktop half off, the one that took it moved
    to another agent, the turn was stopped, or the deadline passed) or ``"failed"`` (the desktop half's
    handler threw: the message is its error)."""

    def __init__(self, message: str, reason: str = "failed"):
        super().__init__(message)
        self.reason = reason


def register_rpc(self, name: str, handler: Callable[..., Any]) -> PluginRegistration:
    """Serve ``handler(params, *, session_id, **kwargs)`` as ``plugin.<plugin_id>.<name>``: the namespace
    is FORCED (``name`` is the bare dotted name). The return value, JSON-encodable, is the result."""
    if not callable(handler):
        raise TypeError(f"Plugin '{self.plugin_id}' register_rpc() handler must be callable")
    method = plugin_event_name(self.plugin_id, name, kind="RPC method")
    return self._register_entry("rpc_method", method, self._manager._plugin_rpc_methods, handler,
                                "Plugin %s registered RPC method: %s", method)


def emit_to_session(self, session_id: str, event: str, payload: Optional[dict[str, Any]] = None) -> bool:
    """Push ``plugin.<plugin_id>.<event>`` to the viewers of ``session_id`` only.

    Looked up in the plugin's own profile (its manager's home), never the ambient scope: a thread the
    plugin started carries none, and on a multiplexed gateway that would read as the launch profile."""
    from hermes_cli.plugins_loader import _plugin_home_scope
    with _plugin_home_scope(self._manager.owner_home):
        return emit_plugin_session_event(self.plugin_id, session_id, event, payload)


def request_client(self, session_id: str, name: str, payload: Any = None, *, timeout: float = 60.0) -> Any:
    """Ask this plugin's own desktop half (its ``ctx.onRequest(name, handler)``) in the windows viewing
    ``session_id`` and wait for the answer: the JSON value the handler returned. Blocks the calling thread
    (a tool handler's) until a window answers, the turn is stopped, or ``timeout`` seconds pass; raises
    :class:`PluginClientRequestError` instead of returning a fallback. Looked up like ``emit_to_session``."""
    if not isinstance(session_id, str) or not session_id:
        raise ValueError(f"Plugin '{self.plugin_id}' request_client() needs a session_id")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= _MAX_CLIENT_REQUEST_TIMEOUT_S:
        raise ValueError(f"Plugin '{self.plugin_id}' request_client() timeout must be in (0, "
                         f"{_MAX_CLIENT_REQUEST_TIMEOUT_S:g}] seconds")
    plugin_event_name(self.plugin_id, name, kind="client request")  # validates the bare dotted name
    # Encoded here: a frame a viewer's socket cannot encode would end that connection.
    body = json.loads(json.dumps(payload, allow_nan=False))
    from gateway.session_plugin_rpc import ask_session_client
    from hermes_cli.plugins_loader import _plugin_home_scope
    with _plugin_home_scope(self._manager.owner_home):
        result = ask_session_client(session_id, {"plugin": self.plugin_id, "name": name, "payload": body},
                                    timeout=float(timeout))
    if result is None:
        raise PluginClientRequestError(
            f"No Hermes window viewing this chat answered '{name}' (none attached or showing it, the "
            "plugin's desktop half is off, it moved to another agent, the turn was stopped, or it timed out).",
            reason="unanswered")
    if result.get("ok") is not True:
        raise PluginClientRequestError(str(result.get("error") or f"'{name}' failed in the desktop half"))
    return result.get("value")


def plugin_rpc_handler(method: Any) -> Optional[Callable[..., Any]]:
    """The loaded plugin handler serving wire ``method`` for the active profile, else None."""
    if not isinstance(method, str) or not method.startswith(PLUGIN_EVENT_PREFIX):
        return None
    from hermes_cli.plugins import _ensure_plugins_discovered
    return _ensure_plugins_discovered()._plugin_rpc_methods.get(method)
