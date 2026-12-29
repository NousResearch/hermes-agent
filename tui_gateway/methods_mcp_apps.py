"""MCP Apps host RPCs (stable spec 2026-01-26): the ``mcp.app.*`` requests of one model tool call's
view (contracts: ``contracts/mcp_apps.py``; the view registry: ``tools/mcp/app_host.py``).

Authority: the caller's transport must own the live session, and the request must carry the
view's unguessable token, issued to that session only. The server is always the one the model's
call ran on; a view's ``tools/call`` runs through the model's own MCP handler, so an untrusted
server's write tool asks the user exactly like a model call would."""

import json
from typing import TYPE_CHECKING

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:
    # Installed by bind_module against the owning server namespace, not imported at runtime.
    import logging
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from typing import Any

    logger: logging.Logger
    _ok: Callable[..., dict]
    _err: Callable[..., dict]
    _current_session_steer_authority: Callable[[str], tuple[Any, dict | None]]
    _session_profile_runtime_scope: Callable[..., AbstractContextManager[Any]]

_registry = HandlerRegistry()
method = _registry.method


class _Refusal(Exception):
    """An ``mcp.app.*`` request answered with a JSON-RPC error: ``(code, message)``."""


def _app_rpc(rid, params, model, body):
    """Validate, resolve the caller's session and view, and run ``body(session, view, request)``
    under that session's profile and approval scope. Logs never carry arguments or content."""
    from pydantic import ValidationError

    try:
        request = model.model_validate(params)
    except ValidationError:
        return _err(rid, 4000, "invalid params")
    try:
        _, session = _current_session_steer_authority(request.session_id)
        if session is None or session.get("_finalized"):
            raise _Refusal(4001, "session not found or not owned by this transport")
        from tools.mcp import app_host

        view = app_host.get_view(session.get("session_key") or "", request.view_token)
        if view is None:
            raise _Refusal(4064, "unknown MCP App view")
        from approval.context import reset_current_session_key, set_current_session_key

        token = set_current_session_key(session["session_key"])
        try:
            with _session_profile_runtime_scope(session):
                return _ok(rid, body(session, view, request))
        finally:
            reset_current_session_key(token)
    except _Refusal as refusal:
        return _err(rid, *refusal.args)
    except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
        logger.warning("mcp.app request failed (%s)", type(exc).__name__)
        return _err(rid, 5034, "MCP App request failed")


def _server(view):
    from tools.mcp.manager import _get_connected_server_for_call

    server = _get_connected_server_for_call(view["server"])
    if server is None:
        raise _Refusal(5033, f"MCP server '{view['server']}' is not connected")
    return server


def _decode(text):
    """A handler's JSON string; a ``tool_error`` envelope becomes the refusal."""
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        raise _Refusal(5034, "MCP request failed") from None
    if (isinstance(payload, dict) and isinstance(payload.get("error"), str)
            and not isinstance(payload.get("contents"), list)):
        raise _Refusal(5034, payload["error"])
    return payload


def _read(view, server, uri):
    from tools.mcp import app_host
    from tools.mcp.handlers import _make_utility_handler

    if not uri.startswith("ui://"):
        raise _Refusal(4030, "an MCP App view may only read ui:// resources")
    handler = _make_utility_handler("resources/read", "read_resource",
                                    lambda session, args, _sn: session.read_resource(args["uri"]),
                                    lambda result, _sn: app_host.wire(result), required="uri")
    return _decode(handler(view["server"], server.tool_timeout)({"uri": uri}))


def _html(view, server):
    """The view document, or None when it cannot be read (the Desktop shows the text result)."""
    try:
        contents = _read(view, server, view["resource_uri"]).get("contents") or []
    except _Refusal:
        return None
    for item in contents:
        if isinstance(item, dict) and isinstance(item.get("text"), str) and str(item.get("mimeType", "")).startswith("text/html"):
            return item["text"]
    return None


def _view_payload(view):
    """``mcp.app.view``'s result (both hosts: this legacy table and ``gateway/session_mcp_apps.py``)."""
    from tools.mcp import app_host

    server = _server(view)
    tool = app_host.live_tool(server, view["tool"])
    return {"status": view["status"], "resource_uri": view["resource_uri"],
            "html": _html(view, server) if view["status"] != "cancelled" else None,
            "tool": app_host.wire(tool) if tool is not None else {"name": view["tool"]},
            "arguments": view["arguments"], "result": view["result"]}


@method("mcp.app.view")
def _(rid, params):
    from tui_gateway.contracts.mcp_apps import McpAppViewParams

    return _app_rpc(rid, params, McpAppViewParams, lambda session, view, request: _view_payload(view))


@method("mcp.app.read_resource")
def _(rid, params):
    from tui_gateway.contracts.mcp_apps import McpAppReadResourceParams

    return _app_rpc(rid, params, McpAppReadResourceParams,
                    lambda session, view, request: _read(view, _server(view), request.uri))


def _call_app_tool(view, name, arguments):
    """A view's ``tools/call``: only app-visible, operator-allowed tools of the view's own server,
    through the model's MCP handler (trust gate, spend limit, breaker, recovery)."""
    from tools.mcp import app_host
    from tools.mcp.handlers import _make_tool_filter, _make_tool_handler

    server = _server(view)
    tool = app_host.live_tool(server, name)
    if tool is None or not app_host.visible_to(tool, "app") \
            or not _make_tool_filter(view["server"], getattr(server, "_config", None) or {})(tool.name):
        raise _Refusal(4030, f"MCP tool '{name}' is not callable by an MCP App view")
    handler = _make_tool_handler(view["server"], tool.name, server.tool_timeout)
    with app_host.capturing_raw() as raw:
        text = handler(dict(arguments or {}))
    if raw:
        return app_host.wire(raw[0])
    return _decode(text)  # refused (approval denied) or failed before a result: a JSON-RPC error


@method("mcp.app.call_tool")
def _(rid, params):
    from tui_gateway.contracts.mcp_apps import McpAppCallToolParams

    return _app_rpc(rid, params, McpAppCallToolParams,
                    lambda session, view, request: _call_app_tool(view, request.name, request.arguments))


def register(server):
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | _registry.names()
