"""The server half of an MCP Apps host (stable spec 2026-01-26): the client extension Hermes
advertises, a tool's ``_meta.ui`` and its visibility, and the views of model tool calls.

A view belongs to one model tool call: the MCP handler opens it when the call's live tool declares
a UI resource and keeps the raw ``CallToolResult``; the gateway hands the Desktop an unguessable
per-view token on ``tool.complete`` and every ``mcp.app.*`` request names that token, never a
tool-call id, so a view can only reach its own call's server, session and resources.

Views live in memory, per session: a running call's view is never evicted, and only settled views
past a per-session cap make room (oldest first). After a gateway restart a row has no view and the
Desktop shows the text result alone."""

from __future__ import annotations

import contextlib
import json
import secrets
import threading
from collections import OrderedDict
from contextvars import ContextVar
from typing import Any, Optional

from approval.context import current_tool_call_id, get_current_session_key
from gateway.session_context import get_session_env
from tools.mcp.schema import mcp_prefixed_tool_name
from utils import is_truthy_value

SETTLED_VIEWS_PER_SESSION = 64
_MAX_RESULT_CHARS = 2_000_000

_lock = threading.Lock()
_views: dict[str, dict] = {}  # token -> record
_by_session: dict[str, OrderedDict[str, None]] = {}  # session key -> its tokens, oldest first
_by_call: dict[tuple[str, str], str] = {}  # (session key, tool_call_id) -> token
_view_session: ContextVar[str] = ContextVar("mcp_app_view_session", default="")
_raw_sink: ContextVar[Optional[list]] = ContextVar("mcp_app_raw_sink", default=None)


@contextlib.contextmanager
def view_session(key: str):
    """Gateway conversations keep their views when the route used for approvals changes."""
    token = _view_session.set(key)
    try:
        yield
    finally:
        _view_session.reset(token)


@contextlib.contextmanager
def capturing_raw():
    """Collect the raw ``CallToolResult`` of the MCP calls made inside the block (a view's own
    ``tools/call`` goes through the model's handler, trust gate included, and wants the raw result)."""
    sink: list = []
    token = _raw_sink.set(sink)
    try:
        yield sink
    finally:
        _raw_sink.reset(token)


def capture_raw(result: Any) -> None:
    sink = _raw_sink.get()
    if sink is not None and result is not None:
        sink[:] = [result]


def client_extensions() -> dict:
    """``ClientSession(extensions=...)``: Hermes hosts ``text/html;profile=mcp-app`` views (the SDK's
    ``mcp.server.apps`` constants, spelled out so this module stays importable without the SDK)."""
    return {"io.modelcontextprotocol/ui": {"mimeTypes": ["text/html;profile=mcp-app"]}}


def tool_ui(tool: Any) -> Optional[dict]:
    """``_meta.ui`` of a live SDK ``Tool`` or a schema-cache stand-in, the deprecated flat
    ``_meta["ui/resourceUri"]`` folded in; None when the tool declares neither."""
    meta = getattr(tool, "meta", None)
    if not isinstance(meta, dict):
        return None
    ui = dict(meta["ui"]) if isinstance(meta.get("ui"), dict) else {}
    if "resourceUri" not in ui and isinstance(meta.get("ui/resourceUri"), str):
        ui["resourceUri"] = meta["ui/resourceUri"]
    return ui or None


def resource_uri(tool: Any) -> Optional[str]:
    uri = (tool_ui(tool) or {}).get("resourceUri")
    return uri if isinstance(uri, str) and uri.startswith("ui://") else None


def visible_to(tool: Any, audience: str) -> bool:
    """Whether ``_meta.ui.visibility`` admits *audience* (``"model"`` or ``"app"``); default both."""
    visibility = (tool_ui(tool) or {}).get("visibility")
    return audience in visibility if isinstance(visibility, list) else True


def live_tool(server: Any, tool_name: str) -> Any:
    return next((t for t in getattr(server, "_tools", None) or () if t.name == tool_name), None)


def wire(model: Any) -> dict:
    """An SDK model as it travelled: the fields the server sent, under their wire names."""
    return model.model_dump(by_alias=True, mode="json", exclude_unset=True)


def open_view(server_name: str, server: Any, tool_name: str, arguments: dict) -> Optional[dict]:
    """Open a view for the MODEL tool call about to run, when its live tool declares a UI. A call
    with no bound tool-call id (an app's own ``tools/call``, a plugin's ``call_mcp``) opens none."""
    uri = resource_uri(live_tool(server, tool_name))
    if uri is None:
        return None
    call_id = current_tool_call_id()
    if not call_id or is_truthy_value(get_session_env("HERMES_CRON_SESSION", "")):
        return None
    session_key = _view_session.get() or get_current_session_key(default="")
    record = {"token": secrets.token_urlsafe(32), "session_key": session_key, "server": server_name,
              "tool": tool_name, "prefixed": mcp_prefixed_tool_name(server_name, tool_name),
              "arguments": dict(arguments or {}), "resource_uri": uri, "status": "pending", "result": None}
    with _lock:
        _views[record["token"]] = record
        _by_session.setdefault(session_key, OrderedDict())[record["token"]] = None
        _by_call[(session_key, call_id)] = record["token"]
    return record


def settle_view(record: Optional[dict], result: Any = None) -> None:
    """Keep the raw ``CallToolResult`` (None = the call failed or was cancelled), then make room:
    only settled views past the per-session cap are dropped, never a running one."""
    if record is None:
        return
    payload = wire(result) if result is not None and not isinstance(result, dict) else result
    if payload is not None and len(json.dumps(payload, ensure_ascii=False)) > _MAX_RESULT_CHARS:
        payload = None
    with _lock:
        record["result"] = payload
        record["status"] = "result" if result is not None else "cancelled"
        tokens = _by_session.get(record["session_key"]) or OrderedDict()
        settled = [t for t in tokens if (_views.get(t) or {}).get("status") != "pending"]
        for token in settled[:max(0, len(settled) - SETTLED_VIEWS_PER_SESSION)]:
            _drop(token)


def _drop(token: str) -> None:
    record = _views.pop(token, None)
    if record is None:
        return
    (_by_session.get(record["session_key"]) or {}).pop(token, None)
    for key in [k for k, v in _by_call.items() if v == token]:
        _by_call.pop(key, None)


def view_ref(session_key: str, tool_call_id: str) -> Optional[dict]:
    """Publish the view once on ``tool.complete``. The provider may reuse the ID after /undo."""
    with _lock:
        record = _views.get(_by_call.pop((session_key, tool_call_id), ""))
    return {"view_token": record["token"], "resource_uri": record["resource_uri"]} if record else None


def get_view(session_key: str, token: str) -> Optional[dict]:
    """The view *token* names, only inside the session that opened it."""
    if not isinstance(token, str) or not token:
        return None
    with _lock:
        record = _views.get(token)
    if record is None or not secrets.compare_digest(record["session_key"], session_key):
        return None
    return record


def drop_session(session_key: str) -> None:
    with _lock:
        for token in list(_by_session.pop(session_key, {}) or ()):
            _drop(token)
