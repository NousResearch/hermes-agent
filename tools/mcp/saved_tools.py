"""The tool list each server had when it last connected: writing it, and the tools registered from it until the server
answers in this process."""

import logging
import threading
from typing import Any, Callable, Iterable

from tools.mcp import app_host as _app_host
from tools.mcp import schema as _schema
from tools.mcp.models import get_runtime_store, mcp_field

logger = logging.getLogger("tools.mcp.client")
_store = get_runtime_store()

saved_tools_lock = threading.RLock()  # taken before ``_store.lock``: a stand-in never lands on a live registration
stand_ins: set = set()  # servers whose registered tools are the saved ones: they have not answered in this process
saved_list_changes: dict = {}  # server -> (tools it had beyond its saved list, saved ones it no longer had)


def settle_saved_tools(server_name: str, key, live_names: Iterable[str], deregister: Callable) -> None:
    """*key* is connected and *live_names* are registered: drop what stood in for them, and the tools it no longer
    serves. Chats that started on the saved list keep it (``agent.tool_snapshot``)."""
    live = set(live_names)
    with saved_tools_lock:
        with _store.lock:
            _store.lazy_configs.pop(key, None)
            stale_fingerprint = _store.lazy_fingerprints.pop(key, None)
            cached_names = _store.lazy_tool_names.pop(key, None) or []
            phantom_names = [n for n in cached_names if n not in live]
            if key in stand_ins:
                stand_ins.discard(key)
                saved_list_changes[key] = (live - set(cached_names), set(phantom_names))
        for tool_name in phantom_names:
            deregister(key, tool_name)
    if phantom_names:
        logger.info("MCP server '%s': deregistered %d phantom cached tool(s) not served live (stale schema-cache "
                    "fingerprint %s): %s", server_name, len(phantom_names), stale_fingerprint, ", ".join(phantom_names))


def write_schema_cache(name: str, server: Any, config: dict, should_register: Callable) -> None:
    """Write-through: persist the manifest so the next startup registers this server lazily (no spawn). Never raises."""
    try:
        from tools.mcp import handlers as _registration  # health: allow PLC0415 -- handlers imports this module
        tools_payload = []
        for t in server._tools:
            if not should_register(t.name):
                continue
            # mcp 2.0 renamed every Tool model field to snake_case and left camelCase as a
            # *serialization* alias only, which pydantic does not apply to attribute access: a bare
            # camelCase getattr returns None on 2.x instead of raising.
            schema_obj = mcp_field(t, "input_schema", "inputSchema")
            tools_payload.append({
                "name": t.name, "description": t.description or "",
                "inputSchema": schema_obj if isinstance(schema_obj, dict) else {},
                "annotations": {"readOnlyHint": _registration._annotation_read_only_hint(t)},
                **({"ui": ui} if (ui := _app_host.tool_ui(t)) else {}),  # a saved list hides app-only tools too
            })
        utility_payload = [{"schema": e["schema"], "handler_key": e["handler_key"]}
                           for e in _registration._select_utility_schemas(name, server, config)]
        cache_meta = getattr(server, "_list_cache_meta", None) or {}
        _schema.write_cache_entry(
            name, _schema.config_fingerprint(config), tools=tools_payload, utility_tools=utility_payload,
            ttl_ms=cache_meta.get("ttl_ms"), cache_scope=cache_meta.get("cache_scope"))
    except Exception as exc:  # health: allow BLE001 -- a list that cannot be saved must not fail the connection
        logger.debug("MCP schema cache write failed for '%s': %s", name, exc)
