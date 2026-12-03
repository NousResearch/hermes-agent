"""Shared MCP tool-row formatting and live-tool cache lookup."""

from __future__ import annotations

import json
import logging
from typing import Any, Iterable

from tools.mcp import client as _core
from tools.mcp.scope import _server_key

logger = logging.getLogger(__name__)

_ANNOTATION_FIELDS = (
    ("readOnlyHint", "read_only_hint"),
    ("destructiveHint", "destructive_hint"),
    ("idempotentHint", "idempotent_hint"),
    ("openWorldHint", "open_world_hint"),
)


def extract_tool_annotations(tool: Any) -> dict[str, bool] | None:
    """Return MCP ToolAnnotations hints as a compact camelCase dict, or None when absent."""
    ann = getattr(tool, "annotations", None)
    if ann is None:
        return None
    out: dict[str, bool] = {}
    for camel, snake in _ANNOTATION_FIELDS:
        val = ann.get(camel, ann.get(snake)) if isinstance(ann, dict) else getattr(ann, camel, getattr(ann, snake, None))
        if isinstance(val, bool):
            out[camel] = val
    return out or None


def format_mcp_tool_rows(server_name: str, tools: Iterable[Any]) -> list[dict[str, Any]]:
    """Format raw MCP SDK ``Tool`` objects into wire-safe ``{name, description, schema_chars, annotations?}`` rows."""
    rows: list[dict[str, Any]] = []
    for tool in tools:
        tool_name = str(getattr(tool, "name", "") or "")
        desc = (getattr(tool, "description", None) or "").strip()
        if len(desc) > 200:
            desc = desc[:197] + "..."
        raw_schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {}
        schema_chars = 0
        try:
            schema_chars = len(
                json.dumps(
                    {"name": f"mcp_{server_name}_{tool_name}", "description": desc, "parameters": raw_schema},
                    default=str,
                )
            )
        except Exception:
            logger.debug("MCP tool schema size computation failed for %s/%s", server_name, tool_name, exc_info=True)
        row: dict[str, Any] = {"name": tool_name, "description": desc, "schema_chars": schema_chars}
        if annotations := extract_tool_annotations(tool):
            row["annotations"] = annotations
        rows.append(row)
    return rows


def get_live_mcp_server_tools(name: str, *, include_runtime: bool = True) -> dict[str, Any] | None:
    """Return formatted tool rows from an already-connected MCP server for the active profile, or None."""
    if not include_runtime:
        return None
    key = _server_key(name)
    with _core._lock:
        server = _core._servers.get(key)
        if server is None or getattr(server, "session", None) is None:
            return None
        tools = list(getattr(server, "_tools", None) or ())
    return {"tools": format_mcp_tool_rows(name, tools)}
