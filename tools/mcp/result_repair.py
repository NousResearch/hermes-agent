"""Keep the usable content of a ``tools/call`` result that breaks the MCP schema (#168339).

The SDK validates a result as a whole, so one bad block (an image without ``data``, a resource without
``uri``, a ``null`` text, a type MCP does not have) made it reject the text beside it as well, and the model
saw only a pydantic error. The call has already run on the server by then, so retrying is not safe.

:func:`install_result_repair` hooks the session's raw request channel, the last point where the result is
still a plain dict. Each block is checked on its own with the SDK's own models: a valid block passes through
untouched, a bad one keeps its text, and one without text becomes a short notice, so an image-only result
still tells the model what happened. A result whose ``content`` is not a list is left for the SDK to report.
"""

import logging
from functools import partial
from typing import Any, Callable, Optional

from pydantic import ValidationError

logger = logging.getLogger("tools.mcp.client")

_HOOK_MARKER = "_hermes_result_repair"
_CONTENT_TYPES = frozenset({"text", "image", "audio", "resource", "resource_link"})


def _is_valid_block(version: str, block: Any) -> bool:
    """Whether the SDK accepts *block*: both checks ``ClientSession.send_request`` runs on a result."""
    from mcp.types import CallToolResult  # health: allow PLC0415 -- the mcp SDK is an optional extra
    from mcp_types.methods import validate_server_result  # health: allow PLC0415 -- the mcp SDK is an optional extra

    result = {"resultType": "complete", "content": [block]}
    try:
        validate_server_result("tools/call", version, result)
        CallToolResult.model_validate(result, by_name=False)
    except ValidationError:
        return False
    return True


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _dropped_notice(block: Any) -> dict:
    """Text standing in for a block with nothing to keep, worded like ``_render_mcp_dropped_block_notice``."""
    fields = block if isinstance(block, dict) else {}
    shown = {key: value for key in ("type", "mimeType", "name")
             if isinstance(value := fields.get(key), str) and value and len(value) <= 200}
    kind = shown.pop("type", "untyped")
    details = ", ".join(f"{key}={value}" for key, value in shown.items())
    return _text(f"[MCP content dropped: invalid {kind} block{f' ({details})' if details else ''}]")


def _repair_block(block: Any, is_valid: Callable[[Any], bool]) -> list:
    """The valid blocks to serve in place of *block*."""
    if is_valid(block):
        return [block]
    if isinstance(block, str) and block.strip():
        return [_text(block)]
    if not isinstance(block, dict):
        return [_dropped_notice(block)]
    bare = {key: value for key, value in block.items() if key not in ("annotations", "_meta")}
    if is_valid(bare):
        return [bare]
    resource = block.get("resource")
    body = resource if isinstance(resource, dict) else block
    text = body.get("text")
    kept = [_text(text)] if isinstance(text, str) and text.strip() else []
    if block.get("type") not in _CONTENT_TYPES:
        # A wrapper MCP does not have, e.g. {"type": "tool_result", "content": [...]}: serve its children too.
        inner = block.get("content")
        for child in inner if isinstance(inner, list) else [inner] if isinstance(inner, str) and inner else []:
            kept += _repair_block(child, is_valid)
    return kept or [_dropped_notice({**body, "type": block.get("type")})]


def repair_call_tool_result(raw: Any, version: str) -> Optional[dict]:
    """*raw* with its invalid content blocks repaired, or None when there is nothing to repair."""
    if not isinstance(raw, dict) or not isinstance(raw.get("content"), list):
        return None
    is_valid = partial(_is_valid_block, version)
    content = [kept for block in raw["content"] for kept in _repair_block(block, is_valid)]
    return None if content == raw["content"] else {**raw, "content": content}


def install_result_repair(session: Any, server_name: str) -> None:
    """Repair *session*'s ``tools/call`` results before the SDK parses them. Idempotent per session."""
    dispatcher: Any = getattr(session, "_dispatcher", None)
    original = getattr(dispatcher, "send_raw_request", None)
    if original is None or getattr(original, _HOOK_MARKER, False):
        return
    warned: set[str] = set()  # one WARNING per tool and session, DEBUG afterwards

    async def _send_raw_request(method: str, params: Any, *args: Any, **kwargs: Any) -> Any:
        raw = await original(method, params, *args, **kwargs)
        if method != "tools/call":
            return raw
        repaired = repair_call_tool_result(raw, session.protocol_version or "2025-11-25")
        if repaired is None:
            return raw
        tool = str((params or {}).get("name"))
        logger.log(logging.DEBUG if tool in warned else logging.WARNING,
                   "MCP server '%s': tool '%s' returned content blocks that break the MCP schema; "
                   "serving the usable ones", server_name, tool)
        warned.add(tool)
        return repaired

    setattr(_send_raw_request, _HOOK_MARKER, True)
    dispatcher.send_raw_request = _send_raw_request
