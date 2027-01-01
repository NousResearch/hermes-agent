"""Lenient JSON-RPC parsing for MCP server replies.

The MCP SDK parses every inbound message (stdio lines, SSE events, HTTP JSON bodies) with one
pydantic ``TypeAdapter``. When that fails on stdio or SSE, the SDK logs the error and drops the
message, so the request it answered waits for the full timeout: discovery stalls for
``connect_timeout`` and a tool call hangs for its 300 s budget.

``install()`` wraps the adapter's ``validate_json`` once. A message valid on the strict path never
reaches the fallback. A rejected one is either

* read anyway, when only its text is off: a lone UTF-16 surrogate escape (``"\\ud83d"``, e.g. a
  description cut inside an emoji; becomes U+FFFD), invalid UTF-8, a raw control character, or
  text after a complete reply; or
* answered with an error for its request, when it is a reply whose top-level ``id`` is certain; or
* rejected with the original error.

A reply that follows other text on its line is left rejected on purpose: that line may be the
server's log of the reply it is about to send, and this parser cannot wait for the real one.
"""

import importlib
import json
import logging
import re

logger = logging.getLogger("tools.mcp.client")

_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_INSTALLED_MARK = "_hermes_lenient_json"
_DECODER = json.JSONDecoder(strict=False)
# A string (possibly cut short), a structural character, or a bare scalar.
_TOKEN = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"?|[{}\[\]:,]|[^\s"{}\[\]:,]+', re.DOTALL)
_VALUE_END = re.compile(r"\s*[,}]")
_PARSE_ERROR = -32700


def _scrub(value):
    if isinstance(value, str):
        return _LONE_SURROGATE.sub("\ufffd", value)
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, dict):
        return {_scrub(k): _scrub(v) for k, v in value.items()}
    return value


def _read_loosely(text: str):
    """The message *text* starts with. Only a reply may have more text after it: a request that does
    is a server logging what it received."""
    value, end = _DECODER.raw_decode(text)
    if text[end:].strip() and not (isinstance(value, dict) and "method" not in value):
        raise ValueError("text after a message that is not a reply")
    return _scrub(value)


def _reply_id(text: str):
    """The top-level ``id`` of a malformed JSON-RPC reply, as JSON text. None for a request, a
    notification, any other text, and an id that is missing, repeated or possibly cut short."""
    members, ids, key, previous, depth = {}, [], "", "", 0
    for match in _TOKEN.finditer(text):
        token = match[0]
        if depth == 1 and token == ":":
            key = previous
        elif depth == 1 and previous == ":":
            members[key] = token
            if key == '"id"':
                ids.append(token if _VALUE_END.match(text, match.end()) else None)
        if token in ("{", "["):
            depth += 1
        elif token in ("}", "]"):
            depth -= 1
        if depth <= 0:  # the end of the message, or a line that is not an object
            break
        previous = token
    is_reply = (members.get('"jsonrpc"') == '"2.0"' and '"method"' not in members
                and ('"result"' in members or '"error"' in members))
    return ids[0] if is_reply and len(ids) == 1 else None


def _invalid_reply(text: str, exc: ValueError):
    """An error that answers the request the malformed reply *text* belongs to, or None."""
    if (reply_id := _reply_id(text)) is None:
        return None
    first = exc.errors()[0]  # ty: ignore[unresolved-attribute]  # pydantic ValidationError
    reason = first["msg"] if first["type"] == "json_invalid" else "not a valid JSON-RPC reply"
    logger.warning("MCP server sent a malformed reply to request %s (%s)", reply_id, reason)
    # lost_reply.reply_lost() knows this error by "failed to parse": a write may have run.
    return {"jsonrpc": "2.0", "id": json.loads(reply_id),
            "error": {"code": _PARSE_ERROR, "message": f"Failed to parse the MCP server's reply: {reason}"}}


def _lenient(strict, adapter):
    def validate_json(data, *args, **kwargs):
        try:
            return strict(data, *args, **kwargs)
        except ValueError as exc:  # pydantic ValidationError subclasses ValueError
            is_bytes = isinstance(data, (bytes, bytearray))
            text = (data.decode("utf-8", "replace") if is_bytes else data).strip()
            try:
                message = adapter.validate_python(_read_loosely(text), **kwargs)
                logger.debug("MCP message had malformed text; read it anyway")
                return message
            except (ValueError, RecursionError):
                pass
            # Bytes are an HTTP response body: the transport answers its own request on an error.
            try:
                if not is_bytes and (reply := _invalid_reply(text, exc)) is not None:
                    return adapter.validate_python(reply, **kwargs)
            except ValueError:  # an id no request can have
                pass
            raise
    setattr(validate_json, _INSTALLED_MARK, True)
    return validate_json


def install() -> bool:
    """Wrap the SDK's shared JSON-RPC adapter (idempotent). False when the SDK lacks one."""
    for module_name in ("mcp_types", "mcp.types"):
        try:
            adapter = getattr(importlib.import_module(module_name), "jsonrpc_message_adapter", None)
        except ImportError:
            continue
        if adapter is None:
            continue
        current = adapter.validate_json
        if not getattr(current, _INSTALLED_MARK, False):
            adapter.validate_json = _lenient(current, adapter)
        return True
    return False
