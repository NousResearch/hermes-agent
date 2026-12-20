"""One outbound HTTP subscription for the beta MCP Events extension.

The caller supplies its authenticated HTTP client and negotiated MCP headers. This
uses POST response SSE, not the legacy SSE transport or Streamable HTTP GET replay.
"""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, aclosing
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from httpx2 import AsyncClient

_MAX_FRAME_BYTES = 256 * 1024
EVENTS_EXTENSION = "io.modelcontextprotocol/events"
CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
_SUBSCRIPTION_ID = "io.modelcontextprotocol/subscriptionId"
_NOTIFICATIONS = {f"notifications/events/{kind}": kind
                  for kind in ("active", "event", "heartbeat", "error", "terminated")}


class StreamInterrupted(Exception):
    """The caller may open a new POST with the last accepted cursor."""


class StreamStopped(Exception):
    """Do not retry this subscription automatically."""


class StreamSessionExpired(StreamStopped):
    """The server no longer recognizes the negotiated stateful session."""


def _decode(raw: str | bytes, request_id: str, *, response_only: bool = False) -> tuple[str, dict] | None:
    try:
        frame = json.loads(raw)
    except ValueError:
        raise StreamStopped("Invalid JSON on MCP event stream") from None
    if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0":
        raise StreamStopped("Invalid JSON-RPC envelope on MCP event stream")
    if "id" in frame:
        if frame["id"] != request_id or "method" in frame:
            raise StreamStopped("Uncorrelated response on MCP event stream")
        if "error" in frame and "result" not in frame:
            raise StreamStopped(f"MCP event stream request rejected (code {_error_code(frame)})")
        if not response_only and "error" not in frame and isinstance(frame.get("result"), dict):
            return "end", {}
        raise StreamStopped("Expected SSE or a JSON-RPC error from events/stream")
    if response_only:
        raise StreamStopped("Expected a JSON-RPC error from events/stream")
    method = frame.get("method")
    kind = _NOTIFICATIONS.get(method) if isinstance(method, str) else None
    if kind is None:
        return None
    params = frame.get("params")
    meta = params.get("_meta") if isinstance(params, dict) else None
    if not isinstance(meta, dict) or meta.get(_SUBSCRIPTION_ID) != request_id:
        raise StreamStopped("Uncorrelated notification on MCP event stream")
    if kind == "terminated":
        raise StreamStopped(f"MCP event stream terminated (code {_error_code(params)})")
    if "cursor" in params and params["cursor"] is not None and not isinstance(params["cursor"], str):
        raise StreamStopped("Invalid cursor on MCP event stream")
    return kind, params


def _error_code(frame: dict) -> int | None:
    error = frame.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return code if type(code) is int else None


async def _read_rejection(response, request_id: str) -> None:
    body = bytearray()
    async for chunk in response.aiter_bytes(chunk_size=16 * 1024):
        body.extend(chunk)
        if len(body) > _MAX_FRAME_BYTES:
            raise StreamStopped("Oversized JSON response to events/stream")
    _decode(bytes(body), request_id, response_only=True)


async def _read_frames(response, request_id: str, heartbeat_timeout: float) -> AsyncGenerator[tuple[str, dict], None]:
    from httpx2 import EventSource  # health: allow PLC0415 -- push HTTP client is an optional MCP extra

    loop = asyncio.get_running_loop()
    deadline = loop.time() + heartbeat_timeout
    frames = aiter(EventSource(response, max_event_size=_MAX_FRAME_BYTES))
    while True:
        try:
            async with asyncio.timeout_at(deadline):
                frame = await anext(frames)
        except StopAsyncIteration:
            return
        if not frame.data:
            continue
        decoded = _decode(frame.data, request_id)
        if decoded is None:
            continue
        kind, _ = decoded
        if kind == "end":
            return
        if kind == "active" and "heartbeatMs" in decoded[1]:
            interval = decoded[1]["heartbeatMs"]
            if type(interval) is not int or interval <= 0:
                raise StreamStopped("Invalid MCP Events heartbeat interval")
            heartbeat_timeout = min(300_000, interval) * 0.003
        yield decoded
        if kind in {"active", "event", "heartbeat"}:
            # Backpressure from the admission/checkpoint consumer is not upstream silence.
            deadline = loop.time() + heartbeat_timeout


async def stream_events(
    client: "AsyncClient", url: str, *, protocol_version: str, session_id: str | None,
    name: str, arguments: dict, cursor: str | None, max_age_ms: int, heartbeat_timeout: float = 65.0,
    param_headers: dict[str, str] | None = None,
) -> AsyncGenerator[tuple[str, dict], None]:
    """Yield correlated frames until the server closes the POST or the caller closes the iterator."""
    import httpx2  # health: allow PLC0415 -- push HTTP client is an optional MCP extra
    from hermes_cli.version_info import get_version_info  # health: allow PLC0415 -- keep version lookup out of startup
    from mcp.shared.inbound import encode_header_value  # health: allow PLC0415 -- optional MCP SDK
    from mcp_types.version import MODERN_PROTOCOL_VERSIONS  # health: allow PLC0415 -- optional MCP SDK

    request_id = f"events-{uuid4().hex}"
    headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": protocol_version,
               "Mcp-Method": "events/stream", "Mcp-Name": encode_header_value(name), **(param_headers or {})}
    if session_id is not None:
        headers["Mcp-Session-Id"] = session_id
    request = {"jsonrpc": "2.0", "id": request_id, "method": "events/stream",
               "params": {"name": name, "arguments": arguments, "cursor": cursor, "maxAgeMs": max_age_ms}}
    meta = {CLIENT_CAPABILITIES: {"extensions": {EVENTS_EXTENSION: {}}}}
    if protocol_version in MODERN_PROTOCOL_VERSIONS:
        meta["io.modelcontextprotocol/protocolVersion"] = protocol_version
        meta["io.modelcontextprotocol/clientInfo"] = {"name": "hermes-agent", "version": get_version_info().base_version}
    request["params"]["_meta"] = meta
    try:
        # Disable the ordinary RPC read timeout; the per-frame heartbeat deadline below is authoritative.
        timeout = httpx2.Timeout(connect=client.timeout.connect, read=None,
                                 write=client.timeout.write, pool=client.timeout.pool)
        async with AsyncExitStack() as stack:
            async with asyncio.timeout(heartbeat_timeout):
                response = await stack.enter_async_context(client.stream(
                    "POST", url, json=request, headers=headers, timeout=timeout, follow_redirects=False,
                ))
                status = response.status_code
                if status == 404 and session_id is not None:
                    raise StreamSessionExpired("MCP event stream session expired")
                if status in (408, 429) or 500 <= status <= 599:
                    raise StreamInterrupted(f"Retryable MCP event stream HTTP status {status}")
                media_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                if media_type == "application/json" and status in (200, 400, 422):
                    await _read_rejection(response, request_id)
                if status != 200 or media_type != "text/event-stream":
                    raise StreamStopped(f"Expected SSE from events/stream (HTTP status {status})")
            async with aclosing(_read_frames(response, request_id, heartbeat_timeout)) as frames:
                async for frame in frames:
                    yield frame
    except httpx2.SSEError:
        raise StreamStopped("Invalid or oversized MCP SSE frame") from None
    except (TimeoutError, httpx2.RequestError):
        raise StreamInterrupted("MCP event stream disconnected or timed out") from None
