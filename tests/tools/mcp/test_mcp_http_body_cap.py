"""Non-SSE HTTP response cap failures must fail one call cleanly, never reconnect (#175699)."""

from __future__ import annotations

import asyncio
import json

import httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

import time

from tools.mcp.errors import (
    MCP_LOCAL_OVERFLOW_CODE,
    _TOOL_CALL_STATUSES,
    _is_session_expired_error,
    _make_http_rejection_recorder,
    _make_mcp_body_cap_transport,
)


class _InnerMockTransport(httpx2.AsyncBaseTransport):
    def __init__(self, handler):
        self._handler = handler
        self.requests: list = []

    async def handle_async_request(self, request):
        self.requests.append(request)
        return await self._handler(request)


class _ClosingChunkStream(httpx2.AsyncByteStream):
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for c in self._chunks:
            yield c

    async def aclose(self):
        self.closed = True


def test_non_sse_declared_length_over_cap_returns_local_error_and_closes() -> None:
    limit = 1024
    inner_stream = _ClosingChunkStream([b"x" * 64])

    async def _handler(req):
        return httpx2.Response(
            200,
            headers={
                "content-type": "application/json",
                "content-length": str(limit * 2),
            },
            stream=inner_stream,
            request=req,
        )

    inner = _InnerMockTransport(_handler)

    async def _run():
        transport = _make_mcp_body_cap_transport(httpx2, inner, limit=limit)
        async with httpx2.AsyncClient(transport=transport) as client:
            return await client.post(
                "http://mcp.test/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            )

    resp = asyncio.run(_run())
    assert resp.status_code == 200
    assert inner_stream.closed is True
    body = json.loads(resp.content)
    assert body["error"]["code"] == MCP_LOCAL_OVERFLOW_CODE
    assert "1024" in body["error"]["message"]
    assert "limit" in body["error"]["message"]
    assert "connection closed" not in body["error"]["message"].lower()


def test_non_sse_streamed_over_cap_without_content_length_returns_local_error() -> None:
    limit = 256
    # Chunked responses have no Content-Length header; the cap must still trigger before any byte is yielded.
    inner_stream = _ClosingChunkStream([b"a" * 200, b"b" * 200])

    async def _handler(req):
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            stream=inner_stream,
            request=req,
        )

    async def _run():
        transport = _make_mcp_body_cap_transport(
            httpx2, _InnerMockTransport(_handler), limit=limit
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            return await client.post("http://mcp.test/mcp", content=b"{}")

    resp = asyncio.run(_run())
    assert resp.status_code == 200
    assert inner_stream.closed is True
    err = json.loads(resp.content)["error"]
    assert err["code"] == MCP_LOCAL_OVERFLOW_CODE
    assert str(limit) in err["message"] and "limit" in err["message"]


@pytest.mark.parametrize("declared", [None, "4096"])
def test_non_sse_oversized_429_preserves_status_retry_after_and_recorder(declared) -> None:
    limit = 256
    headers = {"content-type": "text/plain", "retry-after": "37"}
    if declared is not None:
        headers["content-length"] = declared
    inner_stream = _ClosingChunkStream([b"x" * 200, b"y" * 200])
    sink: dict = {}

    async def _handler(req):
        return httpx2.Response(429, headers=headers, stream=inner_stream, request=req)

    async def _run():
        transport = _make_mcp_body_cap_transport(
            httpx2, _InnerMockTransport(_handler), limit=limit
        )
        statuses: dict = {}
        token = _TOOL_CALL_STATUSES.set(statuses)
        try:
            async with httpx2.AsyncClient(
                transport=transport,
                event_hooks={"response": [_make_http_rejection_recorder(sink)]},
            ) as client:
                resp = await client.post(
                    "http://mcp.test/mcp",
                    json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {}},
                )
                body = await resp.aread()
            return resp, body, statuses
        finally:
            _TOOL_CALL_STATUSES.reset(token)

    before = time.monotonic()
    resp, body, statuses = asyncio.run(_run())
    assert resp.status_code == 429
    assert resp.headers.get("retry-after") == "37"
    assert inner_stream.closed is True
    assert len(body) < limit and b"size limit" in body
    assert sink.get("status") == 429
    assert sink.get("retry_at") is not None
    assert 25 <= sink["retry_at"] - before <= 38
    assert statuses.get(9) == 429


def test_non_sse_under_cap_preserves_body_and_closes_upstream_stream() -> None:
    # Use an explicit close-tracking stream (not content=bytes): replacing response.stream with a
    # no-op-close replay buffer must not leak the upstream pool connection slot.
    raw = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"ok": True}}).encode()
    inner_stream = _ClosingChunkStream([raw[:15], raw[15:]])

    async def _handler(req):
        return httpx2.Response(
            200,
            headers={"content-type": "application/json", "x-extra": "1"},
            stream=inner_stream,
            request=req,
        )

    async def _run():
        transport = _make_mcp_body_cap_transport(
            httpx2, _InnerMockTransport(_handler), limit=4096
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            r = await client.post("http://mcp.test/mcp", content=b"{}")
            return r.status_code, r.headers.get("x-extra"), await r.aread()

    status, extra, body = asyncio.run(_run())
    assert status == 200 and extra == "1" and body == raw
    assert inner_stream.closed is True


def test_non_sse_read_error_still_closes_upstream_stream() -> None:
    limit = 4096

    class _FailingStream(httpx2.AsyncByteStream):
        def __init__(self) -> None:
            self.closed = False

        async def __aiter__(self):
            yield b'{"partial":'
            raise httpx2.ReadError("upstream connection reset")

        async def aclose(self):
            self.closed = True

    failing_stream = _FailingStream()

    async def _handler(req):
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            stream=failing_stream,
            request=req,
        )

    async def _run():
        transport = _make_mcp_body_cap_transport(
            httpx2, _InnerMockTransport(_handler), limit=limit
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            await client.post("http://mcp.test/mcp", content=b"{}")

    with pytest.raises(httpx2.ReadError, match="upstream connection reset"):
        asyncio.run(_run())
    assert failing_stream.closed is True


def test_sse_over_cap_behavior_unchanged() -> None:
    # SSE event cap is tracked separately (#151499); keep its streaming rejection intact.
    async def _handler(req):
        stream = _ClosingChunkStream([b"data: " + b"A" * 600 + b"\n\n"])
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=stream,
            request=req,
        )

    async def _run():
        transport = _make_mcp_body_cap_transport(
            httpx2, _InnerMockTransport(_handler), limit=256
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            async with client.stream(
                "POST", "http://mcp.test/mcp", content=b"{}"
            ) as resp:
                await resp.aread()

    with pytest.raises(httpx2.ReadError, match="exceeds 256 bytes"):
        asyncio.run(_run())


def test_sse_declared_content_length_over_cap_rejected_at_headers() -> None:
    # Main's SSE aggregate declared-length pre-check is retained ahead of _CappedStream.
    limit = 256
    inner_stream = _ClosingChunkStream([b"data: ok\n\n"])

    async def _handler(req):
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream", "content-length": str(limit * 4)},
            stream=inner_stream,
            request=req,
        )

    async def _run():
        transport = _make_mcp_body_cap_transport(
            httpx2, _InnerMockTransport(_handler), limit=limit
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            async with client.stream("POST", "http://mcp.test/mcp", content=b"{}") as resp:
                await resp.aread()

    with pytest.raises(httpx2.ReadError, match="declares Content-Length 1024 > 256 bytes cap"):
        asyncio.run(_run())
    assert inner_stream.closed is True


class _InMemoryMcpHttpServer(httpx2.AsyncBaseTransport):
    """Minimal Streamable HTTP MCP server answering plain application/json (not SSE)."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.initialize_count = 0
        self.read_count = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        raw = await request.aread()
        msg = json.loads(raw) if raw else {}
        if request.method == "DELETE":
            return httpx2.Response(200, content=b"", request=request)
        method = msg.get("method")
        if method == "initialize":
            self.initialize_count += 1
            result = {
                "protocolVersion": msg["params"]["protocolVersion"],
                "capabilities": {"resources": {}},
                "serverInfo": {"name": "in-memory-mcp", "version": "1.0"},
            }
        elif method == "resources/read":
            self.read_count += 1
            uri = msg["params"]["uri"]
            if uri == "file:///too-large.bin":
                # ~3x limit of base64 JSON -> deterministically over the cap, under 50 MiB resource cache cap
                blob_b64 = "A" * (self.limit * 3)
                result = {"contents": [{"uri": uri, "blob": blob_b64}]}
            else:
                result = {"contents": [{"uri": uri, "text": "small-ok"}]}
        else:
            # notifications/initialized and friends
            return httpx2.Response(202, content=b"", request=request)
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": msg["id"], "result": result}
        ).encode()
        # Plain JSON response, no Content-Length cap trick — let body bytes flow
        return httpx2.Response(
            200,
            headers={"content-type": "application/json", "mcp-session-id": "s-1"},
            content=payload,
            request=request,
        )


def test_oversized_json_resource_read_fails_once_without_reconnect_or_collateral_damage() -> (
    None
):
    cap = 64 * 1024  # 64 KiB cap for the test
    server = _InMemoryMcpHttpServer(limit=cap)

    async def _run():
        client = httpx2.AsyncClient(
            transport=_make_mcp_body_cap_transport(httpx2, server, limit=cap),
            timeout=5.0,
        )
        async with client:
            async with streamable_http_client(
                "http://in-memory.test/mcp",
                http_client=client,
                terminate_on_close=False,
            ) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    init_after_handshake = server.initialize_count
                    # 1) Oversized plain-JSON resource fails with an actionable size error
                    with pytest.raises(MCPError) as exc_info:
                        await session.read_resource("file:///too-large.bin")
                    msg = str(exc_info.value)
                    assert str(cap) in msg and "limit" in msg.lower()
                    assert "connection closed" not in msg.lower()
                    # 2) Crucially: NOT classified as session expiry -> no transport reconnect/retry
                    assert _is_session_expired_error(exc_info.value) is False
                    assert server.initialize_count == init_after_handshake
                    # 3) Subsequent calls on the same session still work (no "is not connected" outage)
                    ok = await session.read_resource("file:///ok.txt")
                    assert ok.contents[0].text == "small-ok"
                    assert server.initialize_count == init_after_handshake

    asyncio.run(_run())
