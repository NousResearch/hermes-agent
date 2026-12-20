"""Draft MCP push over real loopback HTTP; no callback listener on the client."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from gateway.mcp_event_push import PushSubscription, run_push_subscription
from tools.mcp.event_stream import CLIENT_CAPABILITIES, EVENTS_EXTENSION, StreamStopped

httpx2 = pytest.importorskip("httpx2")
web = pytest.importorskip("aiohttp.web")
_SUB_ID = "io.modelcontextprotocol/subscriptionId"
_SUB = PushSubscription("task.created", {"group": "demo"})


@asynccontextmanager
async def _server(handler):
    app = web.Application()
    app.router.add_post("/mcp", handler)
    runner = web.AppRunner(app, handler_cancellation=True)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}/mcp"
    finally:
        await runner.cleanup()


async def _sse(request):
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8"})
    await response.prepare(request)
    return response


async def _notify(response, request_id, kind, **params):
    frame = {"jsonrpc": "2.0", "method": f"notifications/events/{kind}",
             "params": {**params, "_meta": {_SUB_ID: request_id}}}
    await response.write(f"data: {json.dumps(frame)}\r\n\r\n".encode())


def _pump(client, url, admit, checkpoint, *, heartbeat_timeout=4.0, reconcile=None):
    return run_push_subscription(
        client, url, _SUB, protocol_version="2025-11-25", session_id="test-session",
        cursor=None, admit=admit, checkpoint=checkpoint, reconcile=reconcile,
        heartbeat_timeout=heartbeat_timeout, retry_floor=0.01,
    )


@pytest.mark.asyncio
async def test_outbound_push_replays_from_admitted_cursor_and_deduplicates():
    posts, ledger = [], []
    event = {"eventId": "task-1", "name": _SUB.name, "timestamp": "2026-01-01T01:00:00Z",
             "data": {"text": "untrusted"}}

    async def handler(request):
        rpc = await request.json()
        posts.append((rpc, request.headers.copy()))
        response = await _sse(request)
        count = len(posts)
        await _notify(response, rpc["id"], "active", cursor="start" if count == 1 else rpc["params"]["cursor"],
                      truncated=count == 3)
        if count == 1:
            await _notify(response, rpc["id"], "heartbeat", cursor="heartbeat")
            await _notify(response, rpc["id"], "error", error={"code": -32603}, cursor="ignored")
        await _notify(response, rpc["id"], "event", **event, cursor="event", deliver="not-a-destination")
        if count == 3:
            await _notify(response, rpc["id"], "heartbeat", cursor=None)
            await _notify(response, rpc["id"], "terminated", error={"code": -32024, "message": "not logged"})
        return response

    async def admit(occurrence):
        assert occurrence == event
        first = ("admit", "task-1") not in ledger
        ledger.append(("admit", occurrence["eventId"]))
        return not first

    async def checkpoint(cursor):
        ledger.append(("checkpoint", cursor))

    async def reconcile():
        ledger.append(("reconcile", None))

    async with _server(handler) as url, httpx2.AsyncClient(headers={"Authorization": "Bearer fixture"}) as client:
        with pytest.raises(StreamStopped, match="terminated \\(code -32024\\)"):
            await asyncio.wait_for(_pump(client, url, admit, checkpoint, reconcile=reconcile), timeout=5)

    assert [post[0]["params"]["cursor"] for post in posts] == [None, "heartbeat", "event"]
    assert len({post[0]["id"] for post in posts}) == len(posts)
    for rpc, headers in posts:
        assert rpc["method"] == "events/stream"
        assert rpc["params"] == {"name": _SUB.name, "arguments": _SUB.arguments,
                                 "_meta": {CLIENT_CAPABILITIES: {"extensions": {EVENTS_EXTENSION: {}}}},
                                 "maxAgeMs": _SUB.max_age_ms, "cursor": rpc["params"]["cursor"]}
        assert headers["Mcp-Method"] == "events/stream"
        assert headers["Mcp-Name"] == _SUB.name
        assert headers["Authorization"] == "Bearer fixture"
        assert headers["Mcp-Session-Id"] == "test-session"
        assert headers["MCP-Protocol-Version"] == "2025-11-25"
        assert headers["Accept"] == "application/json, text/event-stream"
    assert ledger == [("checkpoint", "start"), ("checkpoint", "heartbeat"), ("admit", "task-1"),
                      ("admit", "task-1"), ("checkpoint", "event"), ("reconcile", None), ("checkpoint", None)]


@pytest.mark.asyncio
async def test_silent_stream_reopens_and_gateway_cancellation_aborts_the_post():
    posts = []
    second_open, second_closed = asyncio.Event(), asyncio.Event()
    keep_open = asyncio.Event()

    async def handler(request):
        rpc = await request.json()
        posts.append(rpc["params"]["cursor"])
        second = len(posts) == 2
        response = await _sse(request)
        try:
            await _notify(response, rpc["id"], "active", cursor="start")
            await response.write(b": an SSE comment is not an MCP heartbeat\n\n")
            if second:
                second_open.set()
            await keep_open.wait()
        finally:
            if second:
                second_closed.set()
        return response

    async def admit(_):
        pytest.fail("control frames must not enter gateway admission")

    async def checkpoint(_):
        pass

    async with _server(handler) as url, httpx2.AsyncClient() as client:
        task = asyncio.create_task(_pump(client, url, admit, checkpoint, heartbeat_timeout=2.0))
        try:
            await asyncio.wait_for(second_open.wait(), timeout=8)
            assert posts == [None, "start"]
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        try:
            await asyncio.wait_for(second_closed.wait(), timeout=4)
        finally:
            keep_open.set()


@pytest.mark.parametrize("scenario, expected", [
    ("reject", "request rejected \\(code -32602\\)"),
    ("foreign", "Uncorrelated notification"),
    ("redirect", "Expected SSE from events/stream \\(HTTP status 307\\)"),
    ("unconfirmed", "Expected active confirmation"),
])
@pytest.mark.asyncio
async def test_refused_or_invalid_stream_never_admits_or_advances_cursor(scenario, expected):
    requests = []

    async def handler(request):
        rpc = await request.json()
        requests.append(rpc)
        if scenario == "redirect":
            raise web.HTTPTemporaryRedirect(location="/not-the-configured-endpoint")
        if scenario == "reject":
            return web.json_response({"jsonrpc": "2.0", "id": rpc["id"],
                                      "error": {"code": -32602, "message": "bad arguments"}}, status=400)
        response = await _sse(request)
        await _notify(response, "wrong" if scenario == "foreign" else rpc["id"], "heartbeat", cursor="ignored")
        return response

    async def forbidden(_):
        pytest.fail("invalid streams must not admit or checkpoint")

    async with _server(handler) as url, httpx2.AsyncClient(follow_redirects=True) as client:
        with pytest.raises(StreamStopped, match=expected):
            await asyncio.wait_for(_pump(client, url, forbidden, forbidden), timeout=5)
    assert len(requests) == 1
