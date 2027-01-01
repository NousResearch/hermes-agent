"""A streaming ``/v1/chat/completions`` client that disconnects mid-reply keeps the partial reply in the
session transcript, marked ``finish_reason="interrupted"`` so transcript readers can tell it from a
finished answer (#136160).

Real ``APIServerAdapter`` routes on a real ``AppRunner``/``TCPSite`` (production's server shape:
aiohttp's ``TestServer`` cancels the handler on disconnect, which production never does), a real
``AIAgent`` streaming from a loopback model, and a raw socket the client drops after the first few
content frames — the browser-tab-closed shape.
"""

import asyncio
import json
import os
import socket
import struct
import threading
from pathlib import Path

import pytest
from aiohttp import ClientSession, web

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_read import transcript_rows

LONG_REPLY = "".join(f"word{i} " for i in range(400))
SHORT_REPLY = "short complete answer"


def _turn_finished_event(monkeypatch) -> threading.Event:
    """Set once the agent's turn (and its final persist) has returned on the worker thread."""
    import run_agent

    done = threading.Event()
    original = run_agent.AIAgent.run_conversation

    def run_conversation(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        finally:
            done.set()

    monkeypatch.setattr(run_agent.AIAgent, "run_conversation", run_conversation)
    return done


async def _stream_then_drop(port: int) -> str:
    """POST a streaming chat completion, read a few content frames, then reset the socket."""
    body = json.dumps({"model": "fake-model", "stream": True,
                       "messages": [{"role": "user", "content": "write a long answer"}]}).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n"
                 + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    await writer.drain()
    received = b""
    while received.count(b'"content"') < 12:
        chunk = await reader.read(4096)
        assert chunk, "server closed the stream before the client dropped it"
        received += chunk
    writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    writer.transport.abort()
    head = received.split(b"\r\n\r\n", 1)[0].decode()
    return next(line.split(":", 1)[1].strip() for line in head.split("\r\n")
                if line.lower().startswith("x-hermes-session-id:"))


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [True, False], ids=["client_disconnects", "stream_completes"])
async def test_disconnected_stream_keeps_partial_reply_marked_interrupted(disconnect, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    turn_done = _turn_finished_event(monkeypatch)
    reply = LONG_REPLY if disconnect else SHORT_REPLY
    with FakeLLMServer([Text(reply, chunk_chars=8, delay_per_chunk=0.02)]) as srv:
        write_hermes_home(home, srv.base_url)
        adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
        app = web.Application()
        app.router.add_post("/v1/chat/completions", adapter._handle_chat_completions)
        app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with ClientSession() as http:
                if disconnect:
                    session_id = await _stream_then_drop(port)
                else:
                    async with http.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={
                            "model": "fake-model", "stream": True,
                            "messages": [{"role": "user", "content": "write a long answer"}]}) as resp:
                        session_id = resp.headers["X-Hermes-Session-Id"]
                        await resp.text()
                assert await asyncio.to_thread(turn_done.wait, 30)
                async with http.get(f"http://127.0.0.1:{port}/api/sessions/{session_id}/messages") as resp:
                    rows = (await resp.json())["data"]
            store = adapter._store_beside(await adapter._ensure_store_async())
            stored = transcript_rows(store, session_id)
            status = store.sessions.lifecycle_statuses([session_id])[session_id].value
        finally:
            await runner.cleanup()

    assert [row["role"] for row in rows] == ["user", "assistant"]
    reply_row = rows[-1]
    if disconnect:
        assert reply_row["content"] and LONG_REPLY.startswith(reply_row["content"])
        assert len(reply_row["content"]) < len(LONG_REPLY.strip())
        assert (reply_row["finish_reason"], status) == ("interrupted", "interrupted")
        # The reader left; nobody pressed Stop. The row says so beside the partial, in no second row.
        assert stored[-1]["display_metadata"] == {"interrupted": True, "stop_cause": "sse_client_disconnected"}
    else:
        assert (reply_row["content"], reply_row["finish_reason"], status) == (SHORT_REPLY, "stop", "complete")
