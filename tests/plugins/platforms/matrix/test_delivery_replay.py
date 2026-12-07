"""Regression for #165372: only a Matrix send that never left may be replayed."""

import asyncio
import socket
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.outbound import senders
from gateway.platforms._shared import NONE, UNCERTAIN, delivery_state
from plugins.platforms.matrix.adapter import (
    MATRIX_MAX_MESSAGE_LENGTH_CEILING,
    MatrixAdapter,
    _create_matrix_session,
    _standalone_send,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("lane", ["standalone", "live"])
@pytest.mark.parametrize("prior_send", ["none", "landed", "lost_response"])
async def test_matrix_replays_only_when_nothing_was_sent(lane, prior_send):
    requests = []

    async def homeserver(reader, writer):
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            for header in headers.split(b"\r\n"):
                if header.lower().startswith(b"content-length:"):
                    await reader.readexactly(int(header.split(b":", 1)[1]))
            requests.append(headers)
            server.close()
            if prior_send == "landed":
                body = b'{"event_id":"$first"}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Connection: close\r\nContent-Length: " + str(len(body)).encode()
                    + b"\r\n\r\n" + body
                )
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = None if prior_send == "none" else await asyncio.start_server(homeserver, sock=listener)
        config = PlatformConfig(
            enabled=True, token="test_token",
            extra={"homeserver": url, "user_id": "@bot:example.org", "e2ee_mode": "off"},
        )
        room = "!room:example.org"
        message = "x" * MATRIX_MAX_MESSAGE_LENGTH_CEILING + "\n\ntail"
        try:
            if lane == "standalone":
                result = await _standalone_send(config, room, message)
            else:
                pytest.importorskip("mautrix")
                from mautrix.api import HTTPAPI
                from mautrix.client import Client

                adapter = MatrixAdapter(config)
                async with _create_matrix_session(None) as session:
                    adapter._client = Client(api=HTTPAPI(url, token=config.token, client_session=session))
                    result = await senders._matrix_send_core(adapter, room, message, [], None)
        finally:
            if server is not None:
                server.close()
                await server.wait_closed()

    assert result.get("error")
    assert len(requests) == (0 if prior_send == "none" else 1)
    assert delivery_state(result) == (NONE if prior_send == "none" else UNCERTAIN)


@pytest.mark.asyncio
async def test_ephemeral_connect_failure_is_replayable(monkeypatch):
    from plugins.platforms.matrix import adapter as matrix

    adapter = AsyncMock()
    adapter.connect.return_value = False
    monkeypatch.setattr(senders, "_live_adapter", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(matrix, "MatrixAdapter", lambda config: adapter)

    result = await senders._send_matrix_via_adapter(
        PlatformConfig(enabled=True), "!room:example.org", "scheduled report",
    )

    assert delivery_state(result) == NONE
    adapter.send.assert_not_awaited()
    adapter.disconnect.assert_awaited_once()
