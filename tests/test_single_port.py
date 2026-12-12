import asyncio

import pytest

from hermes_cli.single_port import (
    SinglePortRouter,
    has_api_credential,
    parse_headers,
    parse_request_line,
    route_target,
)


@pytest.mark.parametrize(
    ("target", "headers", "expected"),
    [
        ("/health", {}, "api"),
        ("/healthz", {}, "web"),
        ("/v1/models", {}, "api"),
        ("/v1/chat/completions?x=1", {}, "api"),
        ("/api/sessions", {"authorization": "Bearer secret"}, "api"),
        ("/api/sessions", {"x-api-key": "secret"}, "api"),
        ("/api/sessions", {"cookie": "session=abc"}, "web"),
        ("/api/jobs", {"authorization": "Bearer secret"}, "api"),
        ("/api/cron/fire", {"authorization": "Bearer secret"}, "api"),
        ("/assets/app.js", {}, "web"),
        ("http://example.test/v1/models", {}, "api"),
        ("http://example.test/dashboard", {}, "web"),
    ],
)
def test_route_target(target, headers, expected):
    assert route_target(target, headers) == expected


def test_credential_helpers():
    assert has_api_credential({"authorization": "Bearer x"})
    assert has_api_credential({"x-api-key": "x"})
    assert not has_api_credential({"authorization": "Basic x"})
    assert parse_request_line(b"GET /v1/models HTTP/1.1") == ("GET", "/v1/models")
    assert parse_request_line(b"garbage") is None
    assert parse_headers(b"GET / HTTP/1.1\r\nHost: x\r\nX-Api-Key: k\r\n\r\n") == {
        "host": "x",
        "x-api-key": "k",
    }


async def _backend(
    name: str, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    try:
        await reader.readuntil(b"\r\n\r\n")
        body = name.encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Length: "
            + str(len(body)).encode()
            + b"\r\nConnection: close\r\n\r\n"
            + body
        )
        await writer.drain()
    finally:
        writer.close()


async def _roundtrip(port: int, request: bytes) -> str:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(request)
        await writer.drain()
        data = await reader.read()
    finally:
        writer.close()
    return data.decode("latin-1")


@pytest.mark.asyncio
async def test_router_splits_api_and_web():
    api = await asyncio.start_server(lambda r, w: _backend("api", r, w), "127.0.0.1", 0)
    web = await asyncio.start_server(lambda r, w: _backend("web", r, w), "127.0.0.1", 0)
    api_port = api.sockets[0].getsockname()[1]
    web_port = web.sockets[0].getsockname()[1]
    router = SinglePortRouter(
        ("127.0.0.1", 0), ("127.0.0.1", api_port), ("127.0.0.1", web_port)
    )
    await router.start()
    port = router.port
    try:
        assert (
            await _roundtrip(port, b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
        ).endswith("api")
        assert (
            await _roundtrip(
                port, b"GET /api/sessions HTTP/1.1\r\nAuthorization: Bearer k\r\n\r\n"
            )
        ).endswith("api")
        assert (
            await _roundtrip(port, b"GET /api/sessions HTTP/1.1\r\nCookie: a=b\r\n\r\n")
        ).endswith("web")
        assert (await _roundtrip(port, b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")).endswith(
            "web"
        )
    finally:
        await router.close()
        api.close()
        web.close()
        await api.wait_closed()
        await web.wait_closed()
