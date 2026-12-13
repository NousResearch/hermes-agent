"""A JSON reply to a caller that already hung up is dropped quietly, not raised out of the handler."""

import io
import logging

import pytest

from plugins.platforms.a2a.adapter import A2ARequestHandler


class _GoneSocket(io.RawIOBase):
    def __init__(self, exc):
        self.exc = exc

    def writable(self):
        return True

    def write(self, b):
        raise self.exc


@pytest.mark.parametrize("exc", [BrokenPipeError(32, "Broken pipe"), ConnectionResetError(104, "reset")])
def test_json_reply_to_closed_client_is_logged_not_raised(exc, caplog):
    handler = A2ARequestHandler.__new__(A2ARequestHandler)
    handler.wfile = _GoneSocket(exc)
    handler.request_version = "HTTP/1.1"
    handler.requestline = "POST / HTTP/1.1"
    handler.command = "POST"
    handler.client_address = ("127.0.0.1", 50000)

    with caplog.at_level(logging.INFO, logger="plugins.platforms.a2a.adapter"):
        handler._json(200, {"jsonrpc": "2.0", "id": 1, "result": {}})

    assert "client disconnected" in caplog.text
