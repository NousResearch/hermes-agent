"""A JSON reply to a caller that already hung up is dropped quietly, not raised out of the handler."""

import io
import logging

import pytest

from plugins.platforms.a2a.adapter import A2ARequestHandler


class _GoneSocket(io.RawIOBase):
    """Accepts ``ok_writes`` writes, then fails every write with ``exc``."""

    def __init__(self, exc, ok_writes):
        self.exc = exc
        self.ok_writes = ok_writes
        self.written = []

    def writable(self):
        return True

    def write(self, b):
        if len(self.written) >= self.ok_writes:
            raise self.exc
        self.written.append(bytes(b))
        return len(b)


# ok_writes=0 fails on the header flush in end_headers, ok_writes=1 on the body write itself.
@pytest.mark.parametrize("ok_writes", [0, 1], ids=["headers", "body"])
@pytest.mark.parametrize("exc", [BrokenPipeError(32, "Broken pipe"), ConnectionResetError(104, "reset")])
def test_json_reply_to_closed_client_is_logged_not_raised(exc, ok_writes, caplog):
    handler = A2ARequestHandler.__new__(A2ARequestHandler)
    handler.wfile = sock = _GoneSocket(exc, ok_writes)
    handler.request_version = "HTTP/1.1"
    handler.requestline = "POST / HTTP/1.1"
    handler.command = "POST"
    handler.client_address = ("127.0.0.1", 50000)

    with caplog.at_level(logging.INFO, logger="plugins.platforms.a2a.adapter"):
        handler._json(200, {"jsonrpc": "2.0", "id": 1, "result": {}})

    assert len(sock.written) == ok_writes
    assert "client disconnected" in caplog.text
