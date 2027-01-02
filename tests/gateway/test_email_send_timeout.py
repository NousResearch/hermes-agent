"""The SMTP delivery timeout must not extend connection probes or login."""

import socket
from unittest.mock import MagicMock

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("timeout", [45.5, "45.5", None, 0, -2, True, "bad", float("inf")])
async def test_smtp_send_timeout(monkeypatch, standalone, timeout):
    from gateway.config import PlatformConfig
    from plugins.platforms.email import adapter

    monkeypatch.setenv("EMAIL_ADDRESS", "sender@example.test")
    monkeypatch.setenv("EMAIL_PASSWORD", "test")
    monkeypatch.setenv("EMAIL_SMTP_HOST", "smtp.example.test")
    extra = {} if timeout is None else {"smtp_send_timeout": timeout}
    config = PlatformConfig(enabled=True, extra=extra)

    original = None if standalone else 30
    with socket.socket() as sock:
        sock.settimeout(original)
        server = MagicMock(sock=sock)
        observed = []
        server.login.side_effect = lambda *_: observed.append(("login", sock.gettimeout()))
        server.send_message.side_effect = lambda _: observed.append(("send", sock.gettimeout()))
        server.quit.side_effect = lambda: observed.append(("quit", sock.gettimeout()))
        monkeypatch.setattr(adapter, "_open_smtp", lambda *args, **kwargs: server)

        if standalone:
            result = await adapter._standalone_send(config, "recipient@example.test", "Hello")
            assert result["success"]
        else:
            adapter.EmailAdapter(config)._send_email("recipient@example.test", "Hello")

        expected = 45.5 if timeout in (45.5, "45.5") else original
        assert observed == [("login", original), ("send", expected), ("quit", original)]
