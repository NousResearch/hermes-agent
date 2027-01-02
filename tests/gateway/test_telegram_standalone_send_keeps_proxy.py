"""A one-shot Telegram send (``hermes send``, the ``send_message`` tool, cron delivery without a
gateway) never leaves without the proxy that was selected for it: when the client cannot be built
on that proxy, the send fails and names the proxy without its credentials. Without a proxy, a
failed build still falls back to PTB's default client."""

import asyncio
import logging
import sys
from unittest.mock import MagicMock

import pytest

from gateway.platforms._shared import NONE, delivery_state
from plugins.platforms.telegram import standalone

SECRET = "pw-TEST-9f3k"
_PROXY_ENV = ("TELEGRAM_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy",
              "NO_PROXY", "no_proxy")


@pytest.fixture
def bots(monkeypatch):
    """Every ``telegram.Bot(...)`` the sender builds, with no proxy in the environment."""
    import telegram
    import telegram.request

    for name in _PROXY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("gateway.platforms.base._detect_macos_system_proxy", lambda: None)
    built: list = []
    monkeypatch.setattr(sys.modules["telegram"], "Bot", lambda **kw: built.append(kw) or MagicMock())
    return built


# A scheme the HTTP library has no transport for, and a mistyped one: the real client refuses both.
@pytest.mark.parametrize("env, extra", [
    ({"TELEGRAM_PROXY": f"socks4://bob:{SECRET}@127.0.0.1:1"}, {}),
    ({}, {"proxy_url": f"htp://bob:{SECRET}@127.0.0.1:1"}),
    ({"HTTPS_PROXY": f"socks4://bob:{SECRET}@127.0.0.1:1"}, {}),
], ids=["TELEGRAM_PROXY", "proxy_url", "HTTPS_PROXY"])
def test_send_fails_when_the_selected_proxy_cannot_be_used(monkeypatch, caplog, bots, env, extra):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with caplog.at_level(logging.DEBUG, logger=standalone.logger.name):
        result = asyncio.run(standalone._send_telegram("123456:tok-TEST", "42", "hello", extra=extra))
    assert bots == [], "no client may be built that does not use the proxy"
    assert "success" not in result
    assert "proxy cannot be used" in result["error"]
    assert delivery_state(result) == NONE and result["retryable"] is True  # cron may replay it once corrected
    assert "://127.0.0.1:1" in result["error"]  # the operator learns which proxy
    assert SECRET not in str(result)
    assert SECRET not in "\n".join(record.getMessage() for record in caplog.records)


def test_build_failure_without_a_proxy_still_uses_the_default_client(monkeypatch, bots):
    import telegram.request

    def refuse(**_kw):
        raise RuntimeError("no custom request here")

    monkeypatch.setattr(sys.modules["telegram.request"], "HTTPXRequest", refuse)
    standalone._telegram_bot("123456:tok-TEST")
    assert len(bots) == 1 and "request" not in bots[0]
