"""Telegram construction must preserve the route selected by the shared proxy resolver."""
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram import adapter as tg, standalone, telegram_network

PROXY = "http://127.0.0.1:9999"


@pytest.mark.parametrize("bypass", [False, True])
def test_gateway_proxy_decision_precedes_discovery(monkeypatch, bypass):
    monkeypatch.setattr("gateway.platforms.base._detect_macos_system_proxy", lambda: None)
    monkeypatch.setenv("NO_PROXY", "api.telegram.org" if bypass else "")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("HERMES_TELEGRAM_DISABLE_FALLBACK_IPS", raising=False)
    target = tg.TelegramAdapter(PlatformConfig(enabled=True, token="synthetic", extra={"proxy_url": PROXY}))
    monkeypatch.setattr(target, "_fallback_ips", list)
    discover = Mock(return_value=object())
    monkeypatch.setattr(tg, "discover_fallback_ips", discover)
    monkeypatch.setattr(tg, "_await_with_thread_deadline", AsyncMock(return_value=["192.0.2.1"]))
    build = Mock(return_value=(object(), object()))
    monkeypatch.setattr(tg, "build_ptb_requests", build)
    monkeypatch.setattr(target, "_instrument_polling_request", lambda req: req)
    asyncio.run(target._build_ptb_requests())
    assert discover.call_count == int(bypass)
    assert build.call_args.kwargs["proxy_url"] == (None if bypass else PROXY)


def test_standalone_never_uses_default_bot_after_selected_proxy_fails(monkeypatch):
    bot = Mock()
    monkeypatch.setitem(sys.modules, "telegram", SimpleNamespace(Bot=bot))
    monkeypatch.setitem(sys.modules, "telegram.request", SimpleNamespace(HTTPXRequest=object()))
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(telegram_network, "build_ptb_requests", Mock(side_effect=RuntimeError("synthetic")))
    with pytest.raises(RuntimeError, match="proxy transport unavailable"):
        standalone._telegram_bot("synthetic", {"proxy_url": PROXY})
    bot.assert_not_called()
