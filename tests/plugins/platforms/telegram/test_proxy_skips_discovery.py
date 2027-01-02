"""Fallback-IP discovery asks public DNS-over-HTTPS servers without going through ``TELEGRAM_PROXY`` or
``proxy_url``. A proxied client uses no fallback IP, so with a proxy selected the lookup is not made."""

import asyncio

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram import adapter as tg
from plugins.platforms.telegram.telegram_network import SEED_FALLBACK_IPS

PROXY = "http://127.0.0.1:9999"


@pytest.mark.parametrize("source", ["TELEGRAM_PROXY", "HTTPS_PROXY", "config"])
@pytest.mark.parametrize("no_proxy, proxied", [
    ("", True), ("internal.example", True), ("api.telegram.org", False), (SEED_FALLBACK_IPS[0], False)])
def test_discovery_runs_only_when_no_proxy_is_selected(monkeypatch, source, no_proxy, proxied):
    for name in ("HERMES_TELEGRAM_DISABLE_FALLBACK_IPS", "TELEGRAM_FALLBACK_IPS", "TELEGRAM_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", no_proxy)
    extra = {"proxy_url": PROXY} if source == "config" else {}
    if source != "config":
        monkeypatch.setenv(source, PROXY)
    lookups, built = [], {}

    async def discover(*_args):
        lookups.append(1)
        return ["192.0.2.1"]

    def build(_request_cls, **kwargs):
        built.update(kwargs)
        return object(), object()
    monkeypatch.setattr(tg, "discover_fallback_ips", discover)
    monkeypatch.setattr(tg, "build_ptb_requests", build)
    adapter = tg.TelegramAdapter(PlatformConfig(enabled=True, token="123456:TOKEN", extra=extra))
    monkeypatch.setattr(adapter, "_instrument_polling_request", lambda request: request)

    asyncio.run(adapter._build_ptb_requests())

    assert built["proxy_url"] == (PROXY if proxied else None)
    assert lookups == ([] if proxied else [1])
    assert built["fallback_ips"] == ([] if proxied else ["192.0.2.1"])
