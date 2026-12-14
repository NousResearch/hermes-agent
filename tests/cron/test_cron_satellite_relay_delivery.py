"""Satellite cron delivery uses the shared Relay without borrowing unrouted native bots."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock

import hermes_yaml as yaml
import pytest

from cron import delivery_queue
from cron.scheduler import _deliver_result
from cron.scheduler_provider import _profile_cron_scope, profile_delivery_adapters
from gateway.config import Platform

CHAT = "5550001111"
TELEGRAM = f"telegram:{CHAT}"


@pytest.fixture
def gateway_loop():
    loop = asyncio.new_event_loop()
    started = threading.Event()
    loop.call_soon(started.set)
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        assert started.wait(timeout=10), "gateway loop did not start"
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        assert not thread.is_alive()
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()


@pytest.fixture
def satellite(tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "fitness"
    (home / "cron").mkdir(parents=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: tmp_path)
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://connector.example/relay")
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "telegram")
    for var in ("TELEGRAM_BOT_TOKEN", "DISCORD_BOT_TOKEN", "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS"):
        monkeypatch.delenv(var, raising=False)
    standalone = AsyncMock(return_value={"success": False, "error": "unexpected standalone send"})
    monkeypatch.setattr("gateway.outbound.send._send_to_platform", standalone)
    (tmp_path / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n", encoding="utf-8")
    yield home
    standalone.assert_not_awaited()


@pytest.fixture
def relay():
    return SimpleNamespace(
        fronts_platform=lambda p: p == Platform.TELEGRAM,
        send_for_platform=AsyncMock(return_value={"success": True, "message_id": "relay"}),
    )


def _native():
    return SimpleNamespace(send=AsyncMock(return_value={"success": True, "message_id": "native"}))


def _job(target):
    return {"id": "brief", "deliver": target, "wrap_response": False}


def _deliver(home, loop, primary, target=TELEGRAM, own=None):
    with _profile_cron_scope(home):
        adapters = profile_delivery_adapters(
            "fitness", adapters=primary, default_profile="default",
            profile_adapters={"fitness": own or {}}, profile_bot_platforms={"fitness": set(own or {})},
        )
        return _deliver_result(_job(target), "hello", adapters=adapters, loop=loop)


def test_no_routes_uses_relay_not_primary_bot(satellite, gateway_loop, relay):
    native = _native()
    primary = {Platform.RELAY: relay, Platform.TELEGRAM: native}
    assert _deliver(satellite, gateway_loop, primary) is None
    relay.send_for_platform.assert_awaited_once_with(Platform.TELEGRAM, CHAT, "hello", metadata=ANY)
    native.send.assert_not_awaited()


def test_satellite_can_disable_relay(satellite, gateway_loop, relay):
    (satellite / "config.yaml").write_text("platforms:\n  relay:\n    enabled: false\n", encoding="utf-8")
    assert _deliver(satellite, gateway_loop, {Platform.RELAY: relay})
    relay.send_for_platform.assert_not_awaited()


def test_exact_native_route_wins(satellite, gateway_loop, relay, tmp_path):
    route = {"name": "fit", "platform": "telegram", "chat_id": CHAT, "profile": "fitness"}
    config = {"gateway": {"multiplex_profiles": True, "profile_routes": [route]}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    native = _native()
    assert _deliver(satellite, gateway_loop, {Platform.RELAY: relay, Platform.TELEGRAM: native}) is None
    native.send.assert_awaited_once_with(CHAT, "hello", metadata=ANY)
    relay.send_for_platform.assert_not_awaited()


def test_unfronted_platform_fails_closed(satellite, gateway_loop, relay):
    assert _deliver(satellite, gateway_loop, {Platform.RELAY: relay}, "discord:123")
    relay.send_for_platform.assert_not_awaited()


def test_own_discord_bot_and_shared_telegram_relay(satellite, gateway_loop, relay):
    native = _native()
    error = _deliver(satellite, gateway_loop, {Platform.RELAY: relay},
                     f"discord:123,{TELEGRAM}", own={Platform.DISCORD: native})
    assert error is None
    native.send.assert_awaited_once_with("123", "hello", metadata=ANY)
    relay.send_for_platform.assert_awaited_once_with(Platform.TELEGRAM, CHAT, "hello", metadata=ANY)


def test_restart_safe_drain_uses_relay(satellite, gateway_loop, relay, monkeypatch):
    from gateway import run

    with _profile_cron_scope(satellite):
        delivery_queue.enqueue("exec-1", _job(TELEGRAM), "hello")
    runner = SimpleNamespace(_profile_adapters={"fitness": {}})
    monkeypatch.setattr(run, "_handoff_watch_scopes", lambda _: [("fitness", satellite)])
    run._drain_restart_safe_cron_deliveries({Platform.RELAY: relay}, gateway_loop, runner)
    with _profile_cron_scope(satellite):
        row = delivery_queue.get_status("exec-1")
        assert row and row["status"] == "delivered", row
    relay.send_for_platform.assert_awaited_once_with(Platform.TELEGRAM, CHAT, "hello", metadata=ANY)
