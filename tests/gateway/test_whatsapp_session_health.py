"""#163178: a bridge whose Signal sessions stopped decrypting must not keep the platform reading "connected".

Every /messages poll carries the bridge's current ``session_health`` state, which turns ``failing`` when
decrypt failures pile up with no successful decrypt (``scripts/whatsapp-bridge/session_health.js``). The adapter publishes that as a degraded
platform with the re-pair hint, never dispatches it as a message, and returns to connected on recovery.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import status
from gateway.config import Platform, PlatformConfig


class _Resp:
    def __init__(self, payload):
        self.status, self._payload = 200, payload

    async def json(self):
        return self._payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


async def _poll_once(adapter, batch):
    adapter._bridge_req = lambda method, path, timeout, **kwargs: _Resp(batch)
    # One poll, then the loop's next exit check ends it; the adapter stays running throughout, as in the gateway.
    adapter._check_managed_bridge_exit = AsyncMock(side_effect=[None, "stop"])
    await asyncio.wait_for(adapter._poll_messages(), timeout=10)
    assert status.flush_runtime_status(timeout=2.0)
    return status.read_runtime_status()["platforms"]["whatsapp"]


@pytest.mark.asyncio
async def test_decrypt_failure_event_degrades_the_platform_until_a_decrypt_succeeds(tmp_path, monkeypatch):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={}))
    adapter._http_session = object()
    adapter._build_message_event = AsyncMock(return_value=None)
    adapter._mark_connected()

    failing = {"event": "session_health", "state": "failing", "failedMessages": 5, "threshold": 5,
               "lastError": "Bad MAC", "lastFailureAt": 1764700000000, "lastSuccessAt": None,
               "hint": "Re-pair from the dashboard or run `hermes whatsapp`."}
    degraded = await _poll_once(adapter, [failing])
    assert degraded["state"] == "retrying"
    assert degraded["error_code"] == "whatsapp_session_desync"
    assert "Bad MAC" in degraded["error_message"] and "hermes whatsapp" in degraded["error_message"]

    recovered = await _poll_once(adapter, [{**failing, "state": "ok", "failedMessages": 0, "hint": ""}])
    assert recovered["state"] == "connected"
    assert recovered["error_code"] is None and recovered["error_message"] is None
    adapter._build_message_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_health_in_a_poll_applies_even_when_an_earlier_message_handler_raises(tmp_path, monkeypatch, caplog):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={}))
    adapter._http_session = object()
    adapter._build_message_event = AsyncMock(side_effect=RuntimeError("handler bug"))
    adapter._mark_connected()

    failing = {"event": "session_health", "state": "failing", "failedMessages": 5, "threshold": 5, "lastError": "Bad MAC"}
    inbound = {"messageId": "M1", "chatId": "15550002222@s.whatsapp.net", "body": "hi"}
    degraded = await _poll_once(adapter, [inbound, failing])
    adapter._build_message_event.assert_awaited_once()
    assert degraded["state"] == "retrying" and degraded["error_code"] == "whatsapp_session_desync"

    # The bridge repeats the state on every poll; a repeat neither clears it nor logs the error again.
    caplog.clear()
    assert (await _poll_once(adapter, [failing]))["state"] == "retrying"
    assert not [r for r in caplog.records if "cannot decrypt" in r.getMessage()]


@pytest.mark.asyncio
async def test_lost_group_messages_warn_once_without_degrading_the_platform(tmp_path, monkeypatch, caplog):
    """#176492: one member's missing group key is logged, but re-pairing is not the remedy."""
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={}))
    adapter._http_session = object()
    adapter._mark_connected()

    def health(unrecovered, senders):
        return {"event": "session_health", "state": "ok", "failedMessages": 0,
                "groupKeys": {"unrecovered": unrecovered, "senders": senders, "lastFailureAt": 1764700000000}}

    def warnings():
        return [r for r in caplog.records if "group sender key" in r.getMessage()]

    assert (await _poll_once(adapter, [health(3, 1)]))["state"] == "connected"
    await _poll_once(adapter, [health(4, 1)])  # the same member losing another message is not a new warning
    assert len(warnings()) == 1
    await _poll_once(adapter, [health(5, 2)])
    assert len(warnings()) == 2
    await _poll_once(adapter, [health(0, 0)])
    await _poll_once(adapter, [health(1, 1)])
    assert len(warnings()) == 3


@pytest.mark.asyncio
async def test_adopted_desynced_bridge_stays_degraded_through_the_gateways_connect_stamp(tmp_path, monkeypatch):
    """The failure event is sent once; a bridge already failing when the adapter adopts it reports that only
    on /health, and the gateway's own "connected" stamp after connect() must not erase it."""
    from gateway.run import GatewayRunner
    from plugins.platforms.whatsapp import adapter as wa
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    adapter = wa.WhatsAppAdapter(PlatformConfig(enabled=True, extra={}))
    bridge = Path(adapter._bridge_script)
    health = {"status": "connected", "healthy": False, "scriptHash": wa._bridge_source_hash(bridge),
              "sendReadReceipts": adapter._send_read_receipts,
              "decrypt": {"state": "failing", "failedMessages": 7, "threshold": 5, "lastError": "Bad MAC"}}
    monkeypatch.setattr(adapter, "_probe_bridge_health", AsyncMock(return_value=(True, health)))
    monkeypatch.setattr(adapter, "_adopted_config_matches", lambda: True)
    monkeypatch.setattr(adapter, "_attach_to_bridge", lambda process: None)
    monkeypatch.setattr(adapter, "_wire_plugin_handlers", lambda process: None)
    assert await adapter._reuse_running_bridge(bridge)

    runner = object.__new__(GatewayRunner)
    runner.adapters, runner._failed_platforms = {}, {Platform.WHATSAPP: {}}
    runner.delivery_router = SimpleNamespace(adapters={})
    for name in ("_sync_voice_mode_state_to_adapter", "_bind_voice_input_callback",
                 "_schedule_restart_notice_replay", "_schedule_resume_pending_sessions"):
        setattr(runner, name, MagicMock())
    runner._redeliver_failed_obligations_for_platform = AsyncMock()
    await runner._install_reconnected_adapter(Platform.WHATSAPP, adapter)

    assert status.flush_runtime_status(timeout=2.0)
    published = status.read_runtime_status()["platforms"]["whatsapp"]
    assert published["state"] == "retrying"
    assert published["error_code"] == "whatsapp_session_desync"
    assert "7 failed" in published["error_message"] and "hermes whatsapp" in published["error_message"]
