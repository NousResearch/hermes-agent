"""#163178: a bridge whose Signal sessions stopped decrypting must not keep the platform reading "connected".

The bridge queues a ``session_health`` event on the /messages poll when decrypt failures pile up with no
successful decrypt (``scripts/whatsapp-bridge/session_health.js``). The adapter publishes that as a degraded
platform with the re-pair hint, never dispatches it as a message, and returns to connected on recovery.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from gateway import status
from gateway.config import PlatformConfig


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
