"""A cron delivery fails on both lanes; then the adapter reconnects and the runner's reconnect sweep
replays the ledger rows. Expected: the payload is sent exactly once.

Real: cron.scheduler_delivery._deliver_result (both lanes), the delivery ledger,
GatewayRunner._redeliver_failed_obligations_for_platform (sweep, resume-flag clear, send, mark).
Faked: the platform HTTP send of the standalone lane (raises ConnectError), the gateway config,
the ledger location, the adapters, the session store, and the clock passed to the sweep (one hour
ahead, so rows are past their retry deadline).
"""
import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest


@pytest.fixture
def env(tmp_path, monkeypatch):
    from gateway import delivery_ledger as dl
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from persistence_assembly import profile_scope
    import cron.scheduler_delivery as sd
    import gateway.outbound.send as outbound

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "ledger").mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=tmp_path / "ledger"))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "111")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok")
    cfg = GatewayConfig()
    cfg.platforms[Platform.TELEGRAM] = PlatformConfig(enabled=True, token="tok")
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda *a, **k: cfg)
    monkeypatch.setattr(sd, "_maybe_mirror_cron_delivery", lambda *a, **k: None)

    async def network_down(*a, **k):
        raise httpx.ConnectError("Network is unreachable")

    monkeypatch.setattr(outbound, "_send_to_platform", network_down)
    real_sweep = dl.sweep_failed_for_runtime
    monkeypatch.setattr(dl, "sweep_failed_for_runtime",
                        lambda platform, now=None, **kw: real_sweep(platform, now=time.time() + 3600, **kw))
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    yield sd, dl, loop
    loop.call_soon_threadsafe(loop.stop)


class _Reconnecting:
    """Still in runner.adapters while the bot client rebuilds."""
    _owner_profile = None
    is_relay = False

    def __init__(self):
        from gateway.config import Platform
        self.platform = Platform.TELEGRAM

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        from gateway.platforms.base import SendResult
        return SendResult(success=False, error="Not connected", retryable=True)


@pytest.mark.parametrize("adapter_in_dict", [False, True], ids=["adapter-popped", "not-connected"])
def test_reconnect_sweep_sends(env, adapter_in_dict):
    sd, dl, loop = env
    from gateway.config import Platform
    from gateway.run import GatewayRunner

    adapters = {Platform.TELEGRAM: _Reconnecting()} if adapter_in_dict else {}
    job = {"id": "job-1", "name": "job-1", "deliver": "telegram", "wrap_response": False}
    assert sd._deliver_result(job, "the report", adapters=adapters, loop=loop)

    sent = []

    async def send(*, chat_id, content, metadata=None):  # the reconnected adapter
        sent.append(content)
        return SimpleNamespace(success=True, error=None)

    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: SimpleNamespace(send=send)}
    runner._profile_adapters = {}
    runner.session_store = None
    runner._async_session_store = MagicMock(_store=None, clear_resume_pending=AsyncMock())
    runner._arm_flood_timers_for_waiting_rows = AsyncMock()

    redelivered = asyncio.run(runner._redeliver_failed_obligations_for_platform(Platform.TELEGRAM))
    print(f"\nredelivered={redelivered} sends={sent}")
    assert redelivered == len(sent)
    assert sum(s.endswith("the report") for s in sent) == 1   # the payload reaches the chat once
