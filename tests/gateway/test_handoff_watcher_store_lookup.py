"""The persistence property itself can block before any store verb is awaited."""

import asyncio
import threading
from contextvars import ContextVar
from types import SimpleNamespace

import pytest

from gateway import run
from persistence.core import context


# TEST CONDITION: canonicalizing the active home stalls during both reclaim and polling.
@pytest.mark.asyncio
async def test_handoff_heartbeat_during_store_lookup(monkeypatch, tmp_path):
    loop = asyncio.get_running_loop()
    home = ContextVar("home")
    home.set(tmp_path)
    canonical_dir = context._canonical_dir
    pulses = []
    calls = []

    def slow_dir(path):
        pulse = threading.Event()
        loop.call_soon_threadsafe(pulse.set)
        # A loop-thread lookup cannot service this heartbeat until the wait expires.
        pulses.append(pulse.wait(1))
        return canonical_dir(path)

    class Runner:
        _running = True

        @property
        def persistence(self):
            scope = context.ProfileScope(home.get(), "default")
            assert scope.profile_dir == tmp_path.resolve()
            return SimpleNamespace(aio=SimpleNamespace(coordination=self))

        async def reclaim_stale_running_handoffs(self, **kwargs):
            calls.append("reclaim")
            return []

        async def list_pending_handoffs(self):
            calls.append("poll")
            return []

    runner = Runner()

    async def skip_delay(seconds):
        if seconds == 0:
            runner._running = False

    monkeypatch.setattr(context, "_canonical_dir", slow_dir)
    monkeypatch.setattr(run, "_handoff_watch_scopes", lambda _: [(None, None)])
    monkeypatch.setattr(asyncio, "sleep", skip_delay)
    await run.GatewayRunner._handoff_watcher(runner, interval=0)
    assert calls == ["reclaim", "poll"]
    assert pulses == [True, True]
