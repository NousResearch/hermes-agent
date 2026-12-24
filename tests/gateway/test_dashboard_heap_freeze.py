"""What the dashboard mount loads after the boot freeze leaves the garbage collector's full scan too: scanning
its routes and models stopped every thread of the gateway for 100-190 ms in the middle of a user's turn."""
import asyncio
import gc
import types

import pytest

from agent.review_idle_queue import QUEUE
from gateway import run_api


@pytest.mark.parametrize("turn_ran", [False, True])
def test_dashboard_heap_leaves_the_full_collection_unless_a_turn_already_ran(monkeypatch, turn_ran):
    from hermes_cli import mem_trim

    monkeypatch.setattr(mem_trim, "_config_settings", lambda: (True, 60.0, 10, 50.0))
    monkeypatch.setattr(QUEUE, "_live_turns", 0)
    monkeypatch.setattr(QUEUE, "_quiet_since", 1.0 if turn_ran else None)
    runner = types.SimpleNamespace()
    mount = run_api.GatewayDashboardMount(runner, types.SimpleNamespace())
    runner.session_api = types.SimpleNamespace(app=mount)
    dashboard: list = []

    async def ensure():
        dashboard.append([object()])

    monkeypatch.setattr(mount, "ensure", ensure)

    async def ready():
        run_api.warm_gateway_dashboard(runner)
        await runner._gateway_dashboard_warmup

    already_frozen = gc.get_freeze_count()  # the forked test runner freezes its own import heap
    try:
        asyncio.run(ready())
        scanned = any(found is dashboard[0] for found in gc.get_objects())
        assert scanned is turn_ran  # an agent of that turn could be frozen with its cycles, so nothing is
    finally:
        if not already_frozen:
            gc.unfreeze()
