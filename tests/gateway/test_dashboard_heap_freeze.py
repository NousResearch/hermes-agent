"""What the dashboard mount loads after the boot freeze leaves the garbage collector's full scan too: scanning
its routes and models stopped every thread of the gateway for 100-190 ms in the middle of a user's turn."""
import asyncio
import gc
import types
import weakref
from typing import Any

import pytest

from gateway import run_api
from hermes_cli import mem_trim


class _Ctx(types.SimpleNamespace):
    """A turn context that can be weakly referenced."""


def _gateway_turn():
    from gateway.run_turn_runner import TurnRunner
    ctx: Any = _Ctx(source=None)
    runner: Any = None
    ctx.turn = TurnRunner(runner, ctx)
    return ctx


def _agent():
    from run_agent import AIAgent
    agent: Any = AIAgent()
    agent.status_callback = lambda *args: agent
    return agent


@pytest.mark.parametrize("started", [None, _gateway_turn, _agent])
def test_dashboard_heap_leaves_the_full_collection_unless_an_agent_is_being_built(monkeypatch, started):
    """The first message can arrive while the dashboard loads. Its turn and agent refer to each other, so freezing
    them would keep both, and the chat's history, for the life of the gateway."""
    monkeypatch.setattr(mem_trim, "_config_settings", lambda: (True, 60.0, 10, 50.0))
    monkeypatch.setattr(mem_trim, "_agent_building_began", False, raising=False)
    monkeypatch.setattr("agent.agent_init.init_agent", lambda self, **kwargs: None)
    runner = types.SimpleNamespace()
    mount = run_api.GatewayDashboardMount(runner, types.SimpleNamespace())
    runner.session_api = types.SimpleNamespace(app=mount)
    dashboard: list = []
    live: list = []

    async def ensure():
        dashboard.append([object()])
        if started is not None:
            live.append(started())

    monkeypatch.setattr(mount, "ensure", ensure)

    async def ready():
        run_api.warm_gateway_dashboard(runner)
        await runner._gateway_dashboard_warmup

    already_frozen = gc.get_freeze_count()  # the forked test runner freezes its own import heap
    try:
        asyncio.run(ready())
        scanned = any(found is dashboard[0] for found in gc.get_objects())
        assert scanned is (started is not None)
        if started is not None:
            gone = weakref.ref(live.pop())
            gc.collect()
            assert gone() is None, "the closed turn stayed in memory"
    finally:
        if not already_frozen:
            gc.unfreeze()
