"""The OpenAI SDK warm-up never holds the inbound readiness gate.

The SDK warm-up is speculative (it saves the first chat ~2 s), so it runs after the required boot
probes as its own retained background task: the gate the boot awaits opens while it is still pending.
"""
from __future__ import annotations

import asyncio
import threading
import types

from agent import process_bootstrap
from gateway import run as gateway_run
from gateway.run_startup import GatewayStartupMixin


class _Runner(GatewayStartupMixin):
    def __init__(self):
        self.config = types.SimpleNamespace(multiplex_profiles=False)


def test_readiness_gate_opens_while_sdk_warmup_is_pending(monkeypatch):
    order: list[str] = []
    release = threading.Event()

    def required() -> int:
        order.append("required")
        return 1

    def sdk() -> None:
        order.append("sdk")
        release.wait(30)

    monkeypatch.setattr(gateway_run, "_warm_turn_machinery_sync", required)
    monkeypatch.setattr(process_bootstrap, "warm_openai_sdk", sdk)

    async def drive() -> None:
        runner = _Runner()
        runner._start_startup_warmup()
        await asyncio.wait_for(runner._await_startup_warmup(), timeout=10)
        sdk_task = runner._sdk_warmup_task
        assert not sdk_task.done(), "the gate waited for the SDK warm-up"
        release.set()
        await asyncio.wait_for(sdk_task, timeout=10)

    try:
        asyncio.run(drive())
    finally:
        release.set()
    assert order == ["required", "sdk"]


def test_objects_the_warmup_allocates_are_out_of_the_collectors_reach(monkeypatch):
    """The boot heap is frozen while the warm-up still imports; what it adds must end up frozen too, or the first
    automatic full collection walks it with the GIL held in the middle of a turn."""
    import gc

    from hermes_cli import mem_trim

    kept: list[list] = []
    monkeypatch.setattr(gateway_run, "_warm_turn_machinery_sync", lambda: 1)
    monkeypatch.setattr(process_bootstrap, "warm_openai_sdk", lambda: kept.append(["from the warm-up"]))
    monkeypatch.setattr(mem_trim, "_config_settings", lambda: (True, 60.0, 1, 0.0))

    async def drive() -> None:
        runner = _Runner()
        runner._start_startup_warmup()
        await asyncio.wait_for(runner._await_startup_warmup(), timeout=10)
        await asyncio.wait_for(runner._sdk_warmup_task, timeout=30)

    try:
        asyncio.run(drive())
        assert kept and not any(obj is kept[0] for obj in gc.get_objects())
    finally:
        gc.unfreeze()
