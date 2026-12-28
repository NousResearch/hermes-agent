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
from gateway.session_execution import ready_to_build_agent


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


def test_a_turn_during_the_warmup_waits_for_it_and_stop_ends_that_wait(monkeypatch):
    """The gateway is attachable before the warm-up ends, and a Desktop, CLI or API turn never passes
    the inbound gate: its agent is still built on warm machinery, unless the turn is stopped first."""
    release = threading.Event()
    order: list[str] = []

    def warm() -> int:
        release.wait(30)
        order.append("warm")
        return 1

    monkeypatch.setattr(gateway_run, "_warm_turn_machinery_sync", warm)
    monkeypatch.setattr(process_bootstrap, "warm_openai_sdk", lambda: None)

    async def drive() -> None:
        runner = _Runner()
        runner._start_startup_warmup()
        authority = types.SimpleNamespace(pending_stops={"stopped": 1})

        def build(session: str) -> bool:
            context = types.SimpleNamespace(_run_still_current=lambda: True, _status_callback_sync=None)
            turn = types.SimpleNamespace(_ctx=context, _runner=runner, _approval_owner=(authority, session, 1))
            ready = ready_to_build_agent(turn)
            order.append(f"{session} {ready}")
            return ready

        waiting = asyncio.create_task(asyncio.to_thread(build, "waiting"))
        assert await asyncio.wait_for(asyncio.to_thread(build, "stopped"), timeout=10) is False
        release.set()
        assert await asyncio.wait_for(waiting, timeout=10) is True
        await asyncio.wait_for(runner._startup_warmup_task, timeout=10)

    try:
        asyncio.run(drive())
    finally:
        release.set()
    assert order == ["stopped False", "warm", "waiting True"]
