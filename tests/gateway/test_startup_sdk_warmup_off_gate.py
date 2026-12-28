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
from tests.waiting import async_wait_until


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


def test_a_platform_edit_during_the_warmup_is_applied_before_the_next_rescan(tmp_path, monkeypatch):
    """The platform watch starts at READY, before the warm-up ends: an edit landing between its first
    look and that end is applied right away, not a whole rescan interval later."""
    from gateway.config import load_gateway_config
    from gateway.run import GatewayRunner

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("platforms: {}\n", encoding="utf-8")
    release = threading.Event()
    monkeypatch.setattr(gateway_run, "_warm_turn_machinery_sync", lambda: release.wait(30))
    monkeypatch.setattr(process_bootstrap, "warm_openai_sdk", lambda: None)
    runner = GatewayRunner(load_gateway_config())
    looks: list[str] = []
    applied: list[str] = []
    look = runner._reconcile_primary_platforms_if_changed

    async def _look(reason: str = "watcher") -> None:
        await look(reason)
        looks.append(reason)

    async def _apply(profile, *, reason):
        applied.append((tmp_path / ".env").read_text(encoding="utf-8"))

    monkeypatch.setattr(runner, "_reconcile_primary_platforms_if_changed", _look)
    monkeypatch.setattr(runner, "reconcile_profile_platforms", _apply)

    async def drive() -> None:
        await runner._note_boot_platform_signature()
        runner._start_startup_warmup()
        runner._running = True
        watch = asyncio.create_task(runner._profile_reconcile_watcher(interval=3600))
        await async_wait_until(lambda: looks, what="the watch's first look")
        assert applied == []
        (tmp_path / ".env").write_text("WEBHOOK_ENABLED=true\n", encoding="utf-8")
        release.set()
        await async_wait_until(lambda: applied, what="the edit made during the warm-up to be applied")
        watch.cancel()

    try:
        asyncio.run(drive())
    finally:
        release.set()
    assert applied[0] == "WEBHOOK_ENABLED=true\n"
