"""Startup and inbound work that waits on disk or a store lock never runs on the gateway event loop.

The liveness watchdog kills a gateway whose loop misses three probes (exit 75), so each of these
used to turn a slow disk or a long store-lock holder into a restart that drops every live session
(#153063).
"""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from gateway.run_inbound import GatewayInboundMixin
from gateway.run_startup import GatewayStartupMixin
from gateway.session_authority import SessionAuthority


@pytest.mark.asyncio
async def test_startup_process_checkpoint_recovery_runs_off_the_event_loop(tmp_path, monkeypatch):
    loop_thread = threading.get_ident()
    seen = []

    def recover():
        seen.append(threading.get_ident())
        return 0
    monkeypatch.setattr("terminal_backends.process_registry.process_registry.recover_from_checkpoint", recover)
    monkeypatch.setattr("agent.subagents.background.restore_undelivered_completions", lambda queue: None)
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", MagicMock)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    runner = MagicMock()
    runner.config = SimpleNamespace(multiplex_profiles=False)
    runner._recover_unclean_sessions = AsyncMock(return_value=(0, 0))
    runner._suspend_stuck_loop_sessions.return_value = 0
    for name in ("_recover_process_checkpoints", "_recover_secondary_process_checkpoints"):
        if hasattr(GatewayStartupMixin, name):
            setattr(runner, name, getattr(GatewayStartupMixin, name).__get__(runner))

    await GatewayStartupMixin._start_recover_previous_run(runner)

    assert seen, "startup never replayed the process checkpoint"
    assert loop_thread not in seen, "the process checkpoint was read on the event loop"


@pytest.mark.asyncio
@pytest.mark.parametrize("reclaimed", [False, True], ids=["same_turn", "reclaimed_during_check"])
async def test_reaped_session_check_keeps_the_loop_running_behind_a_store_lock_holder(reclaimed):
    """The FIFO's reaped-slot check waits on ``SessionStore._lock``; a structural save holding it
    must not stop the loop. Once the lock frees, the reaped slot is evicted, unless a new turn
    claimed the slot meanwhile (same pending sentinel, newer run generation)."""
    store_lock, holding, release = threading.Lock(), threading.Event(), threading.Event()

    def holder():
        with store_lock:
            holding.set()
            release.wait(3)
    threading.Thread(target=holder, daemon=True).start()
    assert holding.wait(5)

    def peek_session_id(key):
        with store_lock:
            return "sid-reaped"
    agent = object()
    state = SimpleNamespace(turn=SimpleNamespace(agent=agent), persistent=SimpleNamespace(run_generation=1))
    evicted = []

    def evict(key, reason):
        evicted.append((key, reason))
        state.turn.agent = None
    runner = SimpleNamespace(
        session_store=SimpleNamespace(peek_session_id=peek_session_id, _is_session_ended_in_db=lambda sid: True),
        _peek_session_state=lambda key: state, _is_session_running=lambda key: state.turn.agent is not None,
        _current_session_run_generation=lambda key: state.persistent.run_generation,
        _is_session_run_current=lambda key, generation: state.persistent.run_generation == generation,
        _hm_evict_idle_stale_agent=lambda key: None, _hm_evict_running_agent=evict)
    runner._hm_evict_reaped_agent = lambda key: GatewayInboundMixin._hm_evict_reaped_agent(runner, key)
    authority = SimpleNamespace(runner=runner, _classic_evict_at={})

    task = asyncio.ensure_future(SessionAuthority._classic_turn_holds(authority, "route"))
    ticks = 0
    for _ in range(20):
        await asyncio.sleep(0)
        ticks += 1
    assert ticks == 20 and not task.done(), "the loop waited on the store lock holder"
    if reclaimed:
        state.persistent.run_generation += 1
    release.set()
    assert await asyncio.wait_for(task, 5) is reclaimed
    assert evicted == ([] if reclaimed else [("route", "reaped_session_eviction")])
