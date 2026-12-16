"""Gateway /agents surfaces only this conversation’s live background delegations."""

import asyncio
import threading
from datetime import datetime

import pytest

from agent.subagents import background as ad
from gateway.session import SessionEntry, build_session_key
from gateway.session_detached import detached_key
from terminal_backends.process_registry import process_registry
from tests.gateway.test_status_command import _make_event, _make_runner
from tests.waiting import wait_until


@pytest.fixture(autouse=True)
def _clean_state():
    ad._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()
    yield
    wait_until(lambda: not ad.active_count(), timeout=2)
    ad._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()


@pytest.mark.asyncio
@pytest.mark.parametrize("detached", [False, True])
async def test_agents_command_marks_stalling_delegation(monkeypatch, tmp_path, detached):
    monkeypatch.setattr(ad, "_STALE_CHECK_INTERVAL", 0.03)
    monkeypatch.setattr(ad, "_STALE_IDLE_SECONDS", 0.1)
    # Force-finalization is a separate contract. Disable it so the stalling
    # projection stays observable until this test releases the worker.
    monkeypatch.setattr(ad, "_STALL_GRACE_SECONDS", float("inf"))
    gate = threading.Event()
    stalling = threading.Event()

    def blocked_runner():
        gate.wait()
        return {}

    event = _make_event("/agents")
    entry = SessionEntry(build_session_key(event.source), "sid-1", datetime.now(), datetime.now())
    runner = _make_runner(entry)
    monkeypatch.setattr(runner.session_store, "_generate_session_key", lambda _: entry.session_key)
    res = ad.dispatch_async_delegation(
        goal="wedged child", context=None, toolsets=None, role="leaf",
        session_key=detached_key(entry.session_key, entry.session_id) if detached else entry.session_key,
        model="m", parent_session_id=entry.session_id, max_async_children=1,
        runner=blocked_runner,
        interrupt_fn=stalling.set,
        progress_fn=lambda: ((0, None), False),
    )
    assert res["status"] == "dispatched"

    try:
        assert await asyncio.to_thread(stalling.wait, 10), "delegation never reached stalling state"

        out = await runner._handle_agents_command(event)
        # Even a colliding route and session id cannot claim another profile’s worker.
        with monkeypatch.context() as scoped:
            scoped.setattr(runner.config, "multiplex_profiles", True)
            scoped.setattr(runner, "_resolve_profile_home_for_source", lambda _: tmp_path / "other-profile")
            assert res["delegation_id"] not in await runner._handle_agents_command(event)
        entry.session_id = "next-session"
        assert res["delegation_id"] not in await runner._handle_agents_command(event)
    finally:
        gate.set()

    assert res["delegation_id"] in out
    assert "wedged child" not in out
    assert "stalling" in out
    assert "no progress" in out


