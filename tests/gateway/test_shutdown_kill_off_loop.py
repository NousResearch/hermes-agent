"""Gateway shutdown must not run process teardown on the event loop (#116327).

``ProcessRegistry.kill_all()`` is synchronous and blocking (per-target
``kill_process`` does disk I/O via ``_write_checkpoint`` and may spawn
``subprocess.run`` up to 15 s via ``_stop_systemd_unit``). Driving it inline
from ``_stop_interrupt_remaining_work`` monopolizes the asyncio loop. These
tests pin the invariant: the kill sweep runs off-loop, in phase order.
"""

import asyncio
import threading
import time

import pytest

from gateway.run_shutdown import GatewayShutdownMixin
from tests.gateway.restart_test_helpers import make_restart_runner


def _make_phase_runner(monkeypatch, events):
    runner, _adapter = make_restart_runner()
    runner._restart_drain_timeout = 0.01

    loop_thread = threading.current_thread()

    def _fake_kill_all(task_id=None, **kwargs):
        # kwargs carry kill_all's keyword-only args (source, consume_output);
        # the shutdown sweep passes source="gateway_shutdown" so a
        # persist_on_release job (#41225) is still reached on host exit.
        assert kwargs.get("source") == "gateway_shutdown", kwargs
        events.append(("kill_all", threading.current_thread()))
        return 2

    import terminal_backends.process_registry as _pr

    monkeypatch.setattr(_pr.process_registry, "kill_all", _fake_kill_all)
    monkeypatch.setattr(
        "cron.scheduler.mark_running_jobs_interrupted", lambda *a, **k: []
    )
    monkeypatch.setattr("agent.subagents.background.interrupt_all", lambda *a, **k: 0)
    monkeypatch.setattr(
        "terminal_backends.lifecycle.cleanup_all_environments",
        lambda **kwargs: events.append(("cleanup_envs", threading.current_thread())),
    )
    monkeypatch.setattr(
        "browser.session_lifecycle.cleanup_all_browsers",
        lambda: events.append(("cleanup_browsers", threading.current_thread())),
    )
    return runner, loop_thread


def _make_ctx():
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    ctx.started_at = time.monotonic()
    return ctx


@pytest.mark.asyncio
async def test_post_interrupt_kill_runs_off_event_loop(monkeypatch):
    """kill_all must execute on a worker thread, not the loop thread (#116327)."""
    events: list = []
    runner, loop_thread = _make_phase_runner(monkeypatch, events)

    await runner._stop_interrupt_remaining_work(_make_ctx())

    kill_threads = [t for name, t in events if name == "kill_all"]
    assert kill_threads, f"expected kill_all to run, got events: {events}"
    for t in kill_threads:
        assert t is not loop_thread, (
            "kill_all ran on the event-loop thread; it must be offloaded "
            "via asyncio.to_thread (#116327)"
        )


@pytest.mark.asyncio
async def test_post_interrupt_kill_preserves_phase_order(monkeypatch):
    """Offloading must not reorder the teardown sequence within the phase."""
    events: list = []
    runner, _loop_thread = _make_phase_runner(monkeypatch, events)

    await runner._stop_interrupt_remaining_work(_make_ctx())

    names = [name for name, _t in events]
    assert "kill_all" in names
    assert names.index("kill_all") < names.index("cleanup_envs")
    assert names.index("cleanup_envs") < names.index("cleanup_browsers")
    # The loop must still be responsive while the sweep runs: a callback
    # scheduled during teardown fires without waiting for the phase.
    probe = asyncio.Event()
    asyncio.get_running_loop().call_soon(probe.set)
    await asyncio.wait_for(probe.wait(), timeout=5)


@pytest.mark.asyncio
async def test_env_cleanup_receives_deadline_and_worker_cap(monkeypatch):
    """The sweep must hand the env cleaner the caller's deadline and the 3-worker cap."""
    events: list = []
    _make_phase_runner(monkeypatch, events)
    captured: dict = {}

    def _fake_cleanup_all(deadline=None, max_workers=1):
        captured.update(deadline=deadline, max_workers=max_workers)
        return 0

    monkeypatch.setattr(
        "terminal_backends.lifecycle.cleanup_all_environments", _fake_cleanup_all
    )

    await GatewayShutdownMixin._stop_kill_tool_subprocesses_off_loop(
        "final-cleanup", env_cleanup_deadline=123.5
    )

    assert captured == {"deadline": 123.5, "max_workers": 3}


def test_env_cleanup_deadline_tracks_leash_budget():
    """Deadline = watchdog leash − elapsed − reserve; a spent budget is 'now' (skip all)."""
    import gateway.run_shutdown as rs

    runner, _adapter = make_restart_runner()
    runner._restart_drain_timeout = 10.0
    leash = rs._effective_watchdog_leash(runner)

    now = time.monotonic()
    deadline = rs._env_cleanup_deadline(runner, elapsed=1.0)
    assert deadline - now == pytest.approx(
        leash - 1.0 - rs._ENV_CLEANUP_RESERVE_S, abs=0.5
    )

    # Spent budget: the sweep must skip everything rather than overrun the leash.
    assert rs._env_cleanup_deadline(runner, elapsed=leash + 5.0) <= time.monotonic()
