"""Regression tests for keeping ``gateway_state.json`` ``active_agents`` in sync across all work sources."""

from __future__ import annotations

import asyncio
import gc
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.work_notifier import WorkChangeNotifier
from cron import scheduler as cron_scheduler
from gateway import status as gateway_status
from gateway.active_work_sync import attach_work_listeners, notify_api_work_changed, runtime_heartbeat
from gateway.run_agent_cache import GatewayAgentCacheMixin
from gateway.run_shutdown import GatewayShutdownMixin


class _MiniRunner(GatewayShutdownMixin, GatewayAgentCacheMixin):
    """Minimal runner double exposing real ``_active_work_count`` + ``_persist_active_agents``."""

    def __init__(self, adapters=None):
        self._running_agents = {}
        self.adapters = adapters or {}
        self._deferred_agent_workers = {}

    def _running_agent_count(self) -> int:
        return len(self._running_agents)

    def _running_agent_items(self):
        return list(self._running_agents.items())


@pytest.fixture
def isolated_status_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(gateway_status, "_runtime_status_state", None)
    monkeypatch.setattr(gateway_status, "_runtime_status_state_path", None)
    return tmp_path


def _flush_status(home: Path) -> dict:
    # Flush the async background status writer before reading gateway_state.json.
    writer = gateway_status._get_runtime_status_writer()
    writer.wait(writer._submitted_generation, timeout=5.0)
    data = gateway_status.read_runtime_status(home / "gateway_state.json")
    assert data is not None
    return data


def test_work_change_notifier_weak_pruning_dedup_and_error_isolation():
    notifier = WorkChangeNotifier("test")
    seen: list[str] = []

    class _Receiver:
        def on_change(self):
            seen.append("bound")

    def _bad():
        raise RuntimeError("boom")

    def _good():
        seen.append("plain")

    recv = _Receiver()
    notifier.add(recv.on_change)
    notifier.add(recv.on_change)  # dedup
    notifier.add(_bad)
    notifier.add(_good)
    notifier.notify()
    assert seen == ["bound", "plain"]

    # Garbage-collecting the bound receiver drops it cleanly.
    seen.clear()
    del recv
    gc.collect()
    notifier.notify()
    assert seen == ["plain"]
    notifier.remove(_good)
    notifier.remove(_bad)


def test_cron_session_authority_self_wedge_heals_on_release_and_fire_owner_exit(
    isolated_status_home: Path,
):
    """Reproduces the 0.23.5 cron self-wedge: SessionAuthority persists 1 while cron still holds
    the running-job claim; releasing the claim must persist 0 without waiting for a chat turn."""
    runner = _MiniRunner()
    attach_work_listeners(runner)
    gateway_status.write_runtime_status(gateway_state="running", active_agents=0)

    job_id = "test-cron-persist-job"
    owner = object()
    assert cron_scheduler.try_register_running_job(job_id, owner=owner) is True
    try:
        assert _flush_status(isolated_status_home)["active_agents"] == 1
        # Simulate SessionAuthority's done callback persisting mid-delivery while cron still owns the job.
        runner._persist_active_agents()
        assert _flush_status(isolated_status_home)["active_agents"] == 1
    finally:
        cron_scheduler.release_running_job(job_id, home=isolated_status_home, owner=owner)

    assert _flush_status(isolated_status_home)["active_agents"] == 0


def test_cron_sweep_stale_inflight_notifies_listener(isolated_status_home: Path, monkeypatch: pytest.MonkeyPatch):
    from cron import jobs as cron_jobs

    runner = _MiniRunner()
    attach_work_listeners(runner)
    gateway_status.write_runtime_status(gateway_state="running", active_agents=0)

    job_id = "test-stale-sweep-job"
    owner = object()
    assert cron_scheduler.try_register_running_job(job_id, owner=owner) is True
    try:
        key = cron_scheduler._inflight_key(job_id, isolated_status_home)
        with cron_scheduler._running_lock:
            cron_scheduler._running_since[key] = time.time() - 7200.0
        monkeypatch.setattr(cron_scheduler, "_record_stale_release", lambda *a, **k: None)
        monkeypatch.setattr(cron_scheduler, "_latest_executions_for_releasable_claims", dict)
        monkeypatch.setattr(cron_jobs, "load_jobs", list)

        released = cron_scheduler.sweep_stale_inflight()
        assert job_id in released
        assert _flush_status(isolated_status_home)["active_agents"] == 0
    finally:
        cron_scheduler.release_running_job(job_id, home=isolated_status_home, owner=owner)


def test_deferred_agent_worker_persists_start_and_finish(isolated_status_home: Path):
    runner = _MiniRunner()
    gateway_status.write_runtime_status(gateway_state="running", active_agents=0)

    async def _run():
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        runner._track_deferred_agent_worker(fut, object())
        assert _flush_status(isolated_status_home)["active_agents"] == 1
        fut.set_result("done")
        await asyncio.sleep(0)
        assert _flush_status(isolated_status_home)["active_agents"] == 0

    asyncio.run(_run())


def test_api_work_change_helper_persists_active_agents(isolated_status_home: Path):
    from gateway.config import Platform
    from gateway.platforms.api_server import _release_pending_api_work, _reserve_pending_api_work

    adapter = SimpleNamespace(
        _pending_agent_requests=0,
        _inflight_agent_runs=0,
        _active_run_tasks={},
        gateway_runner=None,
    )
    adapter.active_agent_work_count = lambda: (
        adapter._pending_agent_requests
        + adapter._inflight_agent_runs
        + sum(not t.done() for t in adapter._active_run_tasks.values())
    )
    runner = _MiniRunner(adapters={Platform.API_SERVER: adapter})
    adapter.gateway_runner = runner
    gateway_status.write_runtime_status(gateway_state="running", active_agents=0)

    with _reserve_pending_api_work(adapter) as res:
        assert _flush_status(isolated_status_home)["active_agents"] == 1
        _release_pending_api_work(adapter, res)
        assert _flush_status(isolated_status_home)["active_agents"] == 0

    adapter._inflight_agent_runs += 1
    notify_api_work_changed(adapter)
    assert _flush_status(isolated_status_home)["active_agents"] == 1
    adapter._inflight_agent_runs -= 1
    notify_api_work_changed(adapter)
    assert _flush_status(isolated_status_home)["active_agents"] == 0


def test_async_delegation_listener_fires_on_dispatch_and_finalize(isolated_status_home: Path):
    from agent.subagents import background as bg

    runner = _MiniRunner()
    attach_work_listeners(runner)
    gateway_status.write_runtime_status(gateway_state="running", active_agents=0)

    seen: list[int] = []

    def cb():
        seen.append(bg.active_count())

    bg.add_live_work_listener(cb)
    try:
        bg._live_work_notifier.notify()
        assert seen == [0]
    finally:
        bg.remove_live_work_listener(cb)


def test_runtime_heartbeat_reads_on_event_loop_and_heals_stale_count(isolated_status_home: Path):
    gateway_status.write_runtime_status(gateway_state="running", active_agents=1)
    assert _flush_status(isolated_status_home)["active_agents"] == 1

    loop = asyncio.new_event_loop()
    loop_thread_id: list[int] = []
    called_on_thread: list[int] = []
    ready = threading.Event()

    def _run_loop():
        loop_thread_id.append(threading.get_ident())
        asyncio.set_event_loop(loop)
        loop.call_soon(ready.set)
        loop.run_forever()

    thread = threading.Thread(target=_run_loop, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    try:
        runner = SimpleNamespace(
            _active_work_count=lambda: (called_on_thread.append(threading.get_ident()) or 0),
        )
        runtime_heartbeat(runner, loop)
        state = _flush_status(isolated_status_home)
        assert state["active_agents"] == 0
        assert called_on_thread == loop_thread_id
        assert called_on_thread[0] != threading.get_ident()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


def test_active_agents_changed_at_stays_pinned_across_unchanged_heartbeats(
    isolated_status_home: Path, monkeypatch: pytest.MonkeyPatch,
):
    stamps = iter([
        "2026-11-30T10:00:00+00:00",
        "2026-11-30T10:01:00+00:00",
        "2026-11-30T10:02:00+00:00",
        "2026-11-30T10:03:00+00:00",
        "2026-11-30T10:04:00+00:00",
        "2026-11-30T10:05:00+00:00",
    ])
    monkeypatch.setattr(gateway_status, "_utc_now_iso", lambda: next(stamps))

    gateway_status.write_runtime_status(gateway_state="running", active_agents=0)
    s0 = _flush_status(isolated_status_home)
    assert s0["active_agents"] == 0
    changed_at_0 = s0["active_agents_changed_at"]

    # Unchanged heartbeat advances updated_at without moving active_agents_changed_at.
    gateway_status.write_runtime_status()
    s1 = _flush_status(isolated_status_home)
    assert s1["updated_at"] != s0["updated_at"]
    assert s1["active_agents_changed_at"] == changed_at_0

    # Transition 0 -> 1 moves active_agents_changed_at.
    gateway_status.write_runtime_status(active_agents=1)
    s2 = _flush_status(isolated_status_home)
    assert s2["active_agents"] == 1
    assert s2["active_agents_changed_at"] == s2["updated_at"]
    changed_at_1 = s2["active_agents_changed_at"]

    # Re-publishing active_agents=1 keeps active_agents_changed_at pinned.
    gateway_status.write_runtime_status(active_agents=1)
    s3 = _flush_status(isolated_status_home)
    assert s3["updated_at"] != s2["updated_at"]
    assert s3["active_agents_changed_at"] == changed_at_1

    # Transition 1 -> 0 advances active_agents_changed_at again.
    gateway_status.write_runtime_status(active_agents=0)
    s4 = _flush_status(isolated_status_home)
    assert s4["active_agents"] == 0
    assert s4["active_agents_changed_at"] == s4["updated_at"]
