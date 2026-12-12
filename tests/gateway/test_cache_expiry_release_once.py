"""The gateway's cache-edge owner never blocks its event loop on the claim, and an evicted agent handed to
a release-time job is released exactly once whatever happens to that job (cancelled before its first step
by shutdown, or never scheduled because the loop stopped)."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway.run_watchers import drain_pending_cache_releases


class _Edge:
    def __init__(self, action):
        self.action, self.threads = action, []

    def claim_edge(self, *, releasing=False, now=None):
        self.threads.append(threading.get_ident())
        return self.action


def _runner(action=None):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running = True
    runner._gateway_loop = asyncio.get_running_loop()
    runner.released = []
    runner._commit_then_release_soft = lambda agent, key, boundary=False: runner.released.append(key)
    runner._spawn_release_thread = lambda target, args, name, **kw: target(*args)
    agent = SimpleNamespace(session_id="s1", _prompt_cache_warmer=_Edge(action))
    runner._agent_cache = {"k1": (agent, "sig")}
    runner._agent_cache_lock = threading.Lock()
    return runner, agent


@pytest.mark.asyncio
async def test_the_due_scan_claims_off_the_event_loop():
    runner, agent = _runner()
    await runner._compact_idle_sessions_before_cache_expiry()
    assert agent._prompt_cache_warmer.threads and threading.get_ident() not in agent._prompt_cache_warmer.threads


@pytest.mark.asyncio
@pytest.mark.parametrize("fate", ["completes", "cancelled_before_first_step", "loop_never_ran_it"])
async def test_an_evicted_agent_is_released_exactly_once(fate):
    runner, agent = _runner(action=None)
    assert runner._compact_then_release("k1", agent) is True
    if fate == "loop_never_ran_it":
        drain_pending_cache_releases(runner)  # shutdown, before the loop ran the callback
    else:
        await asyncio.sleep(0)  # the loop runs the callback: the job task now exists
        (task,) = runner._cache_expiry_jobs.values()
        if fate == "cancelled_before_first_step":
            task.cancel()  # what _stop_release_runtime_state does to every background task
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)
        drain_pending_cache_releases(runner)
    await asyncio.sleep(0)
    assert runner.released == ["k1"]
    if fate != "loop_never_ran_it":
        assert threading.get_ident() not in agent._prompt_cache_warmer.threads


@pytest.mark.asyncio
async def test_a_due_scans_claim_is_run_by_the_release_job_that_raced_it():
    """alt-glitch: the scan claims off the loop, so an eviction's release job can register for the same chat
    before the scan returns; the scan's latched action must reach that job, not be thrown away."""
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running = True
    runner._gateway_loop = asyncio.get_running_loop()
    ran = []

    async def _run(key, agent, slots, action="compact"):
        ran.append((key, action))

    runner._compact_before_cache_expiry = _run
    latched = {"done": False}

    def claim_edge(*, releasing=False, now=None):  # the one latch: whoever claims first gets the action
        if latched["done"]:
            return None
        latched["done"] = True
        return "compact"

    agent = SimpleNamespace(session_id="s1", _prompt_cache_warmer=SimpleNamespace(claim_edge=claim_edge))
    runner._agent_cache, runner._agent_cache_lock = {"k1": (agent, "sig")}, threading.Lock()
    runner._is_session_running = lambda key: False
    jobs = runner.__dict__.setdefault("_cache_expiry_jobs", {})
    real_due = runner._cache_expiry_due_keys
    release_job = []

    def scan_then_race(skip):
        due = real_due(skip)  # the scan latched "compact" ...
        fut = asyncio.run_coroutine_threadsafe(_register_release(), runner._gateway_loop)
        fut.result(timeout=5)  # ... and an eviction registered its release job before the scan returned
        return due

    async def _register_release():
        task = asyncio.ensure_future(runner._compact_then_release_job("k1", agent))
        jobs["k1"] = task
        release_job.append(task)

    runner._cache_expiry_due_keys = scan_then_race
    await runner._compact_idle_sessions_before_cache_expiry()
    await asyncio.gather(*release_job)
    assert ran == [("k1", "compact")], "the claimed compaction was dropped"


@pytest.mark.asyncio
async def test_evict_with_compact_before_release_consults_cache_edge_and_preserves_boundary(caplog):
    """Orphan-reap eviction routes through _compact_then_release with boundary=True and logs caller (#168600)."""
    import logging

    runner, agent = _runner(action="compact")
    compacted: list[tuple[str, str]] = []
    committed: list[tuple[str, bool]] = []
    runner._peek_session_state = lambda key: None
    runner._running_agent_ids = lambda: set()
    runner._commit_then_release_soft = lambda a, key, boundary=False: committed.append((key, boundary))

    async def _run(key, live_agent, slots, action="compact"):
        compacted.append((key, action))

    runner._compact_before_cache_expiry = _run

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        runner._evict_cached_agent_at_boundary("k1", compact_before_release=True)

    await asyncio.sleep(0)
    tasks = list(runner._cache_expiry_jobs.values())
    assert len(tasks) == 1
    await asyncio.gather(*tasks)
    await asyncio.sleep(0)

    assert compacted == [("k1", "compact")]
    assert committed == [("k1", True)]
    assert agent._prompt_cache_warmer.threads and threading.get_ident() not in agent._prompt_cache_warmer.threads
    assert any(
        "Evicting cached agent: session=k1" in r.message and "compact_before_release=True" in r.message
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_evict_without_compact_before_release_skips_cache_edge():
    """Explicit resets/model switches keep releasing directly without consulting the cache-edge gate (#168600)."""
    runner, agent = _runner(action="compact")
    committed: list[tuple[str, bool]] = []
    runner._peek_session_state = lambda key: None
    runner._running_agent_ids = lambda: set()
    runner._commit_then_release_soft = lambda a, key, boundary=False: committed.append((key, boundary))

    runner._evict_cached_agent_at_boundary("k1")
    await asyncio.sleep(0)

    assert agent._prompt_cache_warmer.threads == []
    assert committed == [("k1", True)]
