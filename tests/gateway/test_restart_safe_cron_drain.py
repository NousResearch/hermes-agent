"""The final restart drain must honor the scheduler's profile-scoped worker split."""
import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from cron import scheduler
from tests.gateway.restart_test_helpers import make_restart_runner


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [True, False])
async def test_final_drain_only_skips_isolated_worker_on_restart(tmp_path, monkeypatch, restart):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _ = make_restart_runner()
    runner._restart_requested = restart
    assert scheduler.try_register_running_job("isolated")
    scheduler._record_external_cron_worker("isolated", 4321, scope_isolated=True)

    async def finish_on_poll(_delay):
        scheduler.release_running_job("isolated")

    poll = AsyncMock(side_effect=finish_on_poll)
    monkeypatch.setattr("gateway.run_shutdown.asyncio.sleep", poll)
    try:
        _, timed_out = await runner._drain_active_agents(timeout=0, cron_timeout=180)
        assert not timed_out
        assert poll.await_count == (0 if restart else 1)
        # Restart must leave ownership intact for the worker and its durable delivery.
        assert scheduler.get_restart_wait_cron_counts()["restart_safe"] == (1 if restart else 0)
    finally:
        scheduler.release_running_job("isolated")


@pytest.mark.asyncio
async def test_final_restart_drain_waits_for_same_id_in_another_profile(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _ = make_restart_runner()
    runner._restart_requested = True
    homes = [tmp_path / "a", tmp_path / "b"]
    for index, home in enumerate(homes):
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert scheduler.try_register_running_job("shared-id")
        scheduler._record_external_cron_worker("shared-id", 4321 + index, scope_isolated=index == 0)
    polls = []

    async def finish_dependent_worker(_delay):
        polls.append(True)
        assert len(polls) == 1, "the surviving isolated worker must not hold the drain"
        scheduler.release_running_job("shared-id", homes[1])

    monkeypatch.setattr("gateway.run_shutdown.asyncio.sleep", finish_dependent_worker)
    try:
        _, timed_out = await asyncio.wait_for(runner._drain_active_agents(0, 180), timeout=5)
        assert not timed_out
        assert len(polls) == 1, "the worker sharing the gateway lifetime must finish before restart"
        assert scheduler.get_restart_wait_cron_counts()["restart_safe"] == 1
    finally:
        for home in homes:
            scheduler.release_running_job("shared-id", home)


@pytest.mark.asyncio
async def test_final_restart_drain_skips_an_aged_isolated_worker(tmp_path, monkeypatch):
    """Age past the stale-inflight allowance makes a scoped worker ``wedged``, but it still
    owns its own scope and durable delivery, so it outlives the restart and must not hold the drain."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _ = make_restart_runner()
    runner._restart_requested = True
    assert scheduler.try_register_running_job("aged")
    scheduler._record_external_cron_worker("aged", 4321, scope_isolated=True)
    with scheduler._running_lock:
        scheduler._running_since[scheduler._inflight_key("aged")] = time.time() - 702 * 60
    poll = AsyncMock()
    monkeypatch.setattr("gateway.run_shutdown.asyncio.sleep", poll)
    try:
        assert scheduler.get_wedged_job_ids() == frozenset({"aged"})
        _, timed_out = await asyncio.wait_for(runner._drain_active_agents(0, 0.5), timeout=5)
        assert not timed_out
        assert poll.await_count == 0
    finally:
        scheduler.release_running_job("aged")


def test_graceful_restart_waits_for_scoped_agent_cron_worker(tmp_path, monkeypatch):
    """Regression for #166197: a scoped agent cron worker runs its turn inside the gateway over
    RPC, so graceful restart wait and final restart drain must wait for it instead of skipping."""
    import json
    from pathlib import Path
    from gateway.systemd_scope import GatewayChildDispatch

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cron.jobs.load_jobs", list)
    monkeypatch.setattr(
        "gateway.systemd_scope.restart_safe_gateway_child_argv",
        lambda command, **_: GatewayChildDispatch("scoped", command),
    )
    monkeypatch.setattr(scheduler, "mark_execution_handoff_pending", lambda eid: {"id": eid})

    class FakeProc:
        pid = 4321
        returncode = None

        def poll(self):
            return self.returncode

    def fake_popen(command, **_kwargs):
        ack = Path(command[command.index("--ack-file") + 1])
        ack.write_text(json.dumps({"pid": 4321, "execution_id": "exec-agent"}), encoding="utf-8")
        return FakeProc()

    monkeypatch.setattr(scheduler.subprocess, "Popen", fake_popen)
    runner, _ = make_restart_runner()
    runner._restart_requested = True
    observed = {}

    def mid_run(_proc, **_kw):
        observed["awaitable"] = runner._awaitable_work_count()
        observed["restart_safe"] = runner._restart_safe_cron_count()
        observed["drain_cron"] = runner._drain_work_counts()[1]
        return True

    monkeypatch.setattr(scheduler, "_wait_for_external_cron_worker_body", mid_run)
    job = {"id": "agent-cron", "execution_id": "exec-agent", "prompt": "do work"}
    assert scheduler.try_register_running_job(job["id"])
    try:
        assert scheduler._launch_external_cron_worker(job) is True
    finally:
        scheduler.release_running_job(job["id"])

    assert observed == {"awaitable": 1, "restart_safe": 0, "drain_cron": 1}


def test_restart_when_idle_waits_for_a_cron_fire_still_being_claimed(tmp_path, monkeypatch):
    """A webhook ``cron_job`` delivery (or socket fire) holds its admission before the scheduler
    registers its run. The restart-when-idle predicate must count that hold, or the cutover closes
    admission and stops the gateway while the job is being claimed."""
    from gateway import cron_fire, restart_when_idle

    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _ = make_restart_runner()
    baseline = runner._awaitable_work_count()
    release = cron_fire.hold_admission(runner)
    try:
        assert release is not None
        assert runner._awaitable_work_count() == baseline + 1
        assert restart_when_idle._idle(runner) is False
        assert "cron_admission(" in restart_when_idle._log_view(runner._describe_active_work())
    finally:
        release()
    assert "cron_admission(" not in restart_when_idle._log_view(runner._describe_active_work())
    assert runner._awaitable_work_count() == baseline


def test_admitted_cron_run_counts_once_from_claim_through_registration_to_release(tmp_path, monkeypatch):
    """An admitted fire is one unit of drain work while it is claimed, once the scheduler registers
    its run, and after the registry lets it go, beside an unrelated fire and a second fire of the
    same job that are still being claimed (#144843: the registered run was counted twice)."""
    import threading

    from cron import scheduler
    from gateway import cron_fire

    monkeypatch.setattr("cron.jobs.load_jobs", list)
    runner, _ = make_restart_runner()
    runner._restart_requested = True
    baseline = (runner._awaitable_work_count(), runner._running_cron_job_count(), runner._drain_work_counts()[1])

    def counts(extra: int) -> tuple:
        return tuple(base + extra for base in baseline)

    def observed() -> tuple:
        return runner._awaitable_work_count(), runner._running_cron_job_count(), runner._drain_work_counts()[1]

    fire, unrelated, same_job = (cron_fire.hold_admission(runner) for _ in range(3))
    registered, proceed, unregistered, finish = (threading.Event() for _ in range(4))
    seen: dict = {}

    def run_fire() -> None:  # the admitted fire's run thread, as _run_detached / the webhook worker runs it
        try:
            with cron_fire.admitted_run(fire, "job-a"):
                owner = object()
                assert scheduler.try_register_running_job("job-a", owner=owner)
                registered.set()
                proceed.wait(5)
                scheduler.release_running_job("job-a", owner=owner)
                unregistered.set()
                finish.wait(5)
        finally:
            fire()

    worker = threading.Thread(target=run_fire)
    try:
        assert observed() == counts(3)  # claiming: three admissions, nothing registered
        worker.start()
        assert registered.wait(5)
        seen["registered"] = observed()
        seen["units"] = sorted(unit["kind"] for unit in runner._describe_active_work()
                               if unit["kind"] in ("cron", "cron_admission"))
        proceed.set()
        assert unregistered.wait(5)
        seen["unregistered"] = observed()
        finish.set()
        worker.join(5)
        seen["released"] = observed()
    finally:
        proceed.set()
        finish.set()
        worker.join(5)
        unrelated()
        same_job()

    assert seen == {
        "registered": counts(3),  # the registry holds job-a; its admission steps aside
        "units": ["cron", "cron_admission", "cron_admission"],
        "unregistered": counts(3),  # the run's tail is held by its admission again
        "released": counts(2),
    }
    assert observed() == counts(0)
