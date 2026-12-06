"""The scheduler's lifecycle and its tick state machine.

Covering the loop the existing tick-wiring suite leaves untouched: start/stop
guards, the ``_run_loop`` interval + exception contract, the QUEUED ->
SCHEDULED -> RUNNING promotion, the stuck-job timeout that routes a RUNNING job
into recovery, and the two "nothing to do" paths of the small helpers.

Injected fakes (never the real engines, never the global job queue): the
constructor builds every engine and grabs the process-wide job-queue singleton,
so the tests replace the instance attributes after construction — the code under
test reads exactly those names.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta

import pytest

from autoschedule.models import ExecutionPlan, JobStatus, Project, ScheduledJob
from autoschedule.scheduling.scheduler import (
    AutoScheduleScheduler,
    SchedulerConfig,
    get_scheduler,
)


class _FakeQueue:
    """Records status transitions; serves jobs_by_status from a list."""

    def __init__(self, jobs=()):
        self.jobs = list(jobs)
        self.updated: list[ScheduledJob] = []
        self.running: list[ScheduledJob] = []

    def update_job(self, job):
        self.updated.append(job)

    def get_jobs_by_status(self, status):
        return [j for j in self.jobs if j.status is status]

    def get_running_jobs(self):
        return list(self.running)


class _FakeWorkload:
    """Capacity and agent assignment are two independent decisions."""

    def __init__(self, *, can_schedule=True, agents=()):
        self._can_schedule = can_schedule
        self._agents = list(agents)
        self.assigned: list[tuple[str, str]] = []

    def can_schedule_job(self, job):
        return self._can_schedule, "granted" if self._can_schedule else "full"

    def get_available_agents(self, skills):
        return self._agents

    def assign_job_to_agent(self, job, agent_id):
        self.assigned.append((job.job_id, agent_id))
        return True


class _FakeAgent:
    def __init__(self, agent_id, name):
        self.agent_id = agent_id
        self.name = name


def _scheduler(config=None) -> AutoScheduleScheduler:
    return AutoScheduleScheduler(config or SchedulerConfig())


def _plan(**ov) -> ExecutionPlan:
    kw = dict(
        plan_id="pl1",
        task_id="t1",
        project_id="p1",
        objective="do the work",
    )
    kw.update(ov)
    return ExecutionPlan(**kw)


def _job(**ov) -> ScheduledJob:
    kw = dict(
        job_id="j1",
        task_id="t1",
        project_id="p1",
        plan=_plan(),
        priority=1.0,
        estimated_duration_minutes=10,
    )
    kw.update(ov)
    return ScheduledJob(**kw)


def _inject(sched, *, queue=None, workload=None):
    sched.job_queue = queue if queue is not None else _FakeQueue()
    sched.workload_manager = workload if workload is not None else _FakeWorkload()
    return sched


# --- the start/stop guards -------------------------------------------------------------


def test_start_refuses_to_double_start(monkeypatch):
    """MEASURED: the guard is on `self._running`, not on the thread — a scheduler
    whose thread died with _running still True refuses to start again."""
    sched = _scheduler()
    _inject(sched)
    monkeypatch.setattr(sched.autoschedule_config, "enabled", True)
    sched._running = True

    sched.start()

    assert sched._thread is None  # no second thread was spawned


def test_start_refuses_when_autoschedule_is_disabled(monkeypatch):
    """MEASURED: `start()` checks `autoschedule_config.enabled` BEFORE touching
    the thread — disabled config means it returns without setting _running."""
    sched = _scheduler()
    _inject(sched)
    monkeypatch.setattr(sched.autoschedule_config, "enabled", False)

    sched.start()

    assert sched._running is False
    assert sched._thread is None


def test_stop_when_never_started_is_a_noop():
    """MEASURED: `stop()` returns early when not running — it never touches the
    shutdown event or joins a None thread."""
    sched = _scheduler()
    _inject(sched)

    sched.stop()

    assert sched._shutdown_event.is_set() is False
    assert sched._running is False


# --- the _run_loop contract --------------------------------------------------------------


def test_the_loop_runs_all_three_stages_then_exits(monkeypatch):
    """One iteration of the real loop, driven by a patched _tick that sets the
    shutdown event on the first pass — no sleeps, so this is deterministic."""
    sched = _scheduler(SchedulerConfig(tick_interval_seconds=0))
    _inject(sched)
    monkeypatch.setattr(sched.autoschedule_config, "enabled", True)
    order: list[str] = []

    def _tick():
        order.append("tick")
        sched._shutdown_event.set()

    monkeypatch.setattr(sched, "_run_discovery_cycle", lambda: order.append("scan"))
    monkeypatch.setattr(sched, "_run_planning_cycle", lambda **k: order.append("plan"))
    monkeypatch.setattr(sched, "_tick", _tick)

    sched._running = True
    sched._run_loop()

    assert order == ["scan", "plan", "tick"]


def test_a_failing_discovery_cycle_does_not_kill_the_loop(monkeypatch):
    """MEASURED: discovery failures are caught at the CALL SITE, so `last_scan`
    is never advanced — the next iteration retries it. A failing tick does the
    same. The loop only stops via the shutdown event."""
    sched = _scheduler(SchedulerConfig(tick_interval_seconds=0))
    _inject(sched)
    monkeypatch.setattr(sched.autoschedule_config, "enabled", True)
    calls: list[str] = []

    def _discovery():
        calls.append("discovery")
        if len(calls) < 2:
            raise RuntimeError("scanner down")
        sched._shutdown_event.set()

    monkeypatch.setattr(sched, "_run_discovery_cycle", _discovery)
    monkeypatch.setattr(sched, "_run_planning_cycle", lambda **k: None)
    monkeypatch.setattr(sched, "_tick", lambda: calls.append("tick"))

    sched._running = True
    sched._run_loop()

    # retried after the failure, and the loop survived to the second pass
    assert calls.count("discovery") == 2
    assert "tick" in calls


def test_the_loop_waits_on_the_shutdown_event_not_time_sleep(monkeypatch):
    """MEASURED: the loop blocks in `Event.wait(tick_interval)` — a stop() from
    another thread wakes it immediately instead of sleeping out the interval."""
    sched = _scheduler(SchedulerConfig(tick_interval_seconds=300))
    _inject(sched)
    monkeypatch.setattr(sched.autoschedule_config, "enabled", True)
    woken = threading.Event()

    def _tick():
        woken.set()
        sched._shutdown_event.set()

    monkeypatch.setattr(sched, "_run_discovery_cycle", lambda: None)
    monkeypatch.setattr(sched, "_run_planning_cycle", lambda **k: None)
    monkeypatch.setattr(sched, "_tick", _tick)

    sched._running = True
    sched._run_loop()

    assert woken.is_set() is True  # the tick really ran before the wait


# --- the tick state machine --------------------------------------------------------------


def test_a_queued_job_is_promoted_when_capacity_allows():
    """MEASURED: promotion is a plain status write — `can_schedule_job` is
    consulted per job, and SCHEDULED is written back through update_job."""
    job = _job(status=JobStatus.QUEUED)
    sched = _inject(_scheduler(), queue=_FakeQueue([job]), workload=_FakeWorkload())

    sched._tick()

    assert job.status is JobStatus.SCHEDULED
    assert job in sched.job_queue.updated


def test_a_queued_job_stays_queued_when_capacity_is_full():
    sched = _inject(
        _scheduler(),
        queue=_FakeQueue([_job(status=JobStatus.QUEUED)]),
        workload=_FakeWorkload(can_schedule=False),
    )

    sched._tick()

    assert sched.job_queue.updated == []  # no write at all, not even to SCHEDULED


def test_a_scheduled_job_is_started_on_the_first_available_agent():
    """MEASURED: the agent is picked by `agents[0]` (no scoring), and the job
    gets status RUNNING, `started_at` set, and the agent id recorded — all three
    are what the timeout logic later depends on."""
    job = _job(status=JobStatus.SCHEDULED)
    agent = _FakeAgent("a1", "Agent One")
    workload = _FakeWorkload(agents=[agent])
    sched = _inject(_scheduler(), queue=_FakeQueue([job]), workload=workload)

    sched._tick()

    assert job.status is JobStatus.RUNNING
    assert job.agent_id == "a1"
    assert job.started_at is not None
    assert workload.assigned == [("j1", "a1")]


def test_a_scheduled_job_without_an_agent_is_left_scheduled():
    sched = _inject(
        _scheduler(),
        queue=_FakeQueue([_job(status=JobStatus.SCHEDULED)]),
        workload=_FakeWorkload(agents=[]),
    )

    sched._tick()

    assert sched.job_queue.updated == []
    assert sched.job_queue.jobs[0].status is JobStatus.SCHEDULED


def test_planning_only_mode_never_executes_a_job(monkeypatch):
    """MEASURED, REPORTED: `_execute_one_job` returns None BEFORE calling run_tick
    — the mode gate is checked first, so the gated-execution pipeline is never
    even consulted.

    The assertion is on run_tick NOT being called, not on the None return:
    `except Exception: return None` returns the SAME value as the gate, so a
    removed gate is indistinguishable from a working one when the body raises.
    The tick-wiring suite's equivalent test asserts the None return and is blind
    to exactly that mutation."""
    job = _job(status=JobStatus.QUEUED)
    sched = _inject(_scheduler(), queue=_FakeQueue([job]))
    monkeypatch.setattr(sched.autoschedule_config, "mode", "planning_only")
    called: list[object] = []
    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.run_tick",
        lambda *a, **k: called.append(a) or None,
    )

    assert sched._execute_one_job() is None
    assert called == []  # the pipeline was never entered
    assert job.status is JobStatus.QUEUED  # untouched


def test_a_body_failure_reports_an_outcome_the_gate_cannot(monkeypatch):
    """Pinned against the bug this replaces: a crash used to return the SAME
    `None` as the planning_only gate, so a caller could not tell "the policy
    deliberately did not run" from "the pipeline blew up" — the only signal was
    the logged traceback. The crash path now returns a TickOutcome that SAYS it
    failed, so the two are distinguishable in the return value itself."""
    job = _job(status=JobStatus.QUEUED)
    sched = _inject(_scheduler(), queue=_FakeQueue([job]))
    monkeypatch.setattr(sched.autoschedule_config, "mode", "autonomous")

    def _boom(*a, **k):
        raise RuntimeError("tick pipeline crashed")

    monkeypatch.setattr("autoschedule.scheduling.scheduler.run_tick", _boom)

    outcome = sched._execute_one_job()

    # distinguishable from the gate's None: an outcome that names the failure
    assert outcome is not None
    assert outcome.ran is False
    assert "tick pipeline crashed" in (outcome.reason or "")


def test_a_job_past_twice_its_estimate_is_routed_to_recovery(monkeypatch):
    """The stuck-job timeout: RUNNING the job (so it is reported by
    get_running_jobs) with a started_at older than 2x its estimate. The recovery
    engine is faked so only the routing decision is under test."""
    job = _job(status=JobStatus.RUNNING, estimated_duration_minutes=10)
    job.started_at = datetime.now() - timedelta(minutes=30)
    sched = _inject(_scheduler(), queue=_FakeQueue(), workload=_FakeWorkload())
    sched.job_queue.running = [job]
    routed: list[tuple[str, float]] = []
    monkeypatch.setattr(
        sched, "_recover_stuck_job", lambda j, e: routed.append((j.job_id, e))
    )

    sched._tick()

    assert routed and routed[0][0] == "j1"
    assert routed[0][1] > 20  # ~30 minutes elapsed


def test_a_job_inside_twice_its_estimate_is_left_alone(monkeypatch):
    """MEASURED: the timeout is strictly `> 2x`. A job at 1.5x its estimate is
    NOT stuck — recovery must not fire for a slow-but-healthy job."""
    job = _job(status=JobStatus.RUNNING, estimated_duration_minutes=10)
    job.started_at = datetime.now() - timedelta(minutes=15)
    sched = _inject(_scheduler(), queue=_FakeQueue(), workload=_FakeWorkload())
    sched.job_queue.running = [job]
    routed: list[str] = []
    monkeypatch.setattr(
        sched, "_recover_stuck_job", lambda j, e: routed.append(j.job_id)
    )

    sched._tick()

    assert routed == []


def test_a_running_job_without_started_at_is_never_timed_out(monkeypatch):
    """MEASURED: the timeout reads `job.started_at` behind a truthiness guard —
    a job the assigner set to RUNNING without a timestamp is skipped, not
    treated as infinitely slow (which would compare a None against an int)."""
    job = _job(status=JobStatus.RUNNING, estimated_duration_minutes=1)
    sched = _inject(_scheduler(), queue=_FakeQueue(), workload=_FakeWorkload())
    sched.job_queue.running = [job]
    routed: list[str] = []
    monkeypatch.setattr(
        sched, "_recover_stuck_job", lambda j, e: routed.append(j.job_id)
    )

    sched._tick()

    assert routed == []


def test_recovery_of_a_stuck_job_writes_the_reason_on_the_job(monkeypatch):
    """The operator-visible part: `_recover_stuck_job` persists WHY on the job
    before routing, so a RUNNING job that left the queue is explainable."""
    job = _job(status=JobStatus.RUNNING, estimated_duration_minutes=10)
    job.started_at = datetime.now() - timedelta(minutes=45)
    sched = _inject(_scheduler(), queue=_FakeQueue(), workload=_FakeWorkload())

    class _Engine:
        def analyze_failure(self, j, reason):
            return object()

        def determine_recovery(self, ctx):
            return type(
                "A",
                (),
                {
                    "strategy": type("S", (), {"value": "retry"})(),
                    "description": "retry once",
                },
            )()

        def execute_recovery(self, ctx, action):
            job.status = JobStatus.FAILED

    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.RecoveryEngine", lambda: _Engine()
    )

    sched._recover_stuck_job(job, 45.0)

    assert job.error is not None and "45 min" in job.error
    assert "10 min" in job.error
    assert job.status is JobStatus.FAILED
    assert job in sched.job_queue.updated


def test_a_failed_recovery_persists_the_cause_and_does_not_raise(monkeypatch):
    """Pinned against the bug this replaces: the cause used to be persisted only
    by the update_job INSIDE the recovery try, so an exploding engine left the
    queue holding the pre-stuck record — a job stuck RUNNING forever with no
    trace of why. The cause is now written BEFORE recovery in its own guard, so
    the queue always carries it. The status stays RUNNING (recovery never ran),
    which is exactly the trace the operator needs."""
    job = _job(status=JobStatus.RUNNING)
    sched = _inject(_scheduler(), queue=_FakeQueue(), workload=_FakeWorkload())

    class _Boom:
        def analyze_failure(self, j, reason):
            raise RuntimeError("engine down")

    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.RecoveryEngine", lambda: _Boom()
    )

    sched._recover_stuck_job(job, 99.0)

    assert job.error is not None
    # The cause IS persisted, even though recovery itself blew up.
    assert job in sched.job_queue.updated
    assert job.status is JobStatus.RUNNING


def test_a_failing_queue_write_does_not_block_recovery(monkeypatch):
    """The new pre-recovery write is best-effort: a queue that raises on the
    first update_job must not prevent the recovery attempt, and the recovery's
    own update is then what persists."""
    job = _job(status=JobStatus.RUNNING)
    queue = _FakeQueue()
    writes: list[int] = []

    def _boom_update(j):
        writes.append(1)
        raise RuntimeError("disk full")

    queue.update_job = _boom_update  # type: ignore[method-assign]
    sched = _inject(_scheduler(), queue=queue, workload=_FakeWorkload())
    attempts: list[str] = []

    class _Engine:
        def analyze_failure(self, j, reason):
            attempts.append("analyze")
            return object()

        def determine_recovery(self, ctx):
            return type(
                "A",
                (),
                {
                    "strategy": type("S", (), {"value": "retry"})(),
                    "description": "retry once",
                },
            )()

        def execute_recovery(self, ctx, action):
            attempts.append("execute")
            job.status = JobStatus.FAILED

    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.RecoveryEngine", lambda: _Engine()
    )

    sched._recover_stuck_job(job, 42.0)

    # recovery still ran despite the first write blowing up
    assert attempts == ["analyze", "execute"]
    assert job.status is JobStatus.FAILED
    assert job.error is not None and "42 min" in job.error


# --- the small helpers ----------------------------------------------------------------------


def test_get_project_context_returns_none_for_an_unknown_project():
    sched = _inject(_scheduler())
    projects = [Project(project_id="known", name="Known", root_path="/tmp/k")]

    assert sched._get_project_context("missing", projects) is None


def test_lookup_project_returns_none_when_discovery_lists_no_match(monkeypatch):
    sched = _inject(_scheduler())
    monkeypatch.setattr(
        sched.project_discovery,
        "discover_projects",
        lambda *a, **k: [Project(project_id="other", name="Other", root_path="/tmp/o")],
    )

    assert sched._lookup_project(_job(project_id="p1")) is None


def test_fire_callback_without_a_callback_is_a_noop():
    """MEASURED: `_fire_callback(None, ...)` returns before the try — the early
    return is the whole branch, so it needs no exception path at all."""
    sched = _inject(_scheduler())

    sched._fire_callback(None, _job())  # must not raise


def test_get_scheduler_returns_one_shared_instance():
    first = get_scheduler()
    assert get_scheduler() is first
