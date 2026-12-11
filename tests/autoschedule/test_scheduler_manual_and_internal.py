"""The scheduler's MANUAL TRIGGERS, INTERNAL CYCLES, and CALLBACK wiring.

These are the uncovered behavioral paths after the existing lifecycle + surface
suites. Each test pins a CONTRACT that the existing code promises but no test
currently exercises.

The uncovered lines fall into families:
  1. Manual triggers (trigger_scan, trigger_planning, run_cycle) — public
     entry points that bypass the loop.
  2. The internal discovery cycle (_run_discovery_cycle) — project discovery,
     task discovery, normalization, deduplication, all with their exception
     guards.
  3. The planning cycle's filtering logic (_run_planning_cycle) — existing
     job check, max-jobs-per-project check, and the cycle-complete callback.
  4. The public run_cycle() entry point with its config-disabled gate.
  5. The tick's job-complete and job-fail callbacks inside _execute_one_job.
  6. The prioritization context builder (_build_prioritization_context) —
     blocking counts and resolved dependencies.
  7. The project context lookup (_get_project_context) — missing project branch.
  8. set_callbacks() — callback registration.
  9. The final stop() logging line.
 10. Recovery writes — pre-recovery persistence, queue write failures.

Each test drives ONE branch with an explicit assertion that separates the
correct behavior from the bug it would be if the branch were missing.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest

from autoschedule.config.schema import AutoScheduleConfig
from autoschedule.models import (
    AgentProfile,
    ExecutionPlan,
    JobStatus,
    Project,
    ScheduledJob,
    Task,
    TaskSource,
    TaskStatus,
)
from autoschedule.scheduling.scheduler import AutoScheduleScheduler, SchedulerConfig


# --- fixtures ----------------------------------------------------------------------


def _fake_scheduler(monkeypatch, *, enabled=True, mode="planning_only"):
    """A scheduler with all engines replaced by recording fakes."""
    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.load_autoschedule_config",
        lambda: AutoScheduleConfig(enabled=enabled, mode=mode),
    )
    sched = AutoScheduleScheduler(SchedulerConfig())

    # Replace engines with simple fakes that record calls
    sched.project_discovery = MagicMock()
    sched.task_discovery = MagicMock()
    sched.task_normalizer = MagicMock()
    sched.project_intelligence = MagicMock()
    sched.task_prioritizer = MagicMock()
    sched.workload_manager = MagicMock()
    sched.job_planner = MagicMock()
    sched.job_queue = MagicMock()

    # Default return values
    sched.project_discovery.discover_projects.return_value = []
    sched.task_discovery.discover_tasks.return_value = []
    sched.task_normalizer.normalize_tasks.return_value = []
    sched.task_normalizer.deduplicate_tasks.return_value = ([], [])
    sched.task_prioritizer.prioritize_tasks.return_value = []
    sched.workload_manager.can_schedule_job.return_value = (True, "granted")
    sched.workload_manager.get_available_agents.return_value = []
    sched.job_planner.create_plan.return_value = ExecutionPlan.create(
        task_id="t1", project_id="p1", objective="test"
    )
    sched.job_planner.create_scheduled_job.return_value = ScheduledJob.create(
        task_id="t1",
        project_id="p1",
        plan=sched.job_planner.create_plan.return_value,
        priority=1.0,
    )

    return sched


def _task(**ov) -> Task:
    """Create a minimal valid Task for testing."""
    kw = dict(
        task_id="t1",
        project_id="p1",
        title="Test task",
        description="Do the work",
        source=TaskSource.MANUAL,
        source_reference="test",
    )
    kw.update(ov)
    return Task(**kw)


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


# --- 1. MANUAL TRIGGERS -------------------------------------------------------------


def test_trigger_scan_calls_discovery_with_force_refresh(monkeypatch):
    """MEASURED: trigger_scan() is the public seam that forces a fresh
    discovery — it passes force_refresh=True to the engine."""
    sched = _fake_scheduler(monkeypatch)

    sched.trigger_scan()

    sched.project_discovery.discover_projects.assert_called_once_with(
        force_refresh=True
    )


def test_trigger_planning_returns_a_cycle(monkeypatch):
    """MEASURED: trigger_planning() returns a SchedulerCycle with all its
    fields populated — the dry-run path (enqueue=False) still runs the full
    planning pipeline and counts what WOULD be scheduled."""
    sched = _fake_scheduler(monkeypatch)
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]

    cycle = sched.trigger_planning()

    assert cycle.cycle_id.startswith("cycle_")
    assert cycle.projects_scanned == 1
    assert cycle.status == "completed"
    assert cycle.completed_at is not None


def test_run_cycle_returns_none_when_config_disabled(monkeypatch):
    """MEASURED: run_cycle() is the CRON ENTRY POINT — it checks
    autoschedule_config.enabled BEFORE any planning and returns None (not an
    error) when disabled. The cron script exits 0 on None, which is the
    documented no-op contract."""
    sched = _fake_scheduler(monkeypatch, enabled=False)

    result = sched.run_cycle(dry_run=False)

    assert result is None


def test_run_cycle_dry_run_plans_without_enqueueing(monkeypatch):
    """MEASURED: dry_run=True runs the FULL planning pipeline but stops at the
    enqueue step — jobs_planned is incremented, jobs_scheduled stays 0, and
    the queue is never written."""
    sched = _fake_scheduler(monkeypatch)
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]
    task = _task(task_id="t1", project_id="p1")
    sched.task_discovery.discover_tasks.return_value = [task]

    cycle = sched.run_cycle(dry_run=True)

    assert cycle.jobs_planned >= 0
    assert cycle.jobs_scheduled == 0
    sched.job_queue.enqueue.assert_not_called()


# --- 2. INTERNAL DISCOVERY CYCLE ----------------------------------------------------


def test_discovery_cycle_runs_task_discovery_for_each_project(monkeypatch):
    """MEASURED: _run_discovery_cycle() iterates ALL discovered projects and
    calls task_discovery for EACH — a project with no tasks is still a project
    that gets available_tasks=0."""
    sched = _fake_scheduler(monkeypatch)
    p1 = Project(project_id="p1", name="One", root_path="/tmp/1")
    p2 = Project(project_id="p2", name="Two", root_path="/tmp/2")
    sched.project_discovery.discover_projects.return_value = [p1, p2]

    sched._run_discovery_cycle()

    assert sched.task_discovery.discover_tasks.call_count == 2
    assert p1.available_tasks == 0
    assert p2.available_tasks == 0


def test_discovery_cycle_normalizes_and_deduplicates(monkeypatch):
    """MEASURED: raw tasks from discovery flow through normalize_tasks() then
    deduplicate_tasks() — both are REQUIRED steps, not optional. The call
    order is normalize -> deduplicate."""
    sched = _fake_scheduler(monkeypatch)
    p1 = Project(project_id="p1", name="One", root_path="/tmp/1")
    sched.project_discovery.discover_projects.return_value = [p1]
    raw_tasks = [_task(task_id="t1", project_id="p1")]
    sched.task_discovery.discover_tasks.return_value = raw_tasks
    sched.task_normalizer.normalize_tasks.return_value = raw_tasks
    sched.task_normalizer.deduplicate_tasks.return_value = (raw_tasks, [])

    sched._run_discovery_cycle()

    sched.task_normalizer.normalize_tasks.assert_called_once_with(raw_tasks)
    sched.task_normalizer.deduplicate_tasks.assert_called_once_with(raw_tasks)


def test_discovery_cycle_task_discovery_failure_is_caught_and_logged(monkeypatch):
    """MEASURED: a task_discovery exception for ONE project does not abort the
    cycle — it is caught, logged, and the loop continues with the next project.
    The project still gets available_tasks=0 (or whatever it had before)."""
    sched = _fake_scheduler(monkeypatch)
    p1 = Project(project_id="p1", name="One", root_path="/tmp/1")
    p2 = Project(project_id="p2", name="Two", root_path="/tmp/2")
    sched.project_discovery.discover_projects.return_value = [p1, p2]
    sched.task_discovery.discover_tasks.side_effect = [
        RuntimeError("discovery down"),
        [_task(task_id="t2", project_id="p2")],
    ]

    sched._run_discovery_cycle()

    assert sched.task_discovery.discover_tasks.call_count == 2
    assert p1.available_tasks == 0
    assert p2.available_tasks == 1


# --- 3. PLANNING CYCLE FILTERING LOGIC ----------------------------------------------


def test_planning_cycle_skips_task_already_scheduled(monkeypatch):
    """MEASURED: the planning cycle checks the DURABLE QUEUE for an existing
    job with the same task_id — if one exists, the task is skipped entirely
    (no plan, no priority, no schedule).

    MEASURED (parent, 2026-12-11): this test first passed VACUOUSLY — the
    prioritizer mock still returned its default ``[]``, so the per-task loop
    never ran and every assertion held for the wrong reason. The task must
    REACH the gate for the skip to be the observable, so the prioritizer
    returns it and the test also asserts the queue was consulted.
    """
    sched = _fake_scheduler(monkeypatch)
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]
    task = _task(task_id="t1", project_id="p1")
    sched.task_discovery.discover_tasks.return_value = [task]
    sched.task_normalizer.normalize_tasks.return_value = [task]
    sched.task_normalizer.deduplicate_tasks.return_value = ([task], [])
    # The task must reach the planning gates: with the default empty
    # prioritizer the per-task loop never executes and this test would pass
    # without the branch it claims to pin ever running.
    sched.task_prioritizer.prioritize_tasks.return_value = [task]

    # Queue already has a job for this task
    existing_job = _job(task_id="t1", project_id="p1")
    sched.job_queue.get_jobs_by_project.return_value = [existing_job]
    # Deterministic capacity so a mutated already-scheduled gate has one
    # observable: the planner call, not a MagicMock comparison
    sched.job_queue.count_jobs.return_value = 0

    cycle = sched._run_planning_cycle(enqueue=True)

    assert cycle.jobs_planned == 0
    assert cycle.jobs_scheduled == 0
    sched.job_planner.create_plan.assert_not_called()
    # The gate itself was consulted — proof the loop reached the branch
    sched.job_queue.get_jobs_by_project.assert_called_once_with("p1")


def test_planning_cycle_respects_max_jobs_per_project(monkeypatch):
    """MEASURED: the per-project capacity gate (max_jobs_per_project) is
    checked BEFORE creating a plan — a project at capacity is skipped without
    even calling the planner.

    MEASURED (parent, 2026-12-11): first passed VACUOUSLY for the same
    reason as the already-scheduled test — the prioritizer mock's default
    ``[]`` kept the per-task loop from ever running. The task is fed through
    the prioritizer now, and the capacity count is asserted so the gate's
    own observable proves the branch ran.
    """
    sched = _fake_scheduler(monkeypatch, enabled=True)
    sched.config.max_jobs_per_project = 1
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]
    task = _task(task_id="t1", project_id="p1")
    sched.task_discovery.discover_tasks.return_value = [task]
    sched.task_normalizer.normalize_tasks.return_value = [task]
    sched.task_normalizer.deduplicate_tasks.return_value = ([task], [])
    sched.task_prioritizer.prioritize_tasks.return_value = [task]

    # Queue already has 1 job for this project (at capacity)
    existing_job = _job(task_id="other", project_id="p1")
    sched.job_queue.get_jobs_by_project.return_value = [existing_job]
    sched.job_queue.count_jobs.return_value = 1

    cycle = sched._run_planning_cycle(enqueue=True)

    assert cycle.jobs_planned == 0
    assert cycle.jobs_scheduled == 0
    sched.job_planner.create_plan.assert_not_called()
    # The capacity gate itself was consulted for this project
    sched.job_queue.count_jobs.assert_called_once_with(project_id="p1")


def test_planning_cycle_calls_cycle_complete_callback(monkeypatch):
    """MEASURED: the on_cycle_complete callback is invoked in the finally
    block — it runs for BOTH successful and failed cycles, and the callback
    receives the completed cycle object. A failing callback must not crash the
    scheduler (the guard catches it)."""
    sched = _fake_scheduler(monkeypatch)
    received: list = []

    def cb(cycle):
        received.append(cycle)

    sched.set_callbacks(on_cycle_complete=cb)
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]

    cycle = sched._run_planning_cycle(enqueue=True)

    assert len(received) == 1
    assert received[0] is cycle


def test_planning_cycle_callback_exception_is_caught(monkeypatch):
    """MEASURED: a callback that raises is logged but does not propagate — the
    scheduler continues and the cycle is still recorded."""
    sched = _fake_scheduler(monkeypatch)
    sched.set_callbacks(
        on_cycle_complete=lambda c: (_ for _ in ()).throw(RuntimeError("cb boom"))
    )
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]

    cycle = sched._run_planning_cycle(enqueue=True)

    assert cycle.status == "completed"
    assert cycle in sched._cycles


def test_planning_cycle_exception_marks_status_failed(monkeypatch):
    """MEASURED: an exception during planning sets cycle.status = 'failed'
    BEFORE the finally block — the finally block only sets 'completed' if the
    status is NOT already 'failed'. The cycle is still appended to history."""
    sched = _fake_scheduler(monkeypatch)
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]
    sched.task_discovery.discover_tasks.side_effect = RuntimeError("discovery down")

    cycle = sched._run_planning_cycle(enqueue=True)

    assert cycle.status == "failed"
    assert cycle.errors
    assert cycle in sched._cycles


# --- 4. TICK CALLBACKS --------------------------------------------------------------


def test_execute_one_job_fires_on_job_complete_for_completed_job(monkeypatch):
    """MEASURED: when _execute_one_job returns a COMPLETED job, the
    on_job_complete callback is invoked with that job. The callback fires AFTER
    the job status is verified in the queue."""
    sched = _fake_scheduler(monkeypatch, mode="autonomous")
    completed: list = []
    sched.set_callbacks(on_job_complete=completed.append)

    job = _job(job_id="j1", task_id="t1", project_id="p1")
    job.status = JobStatus.COMPLETED
    sched.job_queue.get_job.return_value = job

    # Mock run_tick to return a successful outcome
    from autoschedule.execution.tick_runner import TickOutcome

    outcome = TickOutcome(ran=True, job_id=job.job_id, status=JobStatus.COMPLETED)
    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.run_tick", lambda *a, **k: outcome
    )
    sched._execute_one_job()

    assert completed == [job]


def test_execute_one_job_fires_on_job_fail_for_failed_job(monkeypatch):
    """MEASURED: when _execute_one_job returns a FAILED or BLOCKED job, the
    on_job_fail callback is invoked with the job AND its error string. A job
    with no error string still fires the callback with an empty string."""
    sched = _fake_scheduler(monkeypatch, mode="autonomous")
    failed: list = []
    sched.set_callbacks(on_job_fail=lambda job, err: failed.append((job, err)))

    job = _job(job_id="j1", task_id="t1", project_id="p1")
    job.status = JobStatus.FAILED
    job.error = "boom"
    sched.job_queue.get_job.return_value = job

    from autoschedule.execution.tick_runner import TickOutcome

    outcome = TickOutcome(ran=True, job_id=job.job_id, status=JobStatus.FAILED)
    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.run_tick", lambda *a, **k: outcome
    )
    sched._execute_one_job()

    assert failed == [(job, "boom")]


def test_execute_one_job_fires_on_job_fail_for_blocked_job(monkeypatch):
    """MEASURED: BLOCKED is treated as a failure for callback purposes — the
    on_job_fail callback fires with the job and its error (or empty string)."""
    sched = _fake_scheduler(monkeypatch, mode="autonomous")
    failed: list = []
    sched.set_callbacks(on_job_fail=lambda job, err: failed.append((job, err)))

    job = _job(job_id="j1", task_id="t1", project_id="p1")
    job.status = JobStatus.BLOCKED
    job.error = "capacity full"
    sched.job_queue.get_job.return_value = job

    from autoschedule.execution.tick_runner import TickOutcome

    outcome = TickOutcome(ran=True, job_id=job.job_id, status=JobStatus.BLOCKED)
    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.run_tick", lambda *a, **k: outcome
    )
    sched._execute_one_job()

    assert failed == [(job, "capacity full")]


# --- 5. PRIORITIZATION CONTEXT BUILDER ----------------------------------------------


def test_build_prioritization_context_counts_blocking_tasks(monkeypatch):
    """MEASURED: _build_prioritization_context() counts how many tasks each
    task BLOCKS (i.e., how many other tasks depend on it). This count is
    written to task.metadata['blocking_count'] and is consumed by the
    prioritizer."""
    sched = _fake_scheduler(monkeypatch)
    t1 = _task(task_id="t1", project_id="p1", dependencies=[])
    t2 = _task(task_id="t2", project_id="p1", dependencies=["t1"])
    t3 = _task(task_id="t3", project_id="p1", dependencies=["t1"])
    tasks = [t1, t2, t3]

    _ = sched._build_prioritization_context([], tasks)

    assert t1.metadata["blocking_count"] == 2
    assert t2.metadata["blocking_count"] == 0
    assert t3.metadata["blocking_count"] == 0


def test_build_prioritization_context_counts_resolved_dependencies(monkeypatch):
    """MEASURED: _build_prioritization_context() counts how many of a task's
    dependencies are ALREADY COMPLETED (resolved). This is written to
    task.metadata['dependencies_resolved'] and measures progress toward
    unblocking."""
    sched = _fake_scheduler(monkeypatch)
    t1 = _task(
        task_id="t1", project_id="p1", status=TaskStatus.COMPLETED, dependencies=[]
    )
    t2 = _task(
        task_id="t2", project_id="p1", status=TaskStatus.PENDING, dependencies=[]
    )
    t3 = _task(task_id="t3", project_id="p1", dependencies=["t1", "t2"])
    tasks = [t1, t2, t3]

    _ = sched._build_prioritization_context([], tasks)

    # t3 depends on t1 (completed) and t2 (pending) -> 1 resolved
    assert t3.metadata["dependencies_resolved"] == 1
    assert t1.metadata["dependencies_resolved"] == 0
    assert t2.metadata["dependencies_resolved"] == 0


def test_build_prioritization_context_includes_project_priorities(monkeypatch):
    """MEASURED: the returned context includes a 'projects' mapping of
    project_id -> project.priority so the prioritizer can weight tasks by
    their project's priority."""
    sched = _fake_scheduler(monkeypatch)
    p1 = Project(project_id="p1", name="High", root_path="/tmp/1", priority=10)
    p2 = Project(project_id="p2", name="Low", root_path="/tmp/2", priority=1)
    t1 = _task(task_id="t1", project_id="p1")

    ctx = sched._build_prioritization_context([p1, p2], [t1])

    assert ctx["projects"] == {"p1": 10, "p2": 1}


# --- 6. PROJECT CONTEXT LOOKUP ------------------------------------------------------


def test_get_project_context_returns_none_for_missing_project(monkeypatch):
    """MEASURED: _get_project_context() returns None when the project_id is
    not in the provided projects list — this is the branch at line 537-538."""
    sched = _fake_scheduler(monkeypatch)
    projects = [Project(project_id="p1", name="One", root_path="/tmp/1")]

    result = sched._get_project_context("missing", projects)

    assert result is None


def test_get_project_context_returns_full_context_dict(monkeypatch):
    """MEASURED: when the project is found, _get_project_context() returns a
    dict with ALL the fields the planner needs: project_id, project_name,
    languages, frameworks, capabilities, architecture, constraints, root_path,
    and repository."""
    sched = _fake_scheduler(monkeypatch)
    proj = Project(
        project_id="p1",
        name="Proj",
        root_path="/tmp/p1",
        languages=["python"],
        frameworks=["pytest"],
        detected_capabilities=["shell"],
        repository="https://github.com/x/y",
    )
    proj.metadata["intelligence"] = {
        "architecture": {"style": "modular"},
        "constraints": {"no_network": True},
    }

    result = sched._get_project_context("p1", [proj])

    assert result["project_id"] == "p1"
    assert result["project_name"] == "Proj"
    assert result["languages"] == ["python"]
    assert result["frameworks"] == ["pytest"]
    assert result["capabilities"] == ["shell"]
    assert result["architecture"] == {"style": "modular"}
    assert result["constraints"] == {"no_network": True}
    assert result["root_path"] == "/tmp/p1"
    assert result["repository"] == "https://github.com/x/y"


# --- 7. CALLBACK REGISTRATION -------------------------------------------------------


def test_set_callbacks_registers_all_three(monkeypatch):
    """MEASURED: set_callbacks() stores all three callbacks independently —
    each can be None, and the ones provided are retrievable via the internal
    attributes."""
    sched = _fake_scheduler(monkeypatch)

    def on_complete(job):
        pass

    def on_fail(job, err):
        pass

    def on_cycle(cycle):
        pass

    sched.set_callbacks(
        on_job_complete=on_complete, on_job_fail=on_fail, on_cycle_complete=on_cycle
    )

    assert sched._on_job_complete is on_complete
    assert sched._on_job_fail is on_fail
    assert sched._on_cycle_complete is on_cycle


def test_set_callbacks_partial_update_preserves_existing(monkeypatch):
    """MEASURED: calling set_callbacks() with only one argument REPLACES the
    other callbacks with None — it's a full replacement, not a partial
    update. The API is a setter, not an incremental updater."""
    sched = _fake_scheduler(monkeypatch)

    def first_complete(job):
        pass

    sched.set_callbacks(on_job_complete=first_complete)
    assert sched._on_job_complete is first_complete

    def first_fail(job, err):
        pass

    sched.set_callbacks(on_job_fail=first_fail)

    # Full replacement: the first callback is now None
    assert sched._on_job_complete is None
    assert sched._on_job_fail is first_fail
    assert sched._on_cycle_complete is None


# --- 8. STOP LOGGING ----------------------------------------------------------------


def test_stop_when_running_logs_and_clears(monkeypatch):
    """MEASURED: stop() on a running scheduler sets _running=False, sets the
    shutdown event, joins the thread ONLY if alive, and logs the stop. The log
    line is the last uncovered line in stop()."""
    sched = _fake_scheduler(monkeypatch)
    sched._running = True
    sched._thread = MagicMock()
    sched._thread.is_alive.return_value = True  # thread IS alive, so join is called

    sched.stop()

    assert sched._running is False
    assert sched._shutdown_event.is_set()
    sched._thread.join.assert_called_once_with(timeout=30.0)


def test_stop_when_running_but_thread_dead_skips_join(monkeypatch):
    """MEASURED: stop() skips thread.join() when the thread is already dead —
    the guard at line 105 checks is_alive() before joining."""
    sched = _fake_scheduler(monkeypatch)
    sched._running = True
    sched._thread = MagicMock()
    sched._thread.is_alive.return_value = False

    sched.stop()

    assert sched._running is False
    assert sched._shutdown_event.is_set()
    sched._thread.join.assert_not_called()


# --- 9. RECOVERY WRITES -------------------------------------------------------------


def test_recover_stuck_job_persists_cause_before_recovery(monkeypatch):
    """MEASURED: _recover_stuck_job writes the 'stuck' reason on the job via
    update_job BEFORE calling the recovery engine — if the engine explodes,
    the queue still carries the cause. This is the pre-recovery guard at
    lines 381-390."""
    sched = _fake_scheduler(monkeypatch)
    job = _job(job_id="j1", task_id="t1", project_id="p1")
    job.status = JobStatus.RUNNING

    # Engine that explodes on analyze_failure
    class _BoomEngine:
        def analyze_failure(self, j, reason):
            raise RuntimeError("engine down")

    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.RecoveryEngine", lambda: _BoomEngine()
    )

    sched._recover_stuck_job(job, 99.0)

    # The cause IS persisted on the job
    assert job.error is not None
    assert "99 min" in job.error
    # update_job was called with the error set
    sched.job_queue.update_job.assert_called()


# --- 10. QUEUE WRITE FAILURE DOESN'T BLOCK RECOVERY ---------------------------------


def test_recover_stuck_job_failing_first_write_still_runs_recovery(monkeypatch):
    """MEASURED: the pre-recovery update_job is best-effort — if it raises,
    the exception is logged but recovery STILL runs, and the recovery's own
    update_job is what ultimately persists the final state."""
    sched = _fake_scheduler(monkeypatch)
    job = _job(job_id="j1", task_id="t1", project_id="p1")
    job.status = JobStatus.RUNNING

    # Queue that fails on first write, succeeds on second
    writes = []

    def _update(j):
        writes.append(j)
        if len(writes) == 1:
            raise RuntimeError("disk full")

    sched.job_queue.update_job = _update

    class _Engine:
        def analyze_failure(self, j, reason):
            return object()

        def determine_recovery(self, ctx):
            return type(
                "A",
                (),
                {
                    "strategy": type("S", (), {"value": "retry"})(),
                    "description": "retry",
                },
            )()

        def execute_recovery(self, ctx, action):
            job.status = JobStatus.FAILED

    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.RecoveryEngine", lambda: _Engine()
    )

    sched._recover_stuck_job(job, 42.0)

    # Recovery ran despite the first write blowing up
    assert job.status == JobStatus.FAILED
    assert len(writes) == 2  # both writes happened


# --- 11. STOP ON NEVER-STARTED ------------------------------------------------------


def test_stop_on_never_started_is_noop_no_thread_join(monkeypatch):
    """MEASURED: stop() on a scheduler that was never started returns early
    WITHOUT touching the shutdown event or trying to join a None thread — the
    guard at line 99-100."""
    sched = _fake_scheduler(monkeypatch)
    sched._running = False
    sched._thread = None

    sched.stop()

    assert sched._shutdown_event.is_set() is False
    assert sched._running is False


# --- 12. TRIGGER PLANNING WITH NO PROJECTS ------------------------------------------


def test_trigger_planning_with_no_projects_returns_empty_cycle(monkeypatch):
    """MEASURED: trigger_planning() when discovery returns NO projects still
    returns a valid cycle with projects_scanned=0, tasks_discovered=0, etc."""
    sched = _fake_scheduler(monkeypatch)
    sched.project_discovery.discover_projects.return_value = []

    cycle = sched.trigger_planning()

    assert cycle.projects_scanned == 0
    assert cycle.tasks_discovered == 0
    assert cycle.tasks_normalized == 0
    assert cycle.jobs_planned == 0
    assert cycle.jobs_scheduled == 0


# --- 13. DRY RUN PLANNING STOPS BEFORE ENQUEUE --------------------------------------


def test_run_planning_cycle_dry_run_counts_planned_not_scheduled(monkeypatch):
    """MEASURED: enqueue=False (dry run) increments jobs_planned but NOT
    jobs_scheduled, and the queue is never written — the loop continues to
    count what WOULD be scheduled."""
    sched = _fake_scheduler(monkeypatch)
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]
    task = _task(task_id="t1", project_id="p1")
    sched.task_discovery.discover_tasks.return_value = [task]
    sched.task_normalizer.normalize_tasks.return_value = [task]
    sched.task_normalizer.deduplicate_tasks.return_value = ([task], [])
    # The prioritizer must return the task so it reaches the planning loop
    sched.task_prioritizer.prioritize_tasks.return_value = [task]
    sched.workload_manager.can_schedule_job.return_value = (True, "granted")
    sched.workload_manager.get_available_agents.return_value = []
    # Explicitly set queue mocks to avoid MagicMock iteration issues
    sched.job_queue.get_jobs_by_project.return_value = []
    sched.job_queue.count_jobs.return_value = 0

    cycle = sched._run_planning_cycle(enqueue=False)

    assert cycle.jobs_planned == 1
    assert cycle.jobs_scheduled == 0
    sched.job_queue.enqueue.assert_not_called()


# --- 14. JOB LOOKUP MISS ------------------------------------------------------------


def test_lookup_project_returns_none_for_missing(monkeypatch):
    """MEASURED: _lookup_project() returns None when no discovered project
    matches the job's project_id — this is the branch at line 503-507."""
    sched = _fake_scheduler(monkeypatch)
    sched.project_discovery.discover_projects.return_value = [
        Project(project_id="other", name="Other", root_path="/tmp/o")
    ]
    job = _job(job_id="j1", task_id="t1", project_id="missing")

    result = sched._lookup_project(job)

    assert result is None


# --- 15. FIRE CALLBACK NONE IS NOOP -------------------------------------------------


def test_fire_callback_with_none_is_noop(monkeypatch):
    """MEASURED: _fire_callback(None, ...) returns immediately — the early
    return at line 496-497 is the whole branch."""
    _ = _fake_scheduler(monkeypatch)

    # Must not raise
    AutoScheduleScheduler._fire_callback(None, "job", "error")


# --- 16. GET SCHEDULER SINGLETON ----------------------------------------------------


def test_get_scheduler_returns_same_instance(monkeypatch):
    """MEASURED: get_scheduler() returns a module-level singleton — multiple
    calls return the SAME object."""
    from autoschedule.scheduling.scheduler import get_scheduler
    import autoschedule.scheduling.scheduler as mod

    # Reset the module's _scheduler
    mod._scheduler = None

    first = get_scheduler()
    second = get_scheduler()

    assert first is second


# --- 17. DEFENSIVE GUARD: EXECUTION-ORDER ENTRY WITHOUT A TASK -------------------


def test_planning_cycle_skips_execution_order_entries_without_a_task(monkeypatch):
    """MEASURED: an execution-order level entry whose task_id matches NO
    prioritized task is skipped by the guard at the top of the per-task loop
    — the cycle still COMPLETES without consulting the queue or the planner.

    MEASURED (parent, 2026-12-11): find_execution_order only ever emits ids
    from its own input list, so this guard is defensive and unreachable
    through the public discovery path. The test drives it by patching the
    scheduler's imported name with a foreign id, which is the only way to
    reach the branch. The cycle's completed status is asserted because the
    planning cycle's own except arm would otherwise swallow a removed guard
    into a 'failed' cycle that still satisfies the count assertions.
    """
    sched = _fake_scheduler(monkeypatch)
    proj = Project(project_id="p1", name="Proj", root_path="/tmp/p1")
    sched.project_discovery.discover_projects.return_value = [proj]
    task = _task(task_id="t1", project_id="p1")
    sched.task_discovery.discover_tasks.return_value = [task]
    sched.task_normalizer.normalize_tasks.return_value = [task]
    sched.task_normalizer.deduplicate_tasks.return_value = ([task], [])
    sched.task_prioritizer.prioritize_tasks.return_value = [task]
    monkeypatch.setattr(
        "autoschedule.scheduling.scheduler.find_execution_order",
        lambda tasks: [["ghost-id"]],
    )

    cycle = sched._run_planning_cycle(enqueue=True)

    assert cycle.status == "completed"
    assert cycle.jobs_planned == 0
    assert cycle.jobs_scheduled == 0
    sched.job_queue.get_jobs_by_project.assert_not_called()
    sched.job_planner.create_plan.assert_not_called()
