"""The workload manager's reporting surface — snapshot, per-project counts,
wait-time estimate, rebalance report, and the heartbeat that takes an agent
offline mid-query. Iteration 30 covered the capacity DECISIONS; this covers
the numbers an operator reads and the interval/zero-division guards around
them.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from autoschedule.intelligence.workload_manager import (
    WorkloadConfig,
    WorkloadManager,
)
from autoschedule.models import (
    AgentProfile,
    AgentType,
    ExecutionPlan,
    JobStatus,
    ScheduledJob,
)


def _agent(agent_id: str = "agent_1", *, max_jobs: int = 2, **kw) -> AgentProfile:
    kwargs = dict(
        agent_id=agent_id,
        name=agent_id,
        type=AgentType.GENERAL,
        available_skills=["coding"],
        max_concurrent_jobs=max_jobs,
        status="available",
    )
    kwargs.update(kw)
    return AgentProfile(**kwargs)


def _job(
    project_id: str = "project_1", *, status=JobStatus.QUEUED, priority: float = 5.0
) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1", project_id=project_id, objective="work"
    )
    job = ScheduledJob.create(
        task_id="task_1", project_id=project_id, plan=plan, priority=priority
    )
    job.status = status
    return job


def _manager(**cfg) -> WorkloadManager:
    manager = WorkloadManager(WorkloadConfig(**cfg))
    return manager


# --- the snapshot -------------------------------------------------------------


def test_snapshot_counts_each_status_once():
    # The project limit (default 2) refuses assignment #3 in the same project,
    # so raise it for this count-shape test.
    manager = _manager(max_jobs_per_project=8)
    manager.register_agent(_agent("a", max_jobs=8))
    for status in (
        JobStatus.RUNNING,
        JobStatus.QUEUED,
        JobStatus.SCHEDULED,
        JobStatus.BLOCKED,
        JobStatus.FAILED,
    ):
        job = _job(status=status)
        assert manager.assign_job_to_agent(job, "a") is True

    snap = manager.get_workload_snapshot()

    assert snap.running_jobs == 1
    assert snap.blocked_jobs == 1
    assert snap.failed_jobs == 1
    # QUEUED and SCHEDULED both feed the "queued" bucket.
    assert snap.pending_tasks == 2


def test_snapshot_distinguishes_nothing_pending_from_scheduled():
    """MEASURED, REPORTED: pending_tasks and scheduled_tasks are the SAME
    len(queued_jobs) — the snapshot cannot tell a pending task from a scheduled
    one. Not a crash, but an operator reading 'pending' gets both."""
    manager = _manager()
    manager.register_agent(_agent("a"))
    job = _job(status=JobStatus.SCHEDULED)
    manager.assign_job_to_agent(job, "a")

    snap = manager.get_workload_snapshot()

    assert snap.pending_tasks == snap.scheduled_tasks == 1


def test_snapshot_zero_capacity_is_zero_not_a_crash():
    """No agents at all: the division has a guard, and it reads 0.0."""
    manager = _manager()

    snap = manager.get_workload_snapshot()

    assert snap.current_agent_workload == 0.0
    assert snap.total_agent_capacity == 0


def test_snapshot_workload_is_load_over_capacity():
    manager = _manager()
    manager.register_agent(_agent("a", max_jobs=4, current_jobs=2))

    snap = manager.get_workload_snapshot()

    assert snap.total_agent_capacity == 4
    assert snap.current_agent_workload == 0.5


def test_snapshot_counts_projects_not_jobs():
    manager = _manager()
    manager.register_agent(_agent("a", max_jobs=8))
    for i in range(3):
        manager.assign_job_to_agent(_job(project_id=f"p{i}"), "a")
    manager.assign_job_to_agent(_job(project_id="p0"), "a")

    snap = manager.get_workload_snapshot()

    assert snap.active_projects == 3


# --- per-project workload -----------------------------------------------------


def test_project_workload_breaks_down_by_status():
    manager = _manager(max_jobs_per_project=4)
    manager.register_agent(_agent("a", max_jobs=8))
    for status in (JobStatus.RUNNING, JobStatus.COMPLETED, JobStatus.FAILED):
        manager.assign_job_to_agent(_job(status=status), "a")

    load = manager.get_project_workload("project_1")

    assert load["project_id"] == "project_1"
    assert load["total_jobs"] == 3
    assert load["running"] == 1
    assert load["completed"] == 1
    assert load["failed"] == 1
    assert load["limit"] == 4
    assert load["utilization"] == 0.75


def test_project_workload_zero_limit_reports_zero():
    manager = _manager(max_jobs_per_project=0)

    load = manager.get_project_workload("project_1")

    assert load["utilization"] == 0


def test_project_workload_excludes_other_projects():
    manager = _manager()
    manager.register_agent(_agent("a", max_jobs=8))
    manager.assign_job_to_agent(_job(project_id="other"), "a")

    load = manager.get_project_workload("project_1")

    assert load["total_jobs"] == 0


# --- agent status ---------------------------------------------------------------


def test_agent_status_unknown_is_none():
    assert _manager().get_agent_status("nobody") is None


def test_agent_status_returns_the_operator_fields():
    manager = _manager()
    manager.register_agent(_agent("a", max_jobs=3, current_jobs=1))

    status = manager.get_agent_status("a")

    assert status["agent_id"] == "a"
    assert status["max_concurrent_jobs"] == 3
    assert status["current_jobs"] == 1
    assert status["available_skills"] == ["coding"]
    assert status["estimated_available_at"] is None


# --- wait time --------------------------------------------------------------------


def test_wait_time_zero_when_it_can_run_now():
    manager = _manager()
    manager.register_agent(_agent("a"))
    job = _job(status=JobStatus.PENDING)

    assert manager.estimate_wait_time(job) == timedelta(0)


def test_wait_time_none_when_nothing_ahead_of_it():
    """Cannot run (no agents) but the queue holds no same-or-higher priority
    work: there is nothing to wait FOR, so None rather than a guess."""
    manager = _manager()
    job = _job(status=JobStatus.PENDING, priority=9.0)

    assert manager.estimate_wait_time(job) is None


def test_wait_time_scales_with_queue_depth():
    manager = _manager(max_concurrent_jobs=2)
    manager.register_agent(_agent("a", max_jobs=0))  # block the "can run now" fast path
    job = _job(status=JobStatus.PENDING, priority=5.0)
    for _ in range(3):
        other = _job(status=JobStatus.QUEUED, priority=5.0)
        manager._jobs[other.job_id] = other

    wait = manager.estimate_wait_time(job)

    # 30 min * 3 queued / max(1, 2) = 45 minutes.
    assert wait == timedelta(minutes=45)


def test_lower_priority_queue_work_is_not_counted_ahead():
    manager = _manager(max_concurrent_jobs=1)
    manager.register_agent(_agent("a", max_jobs=0))
    job = _job(status=JobStatus.PENDING, priority=5.0)
    ahead = _job(status=JobStatus.QUEUED, priority=9.0)
    behind = _job(status=JobStatus.QUEUED, priority=1.0)
    manager._jobs[ahead.job_id] = ahead
    manager._jobs[behind.job_id] = behind

    wait = manager.estimate_wait_time(job)

    # Only the priority-9 job is ahead: 30 min * 1 / 1.
    assert wait == timedelta(minutes=30)


# --- rebalance ----------------------------------------------------------------------


def test_rebalance_reports_current_shape_not_a_migration():
    """MEASURED, REPORTED: rebalance_workload only REPORTS (jobs_migrated is
    always 0 — 'Could implement job migration here' is an unfinished contract),
    and it refuses twice within the configured interval. _last_rebalance starts
    at construction time, so the first call is inside the interval by design."""
    manager = _manager()
    manager._last_rebalance = 0.0  # the interval guard, measured
    manager.register_agent(_agent("busy", max_jobs=4, current_jobs=4))
    manager.register_agent(_agent("idle", max_jobs=4, current_jobs=0))

    report = manager.rebalance_workload()

    assert report["overloaded_agents"] == 1  # current > 80% of max
    assert report["underloaded_agents"] == 1  # current < 30% of max and available
    assert report["jobs_migrated"] == 0
    assert report["rebalanced"] is False


def test_rebalance_refuses_twice_within_the_interval():
    manager = _manager()

    first = manager.rebalance_workload()
    second = manager.rebalance_workload()

    # Even the FIRST call refuses: the timer starts at construction, not at
    # first use — the interval guard is not a "once after startup" thing.
    assert first == {"rebalanced": False, "reason": "Too soon since last rebalance"}
    assert second == {"rebalanced": False, "reason": "Too soon since last rebalance"}


# --- heartbeat ----------------------------------------------------------------------


def test_a_missed_heartbeat_takes_the_agent_offline_on_query():
    """The heartbeat is enforced inside get_available_agents: an expired agent
    is flipped to offline BY THE QUERY, then skipped. That mutation is the
    fail-closed behavior — without it a dead agent keeps accepting work."""
    manager = _manager(agent_heartbeat_timeout_seconds=300)
    manager.register_agent(_agent("stale"))
    # MEASURED: the guard only applies to an agent that HAS ever beaconed —
    # a never-beaconed agent is available. Set the timestamp in the past.
    manager._agents["stale"].estimated_available_at = datetime.now() - timedelta(
        seconds=1
    )

    available = manager.get_available_agents(["coding"])

    assert available == []
    assert manager._agents["stale"].status == "offline"


def test_an_agent_that_never_beaconed_is_available():
    """The other half, pinned so the guard above is not mistaken for a blanket
    requirement: no timestamp means nothing to expire."""
    manager = _manager(agent_heartbeat_timeout_seconds=0)

    manager.register_agent(_agent("fresh"))

    available = manager.get_available_agents(["coding"])

    assert [a.agent_id for a in available] == ["fresh"]


def test_update_heartbeat_keeps_the_agent_available():
    manager = _manager(agent_heartbeat_timeout_seconds=300)
    manager.register_agent(_agent("a"))

    manager.update_agent_heartbeat("a")

    assert manager.get_agent_status("a")["status"] == "available"
    assert manager.get_agent_status("a")["estimated_available_at"] is not None


def test_workload_score_is_ratio_scaled_and_capped():
    manager = _manager()
    half = _agent("half", max_jobs=4, current_jobs=2)
    over = _agent("over", max_jobs=2, current_jobs=3)
    zero = _agent("zero", max_jobs=0)

    assert manager._calculate_workload_score(half) == 50.0
    assert manager._calculate_workload_score(over) == 100.0  # capped
    assert manager._calculate_workload_score(zero) == 0.0  # zero-max guard


def test_available_agents_sort_least_loaded_first():
    manager = _manager()
    manager.register_agent(
        _agent("busy", max_jobs=4, current_jobs=3, workload_score=90.0)
    )
    manager.register_agent(
        _agent("idle", max_jobs=4, current_jobs=0, workload_score=10.0)
    )

    available = manager.get_available_agents(["coding"])

    assert [a.agent_id for a in available] == ["idle", "busy"]
