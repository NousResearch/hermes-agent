"""The durable SQLite job queue — enqueue/dequeue ordering, status queries, the
retry-pickup in get_next_job, count filters, retention cleanup, and the
per-home singleton. The baseline put this module at 55%; it is the only durable
state in the scheduler, so the ordering and the filter semantics ARE the
product behaviour.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta

import pytest

from autoschedule.models import ExecutionPlan, JobStatus, ScheduledJob
from autoschedule.scheduling.job_queue import JobQueue, JobQueueConfig, get_job_queue


def _plan(**ov) -> ExecutionPlan:
    kw = dict(
        plan_id="plan_1",
        task_id="task_1",
        project_id="proj_1",
        objective="do the work",
    )
    kw.update(ov)
    return ExecutionPlan(**kw)


def _job(**ov) -> ScheduledJob:
    kw = dict(task_id="task_1", project_id="proj_1", plan=_plan(), priority=5.0)
    kw.update(ov)
    return ScheduledJob.create(**kw)


@pytest.fixture
def queue(tmp_path):
    return JobQueue(JobQueueConfig(db_path=str(tmp_path / "jobs.db")))


# --- enqueue ---------------------------------------------------------------------------


def test_enqueue_persists_and_round_trips(queue):
    job = _job()
    job.started_at = datetime(2026, 1, 1, 12, 0, 0)
    job.completed_at = datetime(2026, 1, 1, 13, 0, 0)

    assert queue.enqueue(job) is True

    loaded = queue.get_job(job.job_id)
    assert loaded is not None
    assert loaded.job_id == job.job_id
    assert loaded.task_id == "task_1"
    assert loaded.project_id == "proj_1"
    assert loaded.plan.objective == "do the work"
    assert loaded.priority == 5.0
    assert loaded.status is JobStatus.PENDING
    assert loaded.started_at == datetime(2026, 1, 1, 12, 0, 0)
    assert loaded.completed_at == datetime(2026, 1, 1, 13, 0, 0)


def test_a_duplicate_job_id_is_refused(queue):
    """MEASURED, REPORTED: the second enqueue of the SAME id raises
    IntegrityError, which is caught and logged as a WARNING. It returns False —
    no exception, no crash — but the caller gets no error detail beyond the
    log line."""
    job = _job()

    assert queue.enqueue(job) is True
    assert queue.enqueue(job) is False
    assert queue.count_jobs() == 1


def test_enqueue_preserves_the_nested_state_dicts(queue):
    job = _job()
    job.execution_state = {"step": 2, "note": "halfway"}
    job.verification_state = {"lint": "pass"}
    job.logs = ["started", "step 1"]
    job.artifacts = ["out.txt"]
    job.dependencies = ["job_other"]
    queue.enqueue(job)

    loaded = queue.get_job(job.job_id)

    assert loaded.execution_state == {"step": 2, "note": "halfway"}
    assert loaded.verification_state == {"lint": "pass"}
    assert loaded.logs == ["started", "step 1"]
    assert loaded.artifacts == ["out.txt"]
    assert loaded.dependencies == ["job_other"]


def test_optional_fields_round_trip_as_none(queue):
    job = _job()  # agent/model/harness/error/approval unset
    queue.enqueue(job)

    loaded = queue.get_job(job.job_id)

    assert loaded.agent_id is None
    assert loaded.model_id is None
    assert loaded.harness_id is None
    assert loaded.error is None
    assert loaded.approval_state is None
    assert loaded.trace_id == job.trace_id


# --- dequeue ordering ---------------------------------------------------------------------


def test_dequeue_orders_by_priority_then_created(queue):
    """MEASURED, REPORTED: dequeue()'s DEFAULT status is QUEUED, not PENDING —
    so a queue of freshly created (PENDING) jobs dequeues as EMPTY. The
    default and the create-default disagree on what a new job is."""
    early = _job(priority=1.0, status=JobStatus.QUEUED)
    queue.enqueue(early)
    time.sleep(0.01)
    late = _job(priority=9.0, status=JobStatus.QUEUED)
    queue.enqueue(late)
    time.sleep(0.01)
    same_priority = _job(priority=5.0, status=JobStatus.QUEUED)
    queue.enqueue(same_priority)

    got = queue.dequeue(limit=10)

    assert [j.job_id for j in got] == [late.job_id, same_priority.job_id, early.job_id]


def test_fresh_pending_jobs_are_invisible_to_the_default_dequeue(queue):
    assert queue.enqueue(_job()) is True
    assert queue.dequeue() == []
    assert [j.job_id for j in queue.dequeue(status=JobStatus.PENDING)] != []


def test_dequeue_filters_by_status(queue):
    queued = _job(status=JobStatus.QUEUED)
    running = _job(status=JobStatus.RUNNING)
    queue.enqueue(queued)
    queue.enqueue(running)

    assert [j.job_id for j in queue.dequeue()] == [queued.job_id]
    assert [j.job_id for j in queue.dequeue(status=JobStatus.RUNNING)] == [
        running.job_id
    ]


def test_dequeue_honours_the_limit(queue):
    for _ in range(5):
        queue.enqueue(_job(status=JobStatus.QUEUED))

    assert len(queue.dequeue(limit=2)) == 2


def test_dequeue_of_an_empty_queue_is_empty(queue):
    assert queue.dequeue() == []


# --- status queries --------------------------------------------------------------------


def test_get_jobs_by_status_and_by_project(queue):
    a = _job(project_id="proj_a", status=JobStatus.COMPLETED)
    b = _job(project_id="proj_b", status=JobStatus.COMPLETED)
    c = _job(project_id="proj_a", status=JobStatus.FAILED)
    for job in (a, b, c):
        queue.enqueue(job)

    assert {j.job_id for j in queue.get_jobs_by_status(JobStatus.COMPLETED)} == {
        a.job_id,
        b.job_id,
    }
    assert {j.job_id for j in queue.get_jobs_by_project("proj_a")} == {
        a.job_id,
        c.job_id,
    }


def test_get_running_jobs_delegates_to_the_status_query(queue):
    job = _job(status=JobStatus.RUNNING)
    queue.enqueue(job)

    assert [j.job_id for j in queue.get_running_jobs()] == [job.job_id]


def test_get_next_job_picks_the_highest_priority_runnable(queue):
    low = _job(priority=1.0)
    high = _job(priority=8.0)
    for job in (low, high):
        queue.enqueue(job)

    assert queue.get_next_job().job_id == high.job_id


def test_get_next_job_ignores_completed_and_running(queue):
    """Only PENDING/QUEUED/RETRYING are runnable; a queue of DONE work has no
    next job even though the rows are all there."""
    queue.enqueue(_job(status=JobStatus.COMPLETED, priority=100.0))
    queue.enqueue(_job(status=JobStatus.RUNNING, priority=99.0))

    assert queue.get_next_job() is None


def test_retrying_counts_as_runnable(queue):
    """The recovery engine marks a job RETRYING for another attempt; the
    scheduler tick must re-pick it, so RETRYING is in the runnable set."""
    job = _job(status=JobStatus.RETRYING)
    queue.enqueue(job)

    assert queue.get_next_job().job_id == job.job_id


def test_get_next_job_on_an_empty_queue_is_none(queue):
    assert queue.get_next_job() is None


def test_get_pending_jobs_excludes_retrying(queue):
    """MEASURED, REPORTED: get_pending_jobs covers PENDING and QUEUED only, so a
    RETRYING job does NOT appear — while get_next_job DOES pick it. The two
    'what is runnable' views disagree about RETRYING."""
    pending = _job(status=JobStatus.PENDING)
    retrying = _job(status=JobStatus.RETRYING, priority=99.0)
    queue.enqueue(pending)
    queue.enqueue(retrying)

    assert {j.job_id for j in queue.get_pending_jobs()} == {pending.job_id}
    assert queue.get_next_job().job_id == retrying.job_id


def test_equal_priority_is_broken_by_oldest_first(queue):
    """Both runnable paths order by `created_at ASC`: at equal priority the
    OLDEST job goes first, not the newest."""
    first = _job(status=JobStatus.PENDING, priority=5.0)
    queue.enqueue(first)
    time.sleep(0.01)
    second = _job(status=JobStatus.PENDING, priority=5.0)
    queue.enqueue(second)

    assert queue.get_next_job().job_id == first.job_id
    assert [j.job_id for j in queue.get_pending_jobs()] == [first.job_id, second.job_id]


def test_get_pending_jobs_filters_by_project(queue):
    a = _job(project_id="proj_a")
    b = _job(project_id="proj_b")
    queue.enqueue(a)
    queue.enqueue(b)

    assert [j.job_id for j in queue.get_pending_jobs(project_id="proj_a")] == [a.job_id]


def test_get_pending_jobs_honours_the_limit(queue):
    for _ in range(4):
        queue.enqueue(_job())

    assert len(queue.get_pending_jobs(limit=3)) == 3


def test_an_unknown_job_id_returns_none(queue):
    assert queue.get_job("nope") is None


def test_list_recent_is_bounded_and_priority_first(queue):
    """MEASURED, REPORTED: despite the name 'newest first', list_recent orders
    by `priority DESC, created_at ASC` — the same OLDEST-first tie-break as the
    runnable queries, and across ALL statuses. The 'recent' in the docstring is
    about the LIMIT, not the row order."""
    ids = []
    for i in range(3):
        job = _job(task_id=f"task_{i}")
        ids.append(job.job_id)
        queue.enqueue(job)
        time.sleep(0.01)

    recent = queue.list_recent(limit=2)

    assert len(recent) == 2
    assert {j.job_id for j in recent} == set(ids[:2])


def test_list_recent_spans_every_status(queue):
    """Deliberately unfiltered: the interesting state is often the FAILED tail
    the runnable-only queries never return."""
    done = _job(status=JobStatus.COMPLETED)
    queue.enqueue(done)

    assert {j.job_id for j in queue.list_recent()} == {done.job_id}


def test_list_recent_orders_by_priority(queue):
    low = _job(priority=1.0)
    high = _job(priority=7.0)
    queue.enqueue(low)
    queue.enqueue(high)

    assert [j.job_id for j in queue.list_recent()] == [high.job_id, low.job_id]


# --- counting ----------------------------------------------------------------------------


def test_count_jobs_with_no_filters(queue):
    for _ in range(3):
        queue.enqueue(_job())

    assert queue.count_jobs() == 3


def test_count_jobs_by_status(queue):
    queue.enqueue(_job(status=JobStatus.QUEUED))
    queue.enqueue(_job(status=JobStatus.COMPLETED))

    assert queue.count_jobs(status=JobStatus.QUEUED) == 1
    assert queue.count_jobs(status=JobStatus.COMPLETED) == 1


def test_count_jobs_by_project(queue):
    queue.enqueue(_job(project_id="proj_a"))
    queue.enqueue(_job(project_id="proj_a"))
    queue.enqueue(_job(project_id="proj_b"))

    assert queue.count_jobs(project_id="proj_a") == 2


def test_count_jobs_combines_status_and_project(queue):
    queue.enqueue(_job(project_id="proj_a", status=JobStatus.QUEUED))
    queue.enqueue(_job(project_id="proj_a", status=JobStatus.COMPLETED))
    queue.enqueue(_job(project_id="proj_b", status=JobStatus.QUEUED))

    assert queue.count_jobs(status=JobStatus.QUEUED, project_id="proj_a") == 1


def test_count_jobs_on_an_empty_queue_is_zero(queue):
    assert queue.count_jobs() == 0


# --- retention cleanup ------------------------------------------------------------------------


def test_cleanup_removes_old_terminal_jobs(queue):
    old = _job(status=JobStatus.COMPLETED)
    old.completed_at = datetime.now() - timedelta(days=45)
    fresh = _job(status=JobStatus.COMPLETED)
    fresh.completed_at = datetime.now()
    for job in (old, fresh):
        queue.enqueue(job)

    removed = queue.cleanup_old_jobs()

    assert removed == 1
    assert queue.get_job(old.job_id) is None
    assert queue.get_job(fresh.job_id) is not None


def test_cleanup_keeps_non_terminal_jobs(queue):
    """A QUEUED job with an old completed_at is NOT deleted: only terminal
    statuses are eligible, so an in-flight job can never be reaped."""
    old_queued = _job(status=JobStatus.QUEUED)
    old_queued.completed_at = datetime.now() - timedelta(days=45)
    queue.enqueue(old_queued)

    assert queue.cleanup_old_jobs() == 0
    assert queue.get_job(old_queued.job_id) is not None


def test_cleanup_covers_every_terminal_status(queue):
    for status in (
        JobStatus.COMPLETED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
        JobStatus.BLOCKED,
    ):
        job = _job(status=status)
        job.completed_at = datetime.now() - timedelta(days=45)
        queue.enqueue(job)

    assert queue.cleanup_old_jobs() == 4
    assert queue.count_jobs() == 0


def test_cleanup_keeps_a_job_without_completed_at(queue):
    """A terminal job that never completed has NULL completed_at; the
    comparison `completed_at < cutoff` is NULL, so it survives."""
    never = _job(status=JobStatus.FAILED)
    queue.enqueue(never)

    assert queue.cleanup_old_jobs() == 0
    assert queue.count_jobs() == 1


def test_cleanup_on_an_empty_queue_is_zero(queue):
    assert queue.cleanup_old_jobs() == 0


def test_cleanup_respects_the_configured_retention(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "j.db"), retention_days=0))
    job = _job(status=JobStatus.COMPLETED)
    job.completed_at = datetime.now() - timedelta(seconds=1)
    queue.enqueue(job)

    assert queue.cleanup_old_jobs() == 1


# --- the per-home singleton --------------------------------------------------------------------


def test_the_singleton_is_shared_for_one_home():
    a = get_job_queue()
    b = get_job_queue()

    assert a is b


def test_the_singleton_cache_key_exists_and_is_keyed_by_path():
    from autoschedule.scheduling import job_queue as mod

    # The cache is keyed by resolved home; a wrong-profile write into the
    # FIRST home's DB was the bug this replaced.
    assert hasattr(mod, "_job_queues_by_home")
    assert isinstance(mod._job_queues_by_home, dict)
    assert hasattr(mod, "_job_queues_lock")


# --- schema -------------------------------------------------------------------------------


def test_the_schema_is_created_from_nothing(tmp_path):
    """A brand-new path must produce a usable queue, not a sqlite error."""
    db = tmp_path / "sub" / "jobs.db"
    db.parent.mkdir(parents=True)
    queue = JobQueue(JobQueueConfig(db_path=str(db)))

    assert queue.enqueue(_job()) is True
    assert queue.count_jobs() == 1


def test_a_reopened_queue_sees_the_persisted_jobs(tmp_path):
    db_path = str(tmp_path / "jobs.db")
    first = JobQueue(JobQueueConfig(db_path=db_path))
    job = _job()
    first.enqueue(job)

    second = JobQueue(JobQueueConfig(db_path=db_path))

    assert second.get_job(job.job_id) is not None
