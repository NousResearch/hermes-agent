"""The `--jobs` operator surface: the BLOCKED/FAILED tail the counts hide.

Counts alone left 6 blocked and 2 failed jobs unexplained — the WHY lives in
job.error. `list_recent` + `format_jobs` render it read-only, one line per
job, error truncated to a single line. Proved with real BLOCKED/FAILED jobs,
not schema gymnastics."""

from __future__ import annotations

from autoschedule.models import ExecutionPlan, JobStatus, ScheduledJob
from autoschedule.run_cycle import format_job, format_jobs, main
from autoschedule.scheduling.job_queue import JobQueue, JobQueueConfig


def _job(
    queue: JobQueue,
    *,
    status: JobStatus,
    priority: float = 5.0,
    error: str | None = None,
) -> ScheduledJob:
    job = ScheduledJob.create(
        task_id="task_jobs_view",
        project_id="project_jobs_view",
        plan=ExecutionPlan.create(
            task_id="task_jobs_view",
            project_id="project_jobs_view",
            objective="observe",
        ),
        priority=priority,
        status=status,
        error=error,
    )
    queue.enqueue(job)
    return job


def test_list_recent_covers_all_statuses_priority_first(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    high = _job(queue, status=JobStatus.PENDING, priority=19.0)
    low = _job(queue, status=JobStatus.BLOCKED, priority=3.0, error="no agents")
    _job(queue, status=JobStatus.FAILED, priority=8.0, error="red suite")

    listed = queue.list_recent()

    # Not runnable-only: the blocked/failed tail is in the answer.
    ids = [j.job_id for j in listed]
    assert high.job_id in ids and low.job_id in ids
    assert [j.priority for j in listed] == sorted(
        (j.priority for j in listed), reverse=True
    )


def test_format_job_renders_the_error_that_explains_the_state(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    blocked = _job(
        queue,
        status=JobStatus.BLOCKED,
        priority=4.0,
        error="No available agents with required skills\nmultiline tail",
    )

    line = format_job(blocked)

    assert blocked.job_id in line
    assert "blocked" in line
    assert "priority 4.0" in line
    # The error is the answer this surface exists for — and collapsed to one line.
    assert "No available agents with required skills" in line
    assert "multiline tail" in line
    assert "\n" not in line


def test_long_errors_are_truncated(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    loud = _job(
        queue,
        status=JobStatus.FAILED,
        error="x" * 400,
    )

    line = format_job(loud)

    assert line.endswith("...")
    assert len(line) < 220  # bounded: a monitor can still read the row


def test_format_jobs_empty_queue_message(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    assert "(no jobs in the queue)" in format_jobs(queue.list_recent())


def test_jobs_cli_is_read_only_and_names_the_queue(tmp_path, capsys, monkeypatch):
    import autoschedule.scheduling.job_queue as job_queue_mod

    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    before = queue.count_jobs()
    blocked = _job(queue, status=JobStatus.BLOCKED, priority=6.0, error="capacity")

    # The route resolves the ACTIVE-home queue; inject this one at the point
    # it looks the name up.
    monkeypatch.setattr(job_queue_mod, "get_job_queue", lambda: queue)

    code = main(["--jobs", "--limit", "5"])
    out = capsys.readouterr().out

    assert code == 0
    assert "autoschedule jobs:" in out
    assert blocked.job_id in out
    assert "blocked" in out
    assert "error: capacity" in out
    assert queue.count_jobs() == before + 1  # unchanged: read-only


def test_jobs_limit_caps_the_rows(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    for i in range(5):
        _job(queue, status=JobStatus.PENDING, priority=float(i))

    assert len(queue.list_recent(limit=2)) == 2
    assert len(queue.list_recent()) == 5
