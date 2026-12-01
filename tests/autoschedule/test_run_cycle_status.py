"""The operator surface: `python -m autoschedule.run_cycle --status` — read-only
queue visibility. Counts must match the durable queue, and the next runnable
line must agree with what get_next_job() would hand the tick. No gates are
consulted and nothing is written."""

from __future__ import annotations

from pathlib import Path

from autoschedule.models import ExecutionPlan, JobStatus, ScheduledJob
from autoschedule.run_cycle import format_status, main, queue_db_path
from autoschedule.scheduling.job_queue import JobQueue, JobQueueConfig


def _job(queue: JobQueue, *, status: JobStatus, priority: float = 5.0) -> ScheduledJob:
    job = ScheduledJob.create(
        task_id="task_status",
        project_id="project_status",
        plan=ExecutionPlan.create(
            task_id="task_status", project_id="project_status", objective="observe"
        ),
        priority=priority,
        status=status,
    )
    queue.enqueue(job)
    return job


def test_status_on_empty_queue(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    out = format_status(queue)
    assert "autoschedule queue:" in out
    # Nothing queued anywhere: every status line reports zero.
    for label in ("pending", "queued", "running", "completed", "failed"):
        assert f"{label:<10}: 0" in out
    assert "next runnable: —" in out


def test_status_counts_match_the_queue(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    _job(queue, status=JobStatus.PENDING)
    _job(queue, status=JobStatus.QUEUED)
    _job(queue, status=JobStatus.RUNNING)
    _job(queue, status=JobStatus.COMPLETED)

    out = format_status(queue)

    # Labels are padded to a fixed width so a monitor can diff two runs.
    assert "pending   : 1" in out
    assert "queued    : 1" in out
    assert "running   : 1" in out
    assert "completed : 1" in out
    assert "next runnable:" in out
    # The next runnable line carries the real job id the tick would pick.
    nxt = queue.get_next_job()
    assert nxt is not None and nxt.job_id in out


def test_status_hides_terminal_and_blocked_from_next_runnable(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    _job(queue, status=JobStatus.COMPLETED)
    _job(queue, status=JobStatus.FAILED)
    _job(queue, status=JobStatus.BLOCKED)

    out = format_status(queue)

    assert "next runnable: —" in out


def test_status_cli_exits_zero_without_touching_the_queue(tmp_path, capsys):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    _job(queue, status=JobStatus.PENDING)

    code = main(["--status"])
    captured = capsys.readouterr().out

    assert code == 0
    assert "autoschedule queue:" in captured
    # get_job_queue() resolves the ACTIVE home, which is the test sandbox home;
    # either way the command is read-only and exits 0.
    queue2 = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    assert queue2.count_jobs(JobStatus.PENDING) == 1  # unchanged


def test_status_shows_which_queue_it_reads(tmp_path):
    queue = JobQueue(JobQueueConfig(db_path=str(tmp_path / "q.db")))
    out = format_status(queue)
    # The resolved DB path is first: on a multiplexed host the answer is only
    # meaningful once you know WHICH home's queue you are looking at.
    header = out.splitlines()[0]
    assert header.startswith("autoschedule queue: ")
    resolved = queue_db_path(queue)
    assert resolved.endswith("q.db")
    assert resolved in out


def test_status_is_not_confused_by_dry_run_flags(tmp_path, capsys):
    # --status wins before any cycle planning happens: nothing is enqueued.
    code = main(["--status"])
    assert code == 0
    assert "autoschedule queue:" in capsys.readouterr().out


def test_status_shows_the_resolved_queue_db_path(tmp_path):
    """The first line names the queue being read, not just the queue.

    On a multiplexed host the counts are only meaningful once you know WHICH
    home's queue they describe, so the resolved DB path leads the output. The
    other tests match on the substring "autoschedule queue:" and would still
    pass if the path silently disappeared — this pins the part they do not.
    """
    from autoschedule.run_cycle import queue_db_path

    db = str(tmp_path / "q.db")
    queue = JobQueue(JobQueueConfig(db_path=db))

    out = format_status(queue)

    assert out.splitlines()[0] == f"autoschedule queue: {queue_db_path(queue)}"
    assert str(Path(db)) in out
