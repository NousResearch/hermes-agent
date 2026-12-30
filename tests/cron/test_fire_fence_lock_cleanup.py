"""#179580: the ``.fire-*.lock`` file of a deleted job goes away, and never while a run may hold it."""

import threading

import pytest

from cron import jobs


@pytest.fixture
def cron_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path / "cron"


def _fired_job(name):
    job_id = jobs.create_job(prompt="x", schedule="every 5m", name=name)["id"]
    with jobs._fire_job_lock(job_id) as acquired:
        assert acquired is True
    return job_id


def _files(cron_dir):
    return {path.name for path in cron_dir.glob(".fire-*.lock")}


def test_a_deleted_job_leaves_no_fence_file_and_older_leftovers_go_too(cron_dir):
    kept, deleted = _fired_job("kept"), _fired_job("deleted")
    with jobs._fire_job_lock("paused-drafts"):  # a key that is not a job
        pass
    leftover = jobs._fire_lock_path(cron_dir, "deleted-by-an-older-version")
    leftover.touch()

    assert jobs.remove_job(deleted) is True

    assert _files(cron_dir) == {jobs._fire_lock_path(cron_dir, key).name for key in (kept, "paused-drafts")}


def test_a_job_deleted_during_its_own_run_keeps_the_fence_until_the_run_ends(cron_dir):
    job_id = _fired_job("running")
    fence = jobs._fire_lock_path(cron_dir, job_id)
    held, release, second = threading.Event(), threading.Event(), []

    def run():
        with jobs._fire_job_lock(job_id):
            held.set()
            release.wait(30)

    runner = threading.Thread(target=run, daemon=True)
    runner.start()
    try:
        assert held.wait(30)
        assert jobs.remove_job(job_id) is True
        assert fence.exists()
        with open(fence, "a+", encoding="utf-8") as other:
            second.append(jobs.pm_filesystem.lock_fd(other.fileno(), wait=False))
    finally:
        release.set()
        runner.join(30)
    assert second == [False]
    jobs.sweep_orphaned_fire_locks()
    assert not fence.exists()


@pytest.mark.platforms("posix")
def test_a_run_that_waited_on_a_deleted_fence_file_locks_the_new_one(cron_dir, monkeypatch):
    """Otherwise the next opener creates a second file and both hold "the" fence."""
    job_id = _fired_job("raced")
    fence = jobs._fire_lock_path(cron_dir, job_id)
    acquire, attempts = jobs._acquire_flock, []

    def deleted_while_waiting(lock_fd, timeout):
        attempts.append(1)
        if len(attempts) == 1:
            fence.unlink()
        return acquire(lock_fd, timeout)

    monkeypatch.setattr(jobs, "_acquire_flock", deleted_while_waiting)
    with jobs._fire_job_lock(job_id) as acquired:
        assert acquired is True
        with open(fence, "a+", encoding="utf-8") as other:
            assert jobs.pm_filesystem.lock_fd(other.fileno(), wait=False) is False
