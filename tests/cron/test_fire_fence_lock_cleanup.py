"""Regression tests for #179580 — cron fire-fence lock files accumulate forever.

``_fire_job_lock`` creates one ``.fire-<uuid5>.lock`` file per (cron dir, job id) the
first time a job is fenced and never removed it: deleting a job, a completed-one-shot
retention sweep or the wedged-claim removal each left the file behind, one per job id
that ever fired. The fence files now go away with the job record
(``save_jobs(removed_ids=...)``) when no firer holds them, and a startup sweep collects
fences whose job no longer exists. A fence that is genuinely held is never removed, so
mutual exclusion is unchanged.
"""

import threading
import uuid
from pathlib import Path

import pytest

from cron import jobs


@pytest.fixture
def temp_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so jobs.json doesn't touch the real store."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    yield tmp_path


def _fire_locks(home):
    return sorted(p.name for p in (home / "cron").glob(".fire-*.lock"))


def _lock_path(home, job_id):
    """Recompute the fence file name independently of the module helper."""
    cron_dir = Path(home) / "cron"
    key = f"{cron_dir.resolve()}::{job_id}"
    return cron_dir / f".fire-{uuid.uuid5(uuid.NAMESPACE_URL, key).hex}.lock"


def test_removing_a_job_removes_its_fire_fence_file(temp_home):
    """A job that fired once, then is deleted, must not leave its fence file behind."""
    job = jobs.create_job(prompt="x", schedule="every 5m", name="fenced")
    with jobs._fire_job_lock(job["id"]) as acquired:
        assert acquired is True
    assert len(_fire_locks(temp_home)) == 1

    assert jobs.remove_job(job["id"]) is True

    assert _fire_locks(temp_home) == []


def test_a_held_fire_fence_is_not_removed_by_job_removal(temp_home):
    """A run that still holds the fence keeps its inode: removing the job record (an
    operator delete while the fire is in flight) must not unlink the file under the live
    holder."""
    job = jobs.create_job(prompt="x", schedule="every 5m", name="live-fence")
    holder_ready = threading.Event()
    release = threading.Event()

    def hold():
        with jobs._fire_job_lock(job["id"]) as acquired:
            assert acquired is True
            holder_ready.set()
            release.wait(timeout=5)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert holder_ready.wait(timeout=5)

    try:
        assert jobs.remove_job(job["id"]) is True
        # The holder still owns the file; a non-blocking probe cannot take it.
        (lock_name,) = _fire_locks(temp_home)
        lock_path = temp_home / "cron" / lock_name
        assert lock_path.exists()
        with open(lock_path, "r+", encoding="utf-8") as probe:
            assert jobs._try_lock_fd_nonblocking(probe) is False
    finally:
        release.set()
        holder.join(timeout=5)

    # The path stays until rediscovered; the next sweep collects the now-idle fence.
    assert jobs.sweep_orphaned_fire_locks() == [lock_name]
    assert not lock_path.exists()


def test_sweep_collects_fences_of_deleted_jobs_and_keeps_live_ones(temp_home):
    """A fence whose job id is no longer in jobs.json (an old leak, before removal
    cleaned up) is collected; a live job's fence, and the synthetic paused-drafts fence,
    are kept."""
    kept = jobs.create_job(prompt="x", schedule="every 5m", name="kept")
    with jobs._fire_job_lock(kept["id"]) as acquired:
        assert acquired is True
    with jobs._fire_job_lock("paused-drafts") as acquired:
        assert acquired is True
    # Simulate the pre-fix leak: a fence file whose job record is already gone.
    stale = _lock_path(temp_home, "long-deleted-job-id")
    stale.write_text("", encoding="utf-8")
    assert stale.exists()
    kept_path = _lock_path(temp_home, kept["id"])
    drafts_path = _lock_path(temp_home, "paused-drafts")
    assert kept_path.exists() and drafts_path.exists()

    removed = jobs.sweep_orphaned_fire_locks()

    assert removed == [stale.name]
    assert not stale.exists()
    assert kept_path.exists()
    assert drafts_path.exists()


def test_sweep_keeps_a_fence_that_is_currently_held(temp_home):
    """A fence on disk whose job record has gone (e.g. removed mid-fire) is still held
    by the running fire: the sweep must skip it, not unlink it under the holder."""
    job = jobs.create_job(prompt="x", schedule="every 5m", name="vanished")
    holder_ready = threading.Event()
    release = threading.Event()

    def hold():
        with jobs._fire_job_lock(job["id"]) as acquired:
            assert acquired is True
            holder_ready.set()
            release.wait(timeout=5)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert holder_ready.wait(timeout=5)
    try:
        # Drop the record through the raw writer (not save_jobs), so the fence file is
        # still on disk while the holder owns it — the state a sweep can meet mid-fire.
        with jobs._jobs_lock():
            remaining = [j for j in jobs.load_jobs() if j["id"] != job["id"]]
            jobs._save_jobs_unlocked(remaining, removed_ids={job["id"]})
        lock_path = _lock_path(temp_home, job["id"])
        assert lock_path.exists()

        assert jobs.sweep_orphaned_fire_locks() == []
        assert lock_path.exists()
    finally:
        release.set()
        holder.join(timeout=5)
    # Once released, the next sweep collects it.
    assert jobs.sweep_orphaned_fire_locks() == [lock_path.name]


def test_scheduler_startup_sweeps_orphaned_fences(temp_home):
    """Starting the in-process ticker collects fence files left behind by old versions
    (the upgrade path: a profile with many leaked fences gets cleaned on first boot)."""
    from unittest.mock import patch

    from cron.scheduler_provider import InProcessCronScheduler

    class _Stop:
        def __init__(self):
            self.waits = []

        def is_set(self):
            return bool(self.waits)

        def wait(self, timeout=None):
            self.waits.append(timeout)
            return True

    (temp_home / "cron").mkdir(exist_ok=True)
    stale = _lock_path(temp_home, "old-deleted-job")
    stale.write_text("", encoding="utf-8")
    provider = InProcessCronScheduler()
    with patch.object(provider, "recover_interrupted", return_value=0), \
            patch("cron.scheduler.tick", return_value=0), \
            patch("cron.jobs.record_ticker_heartbeat"), \
            patch("cron.jobs.clear_ticker_error"):
        provider.start(_Stop(), interval=1)
    assert not stale.exists()


@pytest.mark.skipif(
    jobs.fcntl is None,
    reason="POSIX unlink-while-locked race; Windows refuses to unlink an open file",
)
def test_fence_acquisition_retries_when_a_sweeper_unlinked_the_opened_file(
    temp_home, monkeypatch
):
    """A waiter that opened the old inode just before a sweeper unlinked it must not
    hold an unlinked fence: it retries on the current file the path names, so a second
    waiter cannot create a fresh file and hold a second 'fence' at the same time."""
    job = jobs.create_job(prompt="x", schedule="every 5m", name="raced")
    lock_path = jobs._fire_lock_path(job["id"])
    real_acquire = jobs._acquire_flock
    acquired_inodes = []
    calls = []

    def acquire_then_swap(lock_fd, timeout):
        result = real_acquire(lock_fd, timeout)
        calls.append(int(lock_fd.fileno()))
        if len(calls) == 1 and result:
            # The path is unlinked and recreated while this caller holds the old inode.
            acquired_inodes.append(lock_fd.name)
            lock_path.unlink()
            lock_path.write_text("", encoding="utf-8")
        return result

    monkeypatch.setattr(jobs, "_acquire_flock", acquire_then_swap)

    with jobs._fire_job_lock(job["id"]) as acquired:
        assert acquired is True
        # The fence now refers to the file at the path, not the unlinked inode.
        assert jobs._fire_lock_path(job["id"]).exists()

    assert len(calls) >= 2, "the fence did not retry on the recreated file"
    assert acquired_inodes, "the unlink interleaving was not exercised"