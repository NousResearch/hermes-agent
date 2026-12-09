"""Ticker wake contract: a stored job fires at its due instant, not at the next regular tick.

The regular tick is 60s apart and phased by the second the gateway booted, so a job due one
second after a tick used to wait for the next one. Both ticker loops (single-profile and
multiplex) must cut the sleep short at the earliest stored due instant, keep the regular ticks
where they were, and never wake early for an instant that has passed or a job that cannot fire.
Real store, real loops, virtual clock: no sleeping.
"""
import contextlib
import errno
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

import cron.scheduler_provider as sp
import hermes_time
from cron.jobs import create_job, load_jobs, pause_job, remove_job, save_jobs

INTERVAL = 60.0


class _Clock:
    """One virtual timeline behind both clocks the ticker and the store read: monotonic and wall."""

    def __init__(self):
        self.elapsed = 0.0
        self.wall_start = hermes_time.now()

    def monotonic(self):
        return 100.0 + self.elapsed

    def wall(self):
        return self.wall_start + timedelta(seconds=self.elapsed)


class _RecordingStop:
    def __init__(self, clock, cycles):
        self.waits = []
        self._clock = clock
        self._cycles = cycles

    def is_set(self):
        return len(self.waits) >= self._cycles

    def wait(self, timeout=None):
        self.waits.append(timeout)
        self._clock.elapsed += timeout
        return self.is_set()


def _drive(loop, tmp_path, monkeypatch, *, due_after=(13.0,), job="fires", tick_cost=0.0, cycles=4):
    """Run the real ticker loop over one store per entry of ``due_after``, each holding one job
    due that many seconds in (several stores need the multiplex loop).

    ``job`` says what a pass does with a due job: "fires" (retires it), "held" (leaves it in
    place, as a draining gateway does), "paused" (it was paused before the loop started) or
    "emfile" (the first pass that finds it due dies of fd exhaustion). "beside_malformed" fires
    it too, next to a record whose ``state`` is not a string. A pass costs ``tick_cost`` virtual
    seconds. Returns the virtual second each pass began and the waits between passes.
    """
    clock = _Clock()
    monkeypatch.setattr(sp, "time", clock)
    monkeypatch.setattr("cron.jobs._hermes_now", clock.wall)
    if loop == "single":
        scopes = [contextlib.nullcontext]
        profile_homes = None
    else:
        homes = [tmp_path / f"p{i}" for i in range(len(due_after))]
        for home in homes:
            (home / "cron").mkdir(parents=True)
        scopes = [lambda home=home: sp._profile_cron_scope(home) for home in homes]
        profile_homes = [(home.name, home) for home in homes]
    for scope, after in zip(scopes, due_after, strict=True):
        with scope():
            due_at = clock.wall_start + timedelta(seconds=after)
            job_id = create_job(prompt="ping", schedule=due_at.isoformat(), deliver="local")["id"]
            if job == "paused":
                pause_job(job_id)
            if job == "beside_malformed":
                far = (due_at + timedelta(hours=1)).isoformat()
                save_jobs([*load_jobs(), {"id": "broken", "enabled": True, "state": [], "next_run_at": far}])

    passes = []
    failed = []

    def fake_tick(*args, **kwargs):
        scanned_at = clock.wall()
        if not passes or passes[-1] != clock.elapsed:
            passes.append(clock.elapsed)
        clock.elapsed += tick_cost
        due = [j["id"] for j in load_jobs() if datetime.fromisoformat(j["next_run_at"]) <= scanned_at]
        if job == "emfile" and due and not failed:
            failed.append(True)
            raise OSError(errno.EMFILE, "Too many open files")
        if job in ("fires", "beside_malformed"):
            for job_id in due:
                remove_job(job_id)
        return 0

    stop = _RecordingStop(clock, cycles)
    provider = sp.InProcessCronScheduler()
    with patch.object(provider, "recover_interrupted", return_value=0), \
         patch("cron.scheduler.tick", side_effect=fake_tick), \
         patch("cron.scheduler._reclaim_fds_best_effort"), \
         patch("cron.jobs.record_ticker_heartbeat"), \
         patch("cron.jobs.record_ticker_error"), \
         patch("cron.jobs.clear_ticker_error"):
        provider.start(stop, interval=INTERVAL, profile_homes=profile_homes)
    return passes, stop.waits


@pytest.mark.parametrize("loop", ["single", "multiplex"])
@pytest.mark.parametrize("job", ["fires", "held"])
def test_ticker_wakes_at_the_due_instant_and_keeps_the_regular_ticks(loop, job, tmp_path, monkeypatch):
    """One extra pass at the job's instant; the 60s ticks stay put and nothing spins after it."""
    passes, waits = _drive(loop, tmp_path, monkeypatch, job=job)
    # Sleeping to the regular tick alone gives [0, 60, 120, 180]: the job fires 47s late.
    assert passes == pytest.approx([0.0, 13.0, INTERVAL, 2 * INTERVAL], abs=0.01)
    assert all(w > 0 for w in waits), waits


@pytest.mark.parametrize("loop", ["single", "multiplex"])
def test_ticker_does_not_wake_for_a_paused_job(loop, tmp_path, monkeypatch):
    passes, _ = _drive(loop, tmp_path, monkeypatch, job="paused")
    assert passes == pytest.approx([0.0, INTERVAL, 2 * INTERVAL, 3 * INTERVAL], abs=0.01)


@pytest.mark.parametrize("loop", ["single", "multiplex"])
def test_job_that_comes_due_while_a_pass_runs_is_not_left_to_the_next_tick(loop, tmp_path, monkeypatch):
    """Due 0.4s in, but the first pass scanned at 0 and ran for 1s: go again at once."""
    passes, _ = _drive(loop, tmp_path, monkeypatch, due_after=(0.4,), tick_cost=1.0)
    assert passes == pytest.approx([0.0, 1.0, INTERVAL, 2 * INTERVAL], abs=0.01)


@pytest.mark.parametrize("loop", ["single", "multiplex"])
def test_extra_pass_that_runs_into_the_regular_tick_stands_in_for_it(loop, tmp_path, monkeypatch):
    """Woken at 59.5 and done at 60.5: no second pass right behind it, and the phase holds."""
    passes, waits = _drive(loop, tmp_path, monkeypatch, due_after=(59.5,), tick_cost=1.0)
    assert passes == pytest.approx([0.0, 59.5, 2 * INTERVAL, 3 * INTERVAL], abs=0.01)
    assert all(w > 0 for w in waits), waits


@pytest.mark.parametrize("loop", ["single", "multiplex"])
def test_fd_exhaustion_on_an_extra_pass_pushes_the_regular_tick_out(loop, tmp_path, monkeypatch):
    """The pass at 13 fails with EMFILE: the regular tick at 60 moves out by the backoff wait."""
    passes, waits = _drive(loop, tmp_path, monkeypatch, job="emfile")
    assert passes == pytest.approx([0.0, 13.0, 2 * INTERVAL, 3 * INTERVAL], abs=0.01)
    assert waits[1] >= INTERVAL


@pytest.mark.parametrize("loop", ["single", "multiplex"])
def test_malformed_record_neither_ends_the_ticker_nor_hides_a_healthy_job(loop, tmp_path, monkeypatch):
    """The due scan skips a record it cannot read and runs its siblings; so must the wake."""
    passes, _ = _drive(loop, tmp_path, monkeypatch, job="beside_malformed")
    assert passes == pytest.approx([0.0, 13.0, INTERVAL, 2 * INTERVAL], abs=0.01)


def test_multiplex_wakes_for_the_earliest_instant_across_homes(tmp_path, monkeypatch):
    passes, _ = _drive("multiplex", tmp_path, monkeypatch, due_after=(40.0, 13.0))
    assert passes == pytest.approx([0.0, 13.0, 40.0, INTERVAL], abs=0.01)
