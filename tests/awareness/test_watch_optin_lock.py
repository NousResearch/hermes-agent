"""Opt-ins and the jobs they own: consent and its local jobs are one step under the profile's consent
lock, so concurrent opt-ins (the same account or two) never make a second tick, digest, check-in or
watcher job (two digest jobs would send two paid copies), and stale copies are collapsed by the next
opt-in and all removed by the last stop, never a job Hermes does not own."""

from __future__ import annotations

import threading

import pytest

from awareness.consent import WatchAccount
from awareness.watch_jobs import start_watching, stop_watching
from cron.builtin_jobs import builtin_script

_SHARED = ("awareness-tick", "awareness-digest", "awareness-checkin")


def _copies(script: str) -> int:
    from cron.jobs import list_jobs

    return sum(1 for job in list_jobs(include_disabled=True) if job.get("script") == script)


@pytest.mark.parametrize("keys", [("mcp:mail_a", "mcp:mail_b"), ("mcp:mail_a", "mcp:mail_a")],
                         ids=["two-accounts", "same-account"])
def test_concurrent_opt_ins_create_each_job_once(monkeypatch, keys):
    """Both opt-ins are held right at creating the shared tick job until the other arrives. Unlocked,
    both have found it missing and each creates it; locked, the second waits for the first's job."""
    from cron import jobs
    from hermes_scope import carry

    from awareness import queue

    # Both opt-ins used to initialize the same fresh profile before either held the lock.
    # Hold the first seed just before it writes, so any concurrent initializer also sees no seed.
    seeds = []
    both_seeding = threading.Barrier(2, timeout=2.0)
    write = queue.write_state

    def record_seed(key, value):
        if key == queue.STATE_LAST_SEEN:
            seeds.append(value)
            try:
                both_seeding.wait()
            except threading.BrokenBarrierError:
                pass  # the other opt-in waits outside the initialization step
        return write(key, value)

    monkeypatch.setattr(queue, "write_state", record_seed)
    real_create, tick = jobs.create_job, builtin_script("awareness-tick", "")
    both_creating, held = threading.Barrier(2, timeout=3.0), []

    def create_job(*args, **kwargs):
        if kwargs.get("script") == tick and len(held) < 2:
            held.append(1)
            try:
                both_creating.wait()
            except threading.BrokenBarrierError:
                pass  # the other opt-in is waiting for the lock: nothing to race
        return real_create(*args, **kwargs)

    monkeypatch.setattr(jobs, "create_job", create_job)
    errors: list[BaseException] = []

    def opt_in(key):
        try:
            start_watching(WatchAccount.parse(key))
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=carry(opt_in), args=(key,)) for key in keys]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    if errors:
        raise errors[0]
    assert not any(thread.is_alive() for thread in threads)
    assert len(seeds) == 1
    assert {runner: _copies(builtin_script(runner, "")) for runner in _SHARED} == dict.fromkeys(_SHARED, 1)
    assert {key: _copies(builtin_script("awareness-watch", key)) for key in keys} == dict.fromkeys(keys, 1)


def test_stale_copies_collapse_on_opt_in_and_all_go_with_the_last_stop():
    from cron.jobs import create_job, list_jobs

    digest, watcher = builtin_script("awareness-digest", ""), builtin_script("awareness-watch", "mcp:mail_a")
    for script in (digest, digest, watcher, watcher):  # left by opt-ins that raced before the lock
        create_job(prompt=None, schedule="every 5m", name="copy", script=script, no_agent=True, deliver="local")
    users = create_job(prompt="summarise my day", schedule="0 8 * * *", name="Awareness digest")

    start_watching(WatchAccount.parse("mcp:mail_a"))
    assert (_copies(digest), _copies(watcher)) == (1, 1)
    create_job(prompt=None, schedule="every 5m", name="copy", script=digest, no_agent=True, deliver="local")

    assert stop_watching(WatchAccount.parse("mcp:mail_a")) is True
    left = [job["id"] for job in list_jobs(include_disabled=True)]
    assert left == [users["id"]]  # every copy gone; the user's own job of the same name stays
